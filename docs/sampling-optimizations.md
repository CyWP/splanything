# Sampling performance work

This document records every performance change made to the sampling path in the
`experiment/hilbert-sampling` and `experiment/python-sampling-optimizations`
branches: what changed, why it helps, what was measured, and what remains.

## Executive summary

Three kinds of work were done, in this order:

1. **A better grouping order.** Patches can now be traversed in Hilbert order, so
   patches that are grouped into one masked forward pass are spatially compact.
   Their primitive-mask union is smaller, which reduces the dense
   coordinate-times-primitive work. This is opt-in (`hilbert=True`).
2. **Removal of host/device synchronisation.** The dominant cost on GPU was not
   kernel time but per-attribute boolean gathers and per-candidate `.item()`
   calls in the planner. Masks are now converted to integer indices once per
   mask context and the gathered parameters are cached; the planner counts
   primitives with Python integer bitsets after a single host transfer.
3. **Removal of small-tensor churn.** Patch coordinates, IDs and metadata are
   precomputed once per grid; groups are assembled with NumPy and an inverse
   scatter instead of per-patch `torch.full` calls and a stable sort.

None of these changes alter primitive math, sample processors, rasterizers,
losses, the trainer, or the public API used by scripts. Peak GPU memory is
unchanged; reducing it requires a fused kernel (see *Remaining work*).

## Measurement setup

- CPU profile: RTX 3090 host, `torch.profiler` / `cProfile`, 512×512 image,
  patch size 32, 500 Gaussians, groups of approximately eight patches.
- GPU benchmarks: the same scene on an RTX 3090 (23.7 GB), with this process
  hard-capped at **2 GiB** using `torch.cuda.set_per_process_memory_fraction`
  before any allocation. Peak reserved memory stayed near 1.1 GiB, leaving the
  other process unaffected. Wall times are noisy because the GPU is shared;
  operator counts and Python profiles are stable and are the primary evidence.
- Reproducible CPU benchmark: `examples/benchmark_hilbert.py`.

## Results at a glance

| Metric | Before | After |
|---|---:|---:|
| `aten::nonzero` calls / render | 427 | **0** |
| `aten::index` calls / render | 428 | 62 |
| `aten::_local_scalar_dense` calls / render | 378 | **62** |
| `aten::full` calls / render | 259 | **0** |
| `aten::cat` calls / render | 305 | 185 |
| Python time, 10 renders (`cProfile`) | 2.631 s | **0.710 s** |
| Rasterize best / median (GPU) | 232 / 589 ms | **73 / 181 ms** |
| Training step (GPU) | 1450 ms | **301 ms** |
| Peak GPU allocation | ~1.1 GiB | ~1.1 GiB (unchanged) |

Hilbert grouping alone reduced the deterministic work metric (dense coordinate
× primitive evaluations) from 4.2 M to 3.7 M and waste from 1.61 to 1.40 at a
group size of eight patches; measured wall-clock gains were roughly 1.2–1.5×
on Gaussian scenes and about 1.05× on cubic-fan scenes.

## Change 1 — optional Hilbert patch traversal

**Files:** `src/splanything/rendering/patch_order.py`, `rendering/sampler.py`.

`hilbert_order(ny, nx)` maps each cell of the rectangular patch grid into a
power-of-two Hilbert square (stretching the rectangle to fill it) and sorts
cells by Hilbert index. Consecutive entries are spatially adjacent, so any
contiguous run of patches is roughly square rather than a row-major strip.

`Sampler` gained a single keyword, `hilbert: bool = False`. The grid dimensions
are derived from the padded image size in `set_patch_size`, so the curve is
computed once and kept in sync with changes to patch size and padding; `to()`
moves it with the coordinate tensors.

The order is not used to shuffle a tensor once. It drives *grouping*:
`_groups()` walks patches in traversal order, ORs their primitive masks into
one union mask, and emits groups of native patch IDs until the
coordinate-times-primitive budget is reached. This is where the saving comes
from — each coordinate is evaluated against the union of its group rather than
against all primitives in the image.

**Correctness detail.** The output of a group is not patch-major: a group can
contain several patches, and an oversized patch can be split into pixel chunks.
Every coordinate row therefore carries its native flat coordinate index, and
`rasterize()` restores row-major order before `assemble_patches`. This also
fixed a pre-existing latent misassembly when chunking triggered.

## Change 2 — one gather per mask context

**Files:** `src/splanything/primitives/base.py`, `primitives/multi.py`.

Previously, every access to a batched parameter inside `p.masked(mask)` called
`p[msk]`. On CUDA, boolean indexing resolves the mask with `nonzero` (which
synchronises to learn the output size) and then gathers. A Gaussian has six
batched parameters, so each group paid six synchronising gathers.

Now `masked()` converts the composed mask to an integer index **once** per
context and `_batched_param()` uses `index_select`, caching the gathered tensor
per parameter for the lifetime of the context. Nested contexts compose masks
without `.sum().item()` by using the cached index length. `unmasked()` clears
the index and cache stacks, `batched_grads()` reuses the same indices, and the
rare "split inside a masked context" case extends the index with the new rows.

The sampler already holds the union mask on the host, so in the second pass it
passes those indices to `masked()` through a private pending slot,
`_pending_mask_indices`. This avoids a device `nonzero` per group while leaving
the public signature `masked(mask)` unchanged — code that monkeypatches or
wraps `masked` still works. `MultiPrimitive.masked()` slices the pending indices
by each child's length and forwards them.

**API note:** gathered parameter tensors are cached for the context. They must
not be mutated in place; `update_parameters()` should be used outside the
context. This is documented in `masked()`.

## Change 3 — no device synchronisation in the planner

**File:** `rendering/sampler.py`.

The original grouping loop called `mask.sum().item()` once per candidate patch,
forcing a device-to-host transfer each time (378 per render). Now:

- when a budget is set, the whole `[P, N]` mask matrix is transferred to the
  host **once** per render;
- it is packed into Python integer bitsets with `numpy.packbits`;
- mask sizes and group-union sizes use `int.bit_count()`, which is a single
  CPU instruction, so the loop needs no tensor operation per candidate;
- when `max_batch is None` there is no budget decision and therefore no
  transfer at all.

## Change 4 — no per-patch tensor churn

**Files:** `rendering/sampler.py`, `tests/test_hilbert_sampling.py`.

`set_patch_size()` now precomputes, once per grid:

- a flat view of all patch coordinates,
- a local coordinate index for one patch,
- per-patch side/height/width vectors.

Group coordinate indices are built with NumPy and transferred in one small
host-to-device copy, instead of allocating a `torch.full` per patch and
concatenating them on the device. The third value yielded by `_groups()` is
now each row's flat coordinate position. `rasterize()` uses it to build the
inverse permutation by scatter (`inverse[all_ids] = arange`) rather than
`argsort(..., stable=True)`, which was the single largest remaining Python
cost (~35 ms per render in the profile). Patch-ID buffers are moved to the
host only when `low_vram` is active.

## Verification

- `tests/test_hilbert_sampling.py`: Hilbert order is a permutation with
  adjacent steps, render and gradient equivalence with row-major traversal,
  group coverage and compactness.
- `tests/test_batched_param_cache.py`: cached access identity, nested and
  `unmasked()` contexts, gradient indexing, and `MultiPrimitive` slicing.
- Full suite: **109 passed**. One pre-existing failure remains in
  `test_patch_roundtrip.py` because `assets/bra_nor_offside.png` is not in the
  repository; it is unrelated to these changes.

## Compatibility

- `Sampler(..., hilbert=False)` is the default; existing scripts render exactly
  as before unless they opt in.
- Primitive implementations, `SampleOutput`, rasterizers, processors, losses,
  regularizers, refinement rules and the trainer were not modified.
- `Primitive.masked(mask)` keeps its signature. The precomputed-index path is
  internal to the sampler.

## Remaining work

1. **Fused Triton evaluator.** GPU kernel time is only about 19 ms of a render,
   but the elementwise chain allocates roughly 800 MB of `[Nc, Np]` temporaries
   per pass. A tiled evaluator that computes `(rgb, weight)` per pair and
   accumulates `Σw` and `Σw·rgb` in registers would remove those temporaries and
   is the main lever for training memory and 1080p rendering. It should be an
   optional, per-primitive accelerator with the current torch path as fallback,
   so writing arbitrary shapes stays as easy as today.
2. **Spatial index for patch masks.** Mask generation is O(P·N) for Gaussian
   primitives and much heavier for `MetaPrimitive`'s SAT test. A uniform grid
   or BVH over primitive bounds would make it proportional to local density.
3. **Batched masks / batched inference.** Per-batch masks would remove the
   union cross-product entirely, which matters most when patches are large and
   primitives small. This needs a batched masking contract in `Primitive` and
   a padded/batched sampler, but the cached gather and fused evaluator are
   prerequisites rather than obstacles.
4. **Marginal:** the two small host-to-device copies per group (flat
   coordinates and primitive indices) could be combined into one transfer.
