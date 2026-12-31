"""Benchmark optional Hilbert patch traversal (CPU only, ~1 GB RAM).

Reports deterministic dense work (coords x union primitives) plus
interleaved wall-clock and process CPU time. Orderings are shuffled on
every repetition so contention from other processes affects both equally.

    python scripts/benchmark_hilbert.py
"""

from __future__ import annotations

import os
import random
import statistics
import time
from contextlib import contextmanager

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch
from torch import Tensor

from splx.utils.img import Size

try:
    import resource
except ImportError:  # Windows
    resource = None

# Thread pools must exist before any memory-sensitive work starts; cap the
# pool so timing stays comparable across machines.
torch.set_num_threads(min(4, os.cpu_count() or 1))

from splx.primitives import CubicFanPrimitive, GaussianPrimitive, Primitive
from splx.rendering import Sampler

CAP_GB = 1.0
H = W = 256
PATCH = 16
ORDERS = ("row-major", "hilbert")
REPEATS = 12


def make_primitive(kind: str, size: int, large: int = 0) -> Primitive:
    """Build a reproducible primitive, optionally with a few large splats."""
    if kind == "gaussian":
        p = GaussianPrimitive(size=size)
        with torch.no_grad():
            p.sigma_1[:large] = 0.10
            p.sigma_2[:large] = 0.10
    elif kind == "cubic":
        p = CubicFanPrimitive(size=size)
        with torch.no_grad():
            p.range_1[:large] = 0.20
            p.range_2[:large] = 0.20
    else:
        raise ValueError(kind)
    return p


def patch_mask_sums(p: Primitive, sampler: Sampler) -> Tensor:
    """Per-patch primitive counts in native row-major order."""
    P, S, _ = sampler.co_patches.shape
    side = S if P == 1 else int(S**0.5)
    centers = sampler.co_centers
    ps = torch.full((P,), side, dtype=torch.long)
    hs = torch.full((P,), sampler.H, dtype=torch.long)
    ws = torch.full((P,), sampler.W, dtype=torch.long)
    return p.patch_mask(centers, ps, hs, ws).sum(dim=1)


@torch.no_grad()
def stats(sampler: Sampler, p: Primitive) -> dict[str, float | int]:
    """Record union mask sizes and per-group coordinate counts."""
    unions: list[int] = []

    def tracked_factory(orig):
        @contextmanager
        def tracked(mask):
            unions.append(int(mask.sum()))
            with orig(mask):
                yield

        return tracked

    orig = p.masked
    p.masked = tracked_factory(orig)
    try:
        sampler.rasterize(p)
    finally:
        p.masked = orig

    coords = [group.sample.shape[0] for group in sampler._groups(p)]
    assert len(coords) == len(unions), "chunking occurred; rerun with a larger max_batch"
    P, S, _ = sampler.co_patches.shape
    ideal = int(patch_mask_sums(p, sampler).sum()) * S
    work = sum(c * u for c, u in zip(coords, unions))
    return {
        "groups": len(coords),
        "work_m": work / 1e6,
        "ideal_m": ideal / 1e6,
        "waste": work / max(ideal, 1),
    }


@torch.no_grad()
def interleaved_times(
    samplers: dict[str, Sampler], p: Primitive, rng: random.Random
) -> dict[str, dict[str, float]]:
    """Shuffled-order timings in milliseconds (wall and process CPU)."""
    recorded = {o: {"wall": [], "cpu": []} for o in ORDERS}
    for _ in range(REPEATS):
        for o in rng.sample(ORDERS, len(ORDERS)):
            t0, c0 = time.perf_counter(), time.process_time()
            samplers[o].rasterize(p)
            recorded[o]["wall"].append((time.perf_counter() - t0) * 1000)
            recorded[o]["cpu"].append((time.process_time() - c0) * 1000)
    return {
        o: {m: statistics.median(v[m]) for m in v} for o, v in recorded.items()
    }


def main():
    torch.manual_seed(0)
    rng = random.Random(0)
    print(f"device=cpu, RAM cap={CAP_GB:.1f} GB, image={H}x{W}, patch={PATCH}", flush=True)
    print(
        f"{'scenario':<20} {'k':>2} {'order':<10} {'groups':>6} {'work M':>7} "
        f"{'waste':>6} {'wall ms':>8} {'cpu ms':>8} {'speedup':>7} {'err':>7}",
        flush=True,
    )

    for kind, size, large in (
        ("gaussian", 300, 0),
        ("gaussian", 300, 20),
        ("cubic", 300, 20),
    ):
        p = make_primitive(kind, size, large)
        max_ps = int(patch_mask_sums(p, Sampler(Size(H, W), patch_size=PATCH)).max())
        with torch.no_grad():
            ideal_ref = Sampler(Size(H, W), patch_size=PATCH, max_batch=None).rasterize(p)

        for k in (4, 8):
            max_batch = k * PATCH**2 * max_ps
            samplers = {
                o: Sampler(
                    Size(H, W), patch_size=PATCH, max_batch=max_batch,
                    hilbert=(o == "hilbert"),
                )
                for o in ORDERS
            }
            st = {o: stats(s, p) for o, s in samplers.items()}
            tm = interleaved_times(samplers, p, rng)
            with torch.no_grad():
                err = {
                    o: (s.rasterize(p) - ideal_ref).abs().max().item()
                    for o, s in samplers.items()
                }
            for o in ORDERS:
                print(
                    f"{kind + ('+large' if large else ''):<20} {k:>2} {o:<10} "
                    f"{st[o]['groups']:>6} {st[o]['work_m']:>7.1f} "
                    f"{st[o]['waste']:>6.2f} {tm[o]['wall']:>8.1f} "
                    f"{tm[o]['cpu']:>8.1f} "
                    f"{tm['row-major']['cpu'] / tm[o]['cpu']:>7.2f} "
                    f"{err[o]:>7.4f}",
                    flush=True,
                )
            print(flush=True)

    if resource is not None:
        # ru_maxrss is KB on Linux, bytes on macOS.
        scale = 1024**2 if os.uname().sysname == "Darwin" else 1024
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
        cap_mb = CAP_GB * 1024
        note = " (above target)" if rss >= cap_mb else ""
        print(f"peak RSS: {rss:.0f} MB (target {cap_mb:.0f} MB){note}")


if __name__ == "__main__":
    main()
