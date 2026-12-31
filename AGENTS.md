# AGENTS.md - splx

NOTE: Use your skills as much as possible, they include a lot of information on how to program for such a project.

## Project Overview

`splx` is a PyPI library for reconstructing images using trainable geometric primitives. It fits mathematical primitives (e.g., cubic gradients, Gaussians) to a target image through gradient descent optimization.

## Project Structure

```
splx/
├── src/
│   └── splx/       # Main package
│       ├── primitives/    # Geometric primitives for image reconstruction
│       │   ├── base.py       # Base Primitive class
│       │   ├── cubic_fan.py  # CubicFanPrimitive
│       │   ├── gaussian.py   # GaussianPrimitive
│       │   ├── radial_freq.py
│       │   ├── star.py
│       │   ├── bezier.py
│       │   ├── meta.py       # MetaPrimitive
│       │   ├── multi.py      # MultiPrimitive (container)
│       │   ├── initializers/ # Primitive initialization strategies
│       │   └── splitters/    # Parameter splitting strategies
│       ├── rendering/     # Rendering pipeline
│       │   ├── sampler.py       # Base Sampler (rasterize / render)
│       │   ├── sample_output.py # SampleOutput dataclass
│       │   ├── rasterizers/     # Sample aggregation strategies
│       │   │   ├── base.py
│       │   │   ├── weighted.py
│       │   │   ├── probabilistic.py
│       │   │   └── multi.py
│       │   └── processors/      # Sample transform processors
│       │       ├── base.py
│       │       ├── vec.py
│       │       ├── dist.py
│       │       ├── color_skew.py
│       │       ├── mapped.py
│       │       ├── multi.py
│       │       └── flex.py
│   ├── training/      # Training orchestration
│   │   ├── trainer.py       # Trainer + TrainerLogHandler/Formatter
│   │   ├── optimizer.py     # OptimizerWrapper
│   │   ├── losses/          # Loss functions
│   │   │   ├── base.py      # Loss base (image-level)
│   │   │   ├── l1.py, l2.py
│   │   │   └── ssim.py
│       │   ├── callbacks/       # Training callbacks
│       │   │   ├── base.py
│       │   │   ├── loop_control.py
│       │   │   ├── preview_window.py
│       │   │   ├── primitive_checkpoint.py
│       │   │   ├── primitive_save.py
│       │   │   └── panel.py
│       │   ├── refinement/      # Refinement rules
│       │   │   ├── base.py      # RefinementRule / FilterRule / SplitRule / CriterionProcessor
│       │   │   ├── rules/       # Threshold*, GradSplit, IsoSplit, Map*, BoundsFilter, ...
│       │   │   └── processors/  # Criterion processors
│       │   └── regularizers/    # Attribute regularizers
│       │       ├── base.py
│       │       ├── attr_attractor.py
│       │       ├── attr_map.py
│       │       ├── attr_proximity.py
│       │       └── attr_range.py
│       ├── utils/         # Utilities
│       │   └── img/        # ImgUtils, ImageTensor, ConvKernel, and named geometry types
│       └── __init__.py
├── examples/               # Full usage scripts
├── assets/                 # Images used by examples/tests
├── tests/                  # Pytest tests
├── pyproject.toml
├── README.md
├── LICENSE
└── MANIFEST.in
```

## Scope

- **Core Framework**: `Trainer` class managing optimization loops with callbacks
- **Primitives**: Geometric image representations (`CubicFanPrimitive`, `GaussianPrimitive`, `RadialFreqPrimitive`, `StarPrimitive`, `MultiPrimitive`, `MetaPrimitive`) as trainable modules
- **Rendering**: `Sampler` (patch grid + batching), `Rasterizer` strategies for aggregating per-primitive samples into RGBA, `SampleOutput` data flow, sample `Processor` transforms
- **Loss Functions**: image-level losses (`L1Loss`, `L2Loss`, `SSIMLoss`); subclasses own their reference targets
- **Callbacks**: Loop management, checkpoints, previews, logging
- **Refinement Rules**: Adaptive optimization (`FilterRule`/`SplitRule` subclasses such as `ThresholdFilter`, `GradSplit`, `IsoSplit`, `BoundsFilter`)
- **Regularizers**: Attribute-based parameter regularization (`AttributeProximity`, `AttributeRange`, `AttributeMap`, `AttributeAttractor`)
- **Utilities**: `ImageTensor` cached image wrapper (alias `Splimage`), `ImgUtils` image ops, named types (`Padding`, `Size`, `Scale`, `Offset`, `ImageState`, mode enums), optimizer wrapper

## Goals

1. Provide a clean, composable Python API for primitive-based image reconstruction
2. Enable direct class instantiation without factory functions or YAML configs
3. Support extensible training pipelines with modular losses and callbacks
4. Package and distribute via PyPI

## Implementation Notes

### Type Annotations
- Use `jaxtyping` for tensor type annotations
- Format: `Float[Tensor, "B C H W"]` (short uppercase dims, `Tensor` imported from `torch`)
- See `python-jaxtyping` skill for details

### Package API
- No factory functions or class registries
- Users import classes directly and compose them explicitly:
  ```python
  from splx.primitives import CubicFanPrimitive
  from splx.rendering.rasterizers import WeightedRasterizer
  from splx.training import Trainer, OptimizerWrapper
  from splx.rendering import Sampler
  from splx.training.losses import L2Loss
  from splx.utils.img import ImgUtils, ImageTensor  # Splimage alias kept for compatibility
  ```
- Top-level `splx.__init__.py` exposes only the subpackages (`primitives`, `rendering`, `training`) plus `ImgUtils`; import classes from their subpackage modules

### Images
- `ImageTensor` (in `utils/img/image.py`; `Splimage` is a backwards-compatible alias) is the canonical image wrapper: BCHW torch tensor in [0, 1], lazy conversion to numpy/PIL/mask, cached and invalidated on mutation. Named geometry types live in `utils/img/types.py`: `Padding` `(top, bottom, left, right)`, `Size` `(H, W)`, `Scale` `(vertical, horizontal)`, `Offset` `(y, x)`, `PadMode`, `MaskMode`, `ConvolvePadMode`, `DistanceMode`, `Axis`, plus `ImageState`. `ConvKernel` (in `utils/img/conv.py`) wraps a `(C_out, C_in/groups, H, W)` kernel with `depth`/`H`/`W`/`size` properties and factories (`gaussian`, `sobel_x`/`sobel_y`/`sobel` with configurable `kernel_size` and optional Gaussian `sigma`, `box`)
- `ImgUtils` provides static image ops (`extract_image_patches`, `assemble_patches`, `get_patches`, `gen_px_coords`, ...)
- `MapFilter` / `MapSplit` expect `ImageTensor` instances, not raw tensors

### Training
- `Trainer` takes `name`, `primitive`, `sampler`, `optimizer`, `losses`, `callbacks`, `base_folder`, optional `scheduler`
- `losses` is a `Dict[str, Tuple[Loss, float]]` mapping a name to `(loss_fn, weight)`; every entry must be a `Loss` instance
- Each loss owns its own reference target (`ImageTensor` or `PatchedImage`) and is called on the rendered patch output only: `loss_fn(patch: ImageTensor, patch_id=...)` — the trainer holds no target
- `exec_epoch` consumes `sampler.patch_batches(primitive)`, calls `loss_fn(patch: ImageTensor, patch_id=patch_id)` for each patch, does one backward per yielded batch (losses averaged over the epoch's patches), then one optimizer step with regularizers and refinements
- `Trainer.__init__` enforces that every `ReconstructionLoss` target/weight `PatchedImage` has `coords.matches(sampler.coords)` (device-agnostic); plain `ImageTensor` targets are treated as single patches and resized to the output. `"none"` reduction is rejected for patch accumulation, and mean-reduced losses are averaged over patches while sum-reduced losses are not
- `OptimizerWrapper(primitive, OptimizerClass, **kwargs)` wraps a torch optimizer; `filter`/`split` keep its state aligned with the primitive
- Saves trainer state, primitive state, and logs at end of training
- Handles `KeyboardInterrupt` gracefully
- Callback hooks are called at: `train_start`, `train_end`, `epoch_start`, `epoch_end`, `pre_step`, `batch_start`, `batch_end`
- Regularizers are attached to a primitive via `primitive.add_regularizer(name, regularizer, weight=...)` (`AttributeProximity`, `AttributeRange`, `AttributeMap`, `AttributeAttractor`)

### Rendering
- `Sampler` (in `rendering/sampler.py`) renders a primitive over a patch grid: `rasterize()` returns a BCHW tensor, `render()` returns an `ImageTensor`, `patch_batches()` yields assembled patch batches with patch IDs for training
- Takes a `size: Size` (or `size=` keyword), or an image / `PatchedCoords` supplying its size; `size`, `padded_size`, and `set_dimensions` use `Size`. All patching defaults are a single patch (`patch_size=None`, `patches_per_backward=1`) with Hilbert traversal (`hilbert=True`)
- `Sampler.train_sampler(...)` is a factory classmethod building a sampler for training-time rendering (`low_vram` forced off); accepts the same `Size` / image / `PatchedCoords` arguments and holds the shared `PatchedCoords`
- `PatchSpec` (re-exported from `utils.img.patches` via `rendering/patch_spec.py`) holds patch-grid geometry (`size`, `patch_size`, `padding`); `PatchedCoords` materializes it into `co_patches`, `co_centers`, `order`, and patch culling dimensions and exposes `matches(other)` for device-agnostic equality; `PatchedImage` pairs an `ImageTensor` with `coords`

### Callbacks
- Base `Callback` ABC defines a no-op method for each stage (`train_start`, `train_end`, `epoch_start`, `epoch_end`, `pre_step`, `batch_start`, `batch_end`); subclasses override only the hooks they need, and `Trainer` calls those methods directly
- `PrimitiveCheckpoint` saves at interval using `trainer.save_checkpoint(epoch)`

### Refinement Rules
- Inherit from `FilterRule` (culling) or `SplitRule` (repopulation), both under `RefinementRule`; `CriterionProcessor` transforms criteria before judgement (`processors=` on any rule; `Multi*` rules forward processors to children)
- Rules run inside `primitive.unbatched()`, so criteria are unbatched `(N, ...)` tensors; map-based rules default `coords_attr="centroids"` and require a single-image `ImageTensor` (B=1)
- Attached to a primitive via `primitive.add_filter_rule(rule)` / `primitive.add_split_rule(rule)`
- Applied by the trainer around the optimizer step: `check_filter()` and `check_split()` are both evaluated before filtering, then `split` is reindexed into post-filter rows; optimizer state is kept in sync
- Rely on duck-typing for required primitive behaviors (e.g., `areas`, `alphas`, `scales`, `split()`)
- String literals for method names must be fully uppercase: `"ALL"`, `"ANY"`, `"OVER"`, `"UNDER"`; `GradSplit(weight_by=...)` accepts `"none"`, `"extent"`, `"area"`
- `BoundsFilter` margin always defines the **outer** cull zone: primitives within `margin` of the image border are culled

### No CLI / No Config Loader
- The package is a library; users write Python scripts
- Global factory functions and YAML config loaders have been removed (the `Sampler.train_sampler` classmethod is the single sanctioned construction helper)
- ComfyUI-specific code has been removed

### Development
```bash
pip install -e ".[dev]"
pytest
python -m build
```

## Corrections & preferences
- **Never overwrite originals:** Don't overwrite user's source files (e.g. images in `~/Pictures`) when saving processed output; write to a new file in the target folder. _Why:_ clobbered the original `usa_aus.png`; user had to restore it from a backup. (2026-11-04)
- **Use the 3dml env:** Run Python with `~/.micromamba/envs/3dml/bin/python` (micromamba env `3dml`), not `uv run`, `python`, or system `python3`. _Why:_ `uv run` started creating a `.venv` in the repo, which the user rejected. (2026-11-04)
- **`ImageTensor.stochastic_sample(H, W)` argument order:** takes `(H, W)` — height first; user-facing "1920x1080" means W=1920, H=1080 (a `Size(H, W)` is also accepted). _Why:_ passed transposed `(1920, 1080)` and got a portrait image. (2026-11-04)
- **Docstrings describe behaviour, not design rationale:** Don't put discussion framing (e.g. "no parameter-name assumptions", "never used directly as...") in docstrings or comments. _Why:_ User called those notes slop; only the API contract and behaviour belong in docs. (2026-12-31)
