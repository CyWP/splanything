"""MetaPrimitive: per-splat affine transforms plus color/alpha modulation over a child primitive."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
from jaxtyping import Bool, Float, Integer
from torch import Tensor, nn

from ..rendering.sample_output import SampleOutput
from .base import (
    ParamDef,
    Primitive,
    SampleProcessor,
    Splat,
    nomask,
    primitive_property,
    with_sampling_batch,
)
from .refinement_mask import CHILD_SEP
from .initializers.base import (
    InitCtx,
    Initializer,
    init_param,
    rand_alphas,
    rand_angles,
    rand_scales,
)
from .splitters.base import SplitCtx, Splitter, split_param, split_prop

if TYPE_CHECKING:
    from ..training.refinement.base import FilterRule, SplitRule
    from ..training.regularizers.base import Regularizer

_logger = logging.getLogger(__name__)


class MetaSplitter(Splitter):
    """Splitter placing meta splat children along their longest axis.

    Halves the longer scale and offsets the split centroids along the
    longest world-space axis direction; other parameters are split by copying.
    """

    @split_prop
    def dom(self, ctx: SplitCtx) -> Bool[Tensor, "N_split"]:
        """Whether the first scale is the longer one for each split instance."""
        return ctx.primitive.scales_1 > ctx.primitive.scales_2

    @split_prop
    def disp(self, ctx: SplitCtx) -> Float[Tensor, "N_split 2"]:
        """Centroid displacement along the longest world-space axis."""
        p = ctx.primitive
        c, s = torch.cos(p.thetas), torch.sin(p.thetas)
        axis_dirs = torch.stack(
            [torch.stack([c, s], dim=-1), torch.stack([-s, c], dim=-1)], dim=1
        )  # (N_split, 2, 2)
        Ns = len(p)
        idx = self.dom.long()
        ar = torch.arange(Ns, device=axis_dirs.device)
        dirs_world = axis_dirs[ar, idx]
        dirs_world = dirs_world / dirs_world.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        all_scales = torch.stack([p.scales_1, p.scales_2], dim=-1)
        split_lengths = all_scales[ar, idx]
        return 0.25 * split_lengths[:, None] * dirs_world

    @split_param
    def centroids(self, ctx: SplitCtx):
        c = ctx.copy["centroids"]
        return c + self.disp, c - self.disp

    @split_param
    def scales_1(self, ctx: SplitCtx):
        new = torch.where(self.dom, ctx.copy["scales_1"] / 2, ctx.copy["scales_1"])
        return new, new

    @split_param
    def scales_2(self, ctx: SplitCtx):
        new = torch.where(self.dom, ctx.copy["scales_2"], ctx.copy["scales_2"] / 2)
        return new, new


class MetaInitializer(Initializer):
    """Initializer for meta splats."""

    @init_param
    def thetas(self, ctx: InitCtx): return rand_angles(ctx, "thetas")

    @init_param
    def scales_1(self, ctx: InitCtx): return rand_scales(ctx, "scales_1")

    @init_param
    def scales_2(self, ctx: InitCtx): return rand_scales(ctx, "scales_2")

    @init_param
    def color_thetas(self, ctx: InitCtx): return rand_angles(ctx, "color_thetas")

    @init_param
    def color_scales(self, ctx: InitCtx): return rand_scales(ctx, "color_scales")

    @init_param
    def alphas(self, ctx: InitCtx): return rand_alphas(ctx, "alphas")


class MetaPrimitive(Splat):
    """Per-splat transforms and color/alpha modulation over a child primitive.

    Each meta splat owns a local unit-square frame (rotation ``thetas``,
    scales ``scales_1``/``scales_2``). Sampling transforms coordinates into
    every meta splat's local frame where the child primitive is evaluated;
    child RGB is rotated/scaled by ``color_thetas``/``color_scales`` and
    child weights are modulated by ``alphas``.

    Attributes:
        primitive (Primitive): Child primitive whose samples are transformed.
        primitive_trainable (bool): Whether the child's parameters are optimized.

    Construction:
        MetaPrimitive(primitive, size=..., ...) -> MetaPrimitive:
            Wrap an existing child primitive; typically the child is frozen
            (``primitive_trainable=False``) and only the meta transforms train.

    Notes:
        - SampleOutput rows are laid out per meta splat: (B, Nc, N * Np, ...)
          with B batch rows, N meta splats and Np child splats. Coordinates
          outside a meta splat's unit-square local frame are culled (weight 0).
        - ``forward`` returns zeros if len(self) == 0.
    """

    def __init__(
        self,
        primitive: Primitive,
        size: int = 1,
        initializer: Initializer | None = None,
        splitter: Splitter | None = None,
        param_defs: dict[str, ParamDef] | None = None,
        filter_rules: list[FilterRule] | None = None,
        split_rules: list[SplitRule] | None = None,
        sample_processors: list[SampleProcessor] | None = None,
        regularizers: dict[str, tuple[Regularizer, float]] | None = None,
        primitive_trainable: bool = False,
        modify_scale: bool = True,
        modify_rotation: bool = True,
        modify_color: bool = True,
        modify_alphas: bool = True,
    ):
        """
        Args:
            primitive: Child primitive to transform.
            size: Number of meta splats.
            initializer: Initializer overriding ``default_initializer``.
            splitter: Splitter overriding ``default_splitter``.
            param_defs: ParamDef overrides merged over ``default_params``.
            filter_rules: Filter rules attached at construction.
            split_rules: Split rules attached at construction.
            sample_processors: Sample processors attached at construction.
            regularizers: Name -> (regularizer, weight) attached at construction.
            primitive_trainable: Optimize the child's parameters as well.
            modify_scale: If False, meta scales are frozen (identity).
            modify_rotation: If False, meta rotations are frozen (identity).
            modify_color: Train ``color_thetas``/``color_scales``.
            modify_alphas: Train ``alphas`` modulation of child weights.
        """
        self._modify_scale = modify_scale
        self._modify_rotation = modify_rotation
        self._modify_color = modify_color
        self._modify_alphas = modify_alphas
        super().__init__(
            size=size,
            initializer=initializer,
            splitter=splitter,
            param_defs=param_defs,
            filter_rules=filter_rules,
            split_rules=split_rules,
            sample_processors=sample_processors,
            regularizers=regularizers,
        )
        self.primitive = primitive
        self.primitive.requires_grad_(primitive_trainable)
        self.primitive_trainable = primitive_trainable
        self.add_parameter(
            "rgb_axis",
            torch.tensor([1 / 3**0.5] * 3),
            per_splat=False,
            trainable=False,
        )

    @property
    def default_params(self) -> dict[str, ParamDef]:
        """Meta parameter declarations; scale/color/alpha trainability follows the ``modify_*`` flags."""
        ms = self._modify_scale
        mc = self._modify_color
        return dict(
            centroids=ParamDef(True, True, (2,), 0.5),
            thetas=ParamDef(True, True, None),
            scales_1=ParamDef(True, ms, None, scalable=True),
            scales_2=ParamDef(True, ms, None, scalable=True),
            color_thetas=ParamDef(True, mc, None),
            color_scales=ParamDef(True, mc, None),
            alphas=ParamDef(True, True, None),
        )

    @property
    def default_initializer(self) -> Initializer:
        """Default initializer: ``MetaInitializer``."""
        return MetaInitializer()

    @property
    def default_splitter(self) -> Splitter:
        """Default splitter: ``MetaSplitter``."""
        return MetaSplitter()

    @primitive_property(per_splat=True, cached=True)
    def transforms(self) -> Float[Tensor, "B N 2 2"]:
        """Per-splat affine transform matrices: rotation x scale."""
        c = torch.cos(self.thetas)
        s = torch.sin(self.thetas)
        if not self._modify_rotation:
            c = torch.ones_like(c)
            s = torch.zeros_like(s)
        sx = self.scales_1 if self._modify_scale else torch.ones_like(self.scales_1)
        sy = self.scales_2 if self._modify_scale else torch.ones_like(self.scales_2)
        return torch.stack(
            [
                torch.stack([sx * c, -sy * s], dim=-1),
                torch.stack([sx * s, sy * c], dim=-1),
            ],
            dim=-2,
        )

    @primitive_property(per_splat=True, cached=True)
    def transforms_components(self) -> tuple[Float[Tensor, "B N"], Float[Tensor, "B N"], Float[Tensor, "B N"], Float[Tensor, "B N"]]:
        """The four transform matrix entries per splat as separate tensors."""
        t = self.transforms
        return (t[..., 0, 0], t[..., 0, 1], t[..., 1, 0], t[..., 1, 1])

    @primitive_property(per_splat=True, cached=True)
    def transforms_determinants(self) -> Float[Tensor, "B N"]:
        """Determinant of each transform matrix."""
        a, b, c, d = self.transforms_components
        return a * d - b * c

    @primitive_property(per_splat=True, cached=True)
    def transforms_determinants_inverse(self) -> Float[Tensor, "B N"]:
        """Reciprocal of each transform determinant."""
        return 1 / self.transforms_determinants

    @primitive_property(per_splat=True, cached=True)
    def transforms_inverse(self) -> Float[Tensor, "B N 2 2"]:
        """Inverse transform matrices mapping world coordinates to local frames."""
        a, b, c, d = self.transforms_components
        r1 = torch.stack([d, -b], dim=-1)
        r2 = torch.stack([-c, a], dim=-1)
        return self.transforms_determinants_inverse[..., None, None] * torch.stack(
            [r1, r2], dim=-2
        )

    @primitive_property(per_splat=True, cached=True)
    def areas(self) -> Float[Tensor, "B N"]:
        """Approximate splat areas: ``scales_1 * scales_2``."""
        return self.scales_1 * self.scales_2

    @primitive_property(per_splat=True, cached=True)
    def scales(self) -> tuple[Float[Tensor, "B N"], Float[Tensor, "B N"]]:
        """Pair ``(scales_1, scales_2)`` of per-splat scales."""
        return (self.scales_1, self.scales_2)

    @torch.no_grad()
    def _raw_patch_mask(
        self,
        centers: Float[Tensor, "P 2"],
        patch_sizes: Integer[Tensor, P],
        H: Integer[Tensor, P],
        W: Integer[Tensor, P],
    ) -> Bool[Tensor, "P N"]:
        """Compute mask for valid patches at given centers.

        Args:
            centers: Patch center coordinates (P, 2).
            patch_sizes: Size of patches (P,).
            H: Image heights (P,).
            W: Image widths (P,).

        Returns:
            Bool tensor (P, N) indicating which primitives are valid for a given patch.
        """
        half_w = patch_sizes * W * 0.5
        half_h = patch_sizes * H * 0.5

        offsets = torch.stack(
            (
                torch.stack((-half_w, -half_h), dim=1),
                torch.stack((half_w, -half_h), dim=1),
                torch.stack((half_w, half_h), dim=1),
                torch.stack((-half_w, half_h), dim=1),
            ),
            dim=1,
        )  # (P,4,2)
        patch = centers[:, None, :] + offsets  # (P,4,2)
        rel = patch[:, None, :, :] - self.centroids[0][None, :, None, :]
        local = (
            torch.einsum(
                "nij,pnkj->pnki",
                self.transforms_inverse[0],
                rel,
            )
            + 0.5
        )
        min_xy = local.min(dim=2).values  # (P,N,2)
        max_xy = local.max(dim=2).values  # (P,N,2)
        overlap = (
            (max_xy[..., 0] >= 0)
            & (min_xy[..., 0] <= 1)
            & (max_xy[..., 1] >= 0)
            & (min_xy[..., 1] <= 1)
        )
        edges = torch.roll(local, -1, dims=2) - local  # (P,N,4,2)
        normals = torch.stack(
            (-edges[..., 1], edges[..., 0]),
            dim=-1,
        )  # (P,N,4,2)
        normals = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        square = local.new_tensor(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ]
        )
        for i in range(4):
            axis = normals[..., i, :]  # (P,N,2)
            # project patch
            proj_patch = (local * axis[..., None, :]).sum(-1)  # (P,N,4)
            pmin = proj_patch.min(dim=2).values
            pmax = proj_patch.max(dim=2).values
            # project square
            proj_sq = (square[None, None, :, :] * axis[..., None, :]).sum(-1)
            smin = proj_sq.min(dim=2).values
            smax = proj_sq.max(dim=2).values
            overlap &= (pmax >= smin) & (smax >= pmin)
        return overlap

    def _meta_param(
        self,
        param: Tensor,
        meta_idx: Integer[Tensor, "M"],
        meta_row: Integer[Tensor, "M"] | None,
    ) -> Tensor:
        """Index a meta-splat parameter by flat coordinate row."""
        if meta_row is None:
            return param[meta_idx]
        return param[meta_row, meta_idx]

    @with_sampling_batch
    def _sample_child_rgb(
        self,
        co: Float[Tensor, "M 2"],
        meta_idx: Integer[Tensor, "M"] | None = None,
        meta_row: Integer[Tensor, "M"] | None = None,
        **kwargs,
    ) -> Float[Tensor, "M Npi 3"]:
        """Sample child RGB in local frames, with color rotation/scale applied.

        Args:
            co: Local-frame coordinates (M, 2).
            meta_idx: Meta splat index per coordinate row. Required when
                ``modify_color`` is set.
            meta_row: Batch row per coordinate row; None for a single row.

        Returns:
            out: RGB values (M, Npi, 3).
        """
        rgb = self.primitive.sample_rgb(co.unsqueeze(0), **kwargs)[0]  # (M, Npi, 3)
        if not self._modify_color or meta_idx is None:
            return rgb
        theta = self._meta_param(self.color_thetas, meta_idx, meta_row)
        scale = self._meta_param(self.color_scales, meta_idx, meta_row)
        rgb_centered = rgb - 0.5  # (M, Npi, 3)
        c = torch.cos(theta)[:, None, None]  # (M, 1, 1)
        s = torch.sin(theta)[:, None, None]  # (M, 1, 1)
        axis = self.rgb_axis.to(rgb.device, dtype=rgb.dtype)  # (3,)
        x, y, z = axis.unbind(-1)
        zero = torch.zeros((), device=rgb.device, dtype=rgb.dtype)
        K = torch.stack(
            [
                torch.stack([zero, -z, y]),
                torch.stack([z, zero, -x]),
                torch.stack([-y, x, zero]),
            ]
        )  # (3, 3)
        I = torch.eye(3, device=rgb.device, dtype=rgb.dtype)
        K2 = K @ K
        R = I[None] + s * K[None] + (1 - c) * K2[None]  # (M, 3, 3)
        rgb_rot = torch.einsum("mij,mkj->mki", R, rgb_centered)  # (M, Npi, 3)
        rgb_out = rgb_rot * scale[:, None, None] + 0.5
        return rgb_out

    @with_sampling_batch
    def _sample_child_weights(
        self,
        co: Float[Tensor, "M 2"],
        meta_idx: Integer[Tensor, "M"] | None = None,
        meta_row: Integer[Tensor, "M"] | None = None,
        **kwargs,
    ) -> Float[Tensor, "M Npi"]:
        """Sample child weights in local frames, modulated by ``alphas``.

        Args:
            co: Local-frame coordinates (M, 2).
            meta_idx: Meta splat index per coordinate row. Required when
                ``modify_alphas`` is set.
            meta_row: Batch row per coordinate row; None for a single row.

        Returns:
            out: Weights (M, Npi).
        """
        weights = self.primitive.sample_weights(co.unsqueeze(0), **kwargs)[0]
        if not self._modify_alphas or meta_idx is None:
            return weights
        alpha = self._meta_param(self.alphas, meta_idx, meta_row)
        return weights * alpha[:, None]  # (M, Npi)

    def _sample_child(
        self,
        co: Float[Tensor, "B Nc 2"],
        **kwargs,
    ) -> tuple[Float[Tensor, "B Nc Np 3"], Float[Tensor, "B Nc Np"]]:
        """Sample child RGB and weights in every meta splat's local frame.

        Coordinates outside a meta splat's unit-square frame or in padded
        lanes contribute zero and skip child sampling.
        """
        B, Nc, _ = co.shape
        if len(self) == 0:
            return (
                torch.zeros((B, Nc, 1, 3), device=self.device, dtype=co.dtype),
                torch.zeros((B, Nc, 1), device=self.device, dtype=co.dtype),
            )
        N = len(self)
        Np = len(self.primitive)
        centroids = self.centroids
        transforms = self.transforms_inverse
        coords = (
            torch.einsum(
                "bnij,bcnj->bcni",
                transforms,
                co[:, :, None, :] - centroids[:, None, :, :],
            )
            + 0.5
        )  # (B, Nc, N, 2)
        inside = ((coords >= 0) & (coords <= 1)).all(dim=-1)  # (B, Nc, N)
        valid = self._mask_stack.valid
        if valid is not None:
            v = valid[:, None, :] if valid.ndim == 2 else valid[None, None, :]
            inside = inside & v  # (B, Nc, N)
        flat_coords = coords.reshape(B * Nc * N, 2)
        inside_flat = inside.reshape(B * Nc * N)
        rows = (
            torch.arange(B, device=co.device)
            .view(B, 1, 1)
            .expand(B, Nc, N)
            .reshape(B * Nc * N)
        )
        meta_idx = torch.arange(N, device=co.device).repeat(B * Nc)
        rgb_flat = torch.zeros((B * Nc * N, Np, 3), device=co.device, dtype=co.dtype)
        w_flat = torch.zeros((B * Nc * N, Np), device=co.device, dtype=co.dtype)
        if inside_flat.any():
            kw = {
                **kwargs,
                "meta_idx": meta_idx[inside_flat],
                "meta_row": rows[inside_flat],
            }
            rgb_flat[inside_flat] = self._sample_child_rgb(
                flat_coords[inside_flat], **kw
            )
            w_flat[inside_flat] = self._sample_child_weights(
                flat_coords[inside_flat], **kw
            )
        return rgb_flat.view(B, Nc, N * Np, 3), w_flat.view(B, Nc, N * Np)

    @with_sampling_batch
    def sample_rgb(
        self, co: Float[Tensor, "B Nc 2"], **kwargs
    ) -> Float[Tensor, "B Nc Np 3"]:
        """Sample per-primitive RGB values through all meta splats."""
        with self.cache_properties():
            return self._sample_child(co, **kwargs)[0]

    @with_sampling_batch
    def sample_weights(
        self, co: Float[Tensor, "B Nc 2"], **kwargs
    ) -> Float[Tensor, "B Nc Np"]:
        """Sample per-primitive weights through all meta splats."""
        with self.cache_properties():
            return self._sample_child(co, **kwargs)[1]

    def forward(self, co: Float[Tensor, "B Nc 2"]) -> SampleOutput:
        """Sample the child primitive under every meta splat's transform.

        Coordinates are transformed into each meta splat's local frame via
        ``transforms_inverse`` and the child is sampled there.

        Args:
            co: Coordinates to sample at (B, Nc, 2).

        Returns:
            out: SampleOutput with rgb (B, Nc, N * Np, 3) and weights
            (B, Nc, N * Np), laid out per meta splat.

        Notes:
            - Returns zeros if len(self) == 0.
            - Coordinates outside a meta splat's local frame contribute
              zero (weight 0) and skip child sampling.
        """
        if len(self) == 0:
            return SampleOutput(
                rgb=torch.zeros(
                    (co.shape[0], co.shape[1], 1, 3),
                    device=self.device,
                    dtype=co.dtype,
                ),
                weights=torch.zeros(
                    (co.shape[0], co.shape[1], 1), device=self.device, dtype=co.dtype
                ),
                co=co,
            )
        with self.cache_properties():
            rgb, weights = self._sample_child(self._co_transform(co))
        sample = SampleOutput(rgb=rgb, weights=weights, co=co)
        for proc in self._sample_processors:
            sample = proc(sample, self)
        return sample

    def compute_regularization(self) -> dict[str, Float[Tensor, ""]]:
        """Evaluate regularizers on self and (if trainable) the child.

        Returns:
            out: Weighted scalar terms keyed ``<name>(Parent)`` and
            ``<name>(Child)``.
        """
        regs = super().compute_regularization()
        if self.primitive_trainable:
            regs = {
                **{f"{name}(Parent)": r for name, r in regs.items()},
                **{
                    f"{name}(Child)": r
                    for name, r in self.primitive.compute_regularization().items()
                },
            }
        return regs

    def requires_grad_(self, mode: bool = True) -> MetaPrimitive:
        """Enable/disable gradients; the child is additionally gated by ``primitive_trainable``."""
        super().requires_grad_(mode)
        self.primitive.requires_grad_(self.primitive_trainable and mode)
        return self

    def train(self, mode: bool = True) -> MetaPrimitive:
        """Set train/eval mode; the child follows only when ``primitive_trainable``."""
        super().train(mode)
        self.primitive.train(mode and self.primitive_trainable)
        return self

    @contextmanager
    def cache_properties(self):
        """Context manager enabling caching on this primitive and its child.

        Yields:
            None.
        """
        with super().cache_properties(), self.primitive.cache_properties():
            yield

    @classmethod
    def cat(cls, primitives: list[MetaPrimitive]) -> MetaPrimitive:
        """Unsupported: a MetaPrimitive wraps a single child primitive."""
        raise NotImplementedError("MetaPrimitive.cat cannot combine child primitives")

    @nomask
    def param_groups(self) -> list[dict[str, nn.Parameter]]:
        """Optimizer param groups; child groups (if trainable) are child-rooted.

        Returns:
            out: Own groups plus child groups with ``"primitive"`` prepended
            to their structural paths.
        """
        groups = super().param_groups()
        if self.primitive_trainable:
            pg = self.primitive.param_groups()
            for g in pg:
                g["name"] = CHILD_SEP + g["name"]
                g["path"] = ("primitive", *g["path"])
                g["child_owned"] = True
            groups.extend(pg)
        return groups
