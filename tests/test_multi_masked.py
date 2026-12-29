"""Tests for ``MultiPrimitive.masked`` context manager.

``MultiPrimitive.masked`` accepts a single boolean mask spanning every
contained primitive in the order of ``self.primitives.values()``. Inside
the context, accessing per-splat parameters of any contained primitive
returns the masked slice; the slice boundaries are determined by each
primitive's ``len()``. On exit, the previous mask (or none) is restored.

These tests pin down that contract by exercising:

* per-primitive slicing boundaries;
* consistent masking across multiple per-splat parameters;
* restoration of full-size access on context exit;
* no leakage from an aborted context (exception path);
* nested ``MultiPrimitive.masked`` composition with the inner mask
  applied on top of the outer mask;
* primitive-level ``masked`` invoked directly inside a multi context.
"""

from __future__ import annotations

import pytest
import torch

from splanything.primitives import (
    CubicFanPrimitive,
    MultiPrimitive,
    RadialFreqPrimitive,
)


@pytest.fixture
def device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def multi(device):
    radial = RadialFreqPrimitive(size=5).to(device)
    cubic = CubicFanPrimitive(size=3).to(device)
    return MultiPrimitive({"radial": radial, "cubic": cubic})


def _mask_keep_odd(n: int, device) -> torch.Tensor:
    out = torch.zeros(n, dtype=torch.bool, device=device)
    out[0::2] = True
    return out


def test_masked_slices_per_primitive_in_concatenation_order(multi, device):
    """Mask of length len(multi) is sliced by each prim's len() in order."""
    radial = multi["radial"]
    cubic = multi["cubic"]
    n = len(multi)
    assert n == len(radial) + len(cubic)
    mask = torch.tensor(
        [True, False, True, False, True, False, True, True], device=device
    )
    with multi.masked(mask):
        assert radial.alphas.shape[1] == 3
        assert cubic.alphas.shape[1] == 2
    assert radial.alphas.shape[1] == 5
    assert cubic.alphas.shape[1] == 3


def test_masked_returns_correct_subsets(multi, device):
    """Inside the context, per-splat params return the kept rows."""
    radial = multi["radial"]
    full_alphas = radial.alphas.detach().clone()
    mask = torch.tensor(
        [True, False, True, False, True, False, True, True], device=device
    )
    n_radial = len(radial)  # capture full length before masking
    with multi.masked(mask):
        expected = full_alphas[:, mask[:n_radial]]
        assert torch.equal(radial.alphas, expected)


def test_masked_applies_to_all_per_splat_params(multi, device):
    """Every per-splat parameter of a contained primitive is masked consistently."""
    radial = multi["radial"]
    cubic = multi["cubic"]
    mask = _mask_keep_odd(len(multi), device)
    n_radial = len(radial)  # full length, captured before masking
    with multi.masked(mask):
        r_keep = mask[:n_radial]
        c_keep = mask[n_radial:]
        assert radial.alphas.shape[1] == int(r_keep.sum())
        assert radial.centroids.shape[1] == int(r_keep.sum())
        assert radial.color_1.shape[1] == int(r_keep.sum())
        assert radial.color_2.shape[1] == int(r_keep.sum())
        assert cubic.alphas.shape[1] == int(c_keep.sum())
        assert cubic.centroids.shape[1] == int(c_keep.sum())
        assert cubic.color_1.shape[1] == int(c_keep.sum())
        assert cubic.color_2.shape[1] == int(c_keep.sum())


def test_mask_state_restored_on_exit(multi, device):
    """After the context, per-splat params see the unmasked tensor again."""
    radial = multi["radial"]
    cubic = multi["cubic"]
    mask = torch.ones(len(multi), dtype=torch.bool, device=device)
    mask[1::2] = False
    with multi.masked(mask):
        pass
    assert radial.alphas.shape[1] == 5
    assert cubic.alphas.shape[1] == 3


def test_mask_state_restored_on_exception(multi, device):
    """Even if the body raises, the mask is unwound on exit."""
    radial = multi["radial"]
    mask = torch.ones(len(multi), dtype=torch.bool, device=device)
    mask[:] = True
    mask[0] = False
    with pytest.raises(RuntimeError, match="boom"), multi.masked(mask):
        assert radial.alphas.shape[1] == 4
        raise RuntimeError("boom")
    assert radial.alphas.shape[1] == 5


def test_outer_then_inner_multi_mask_compose(multi, device):
    """A second ``MultiPrimitive.masked`` stacks on top of the first.

    With mask-aware ``len()``, the inner mask must be sized to the outer
    masked total (not the full ``len(multi)``). The inner mask slices the
    outer-masked sub-tensor per primitive, so a slot is kept iff its outer
    AND inner bits are both True.
    """
    radial = multi["radial"]
    cubic = multi["cubic"]
    outer = torch.tensor(
        [True, False, True, False, True, False, True, True], device=device
    )
    with multi.masked(outer):
        assert radial.alphas.shape[1] == 3
        assert cubic.alphas.shape[1] == 2
        assert len(multi) == 5  # outer masked total
        # Inner mask of length 5 (the outer masked total), keeping 2 slots.
        inner = torch.tensor([True, False, True, False, False], device=device)
        with multi.masked(inner):
            assert radial.alphas.shape[1] == 2
            assert cubic.alphas.shape[1] == 0
        # Inner exited; outer mask still active.
        assert radial.alphas.shape[1] == 3
        assert cubic.alphas.shape[1] == 2
    # Outer exited; full tensors visible.
    assert radial.alphas.shape[1] == 5
    assert cubic.alphas.shape[1] == 3


def test_primitive_masked_directly_inside_multi_masked(multi, device):
    """A child primitive can re-mask itself directly inside a multi context."""
    radial = multi["radial"]
    outer = torch.ones(len(multi), dtype=torch.bool, device=device)
    outer[1::2] = False  # radial indices 0,2,4 kept, cubic indices 0,2 kept
    with multi.masked(outer):
        assert radial.alphas.shape[1] == 3
        inner = torch.tensor([True, False, True], device=device)
        with radial.masked(inner):
            assert radial.alphas.shape[1] == 2
        assert radial.alphas.shape[1] == 3
    assert radial.alphas.shape[1] == 5


def test_masked_preserves_grad_history(multi, device):
    """Masked slicing keeps tensors attached to the autograd graph."""
    radial = multi["radial"]
    mask = torch.ones(len(multi), dtype=torch.bool, device=device)
    mask[1::2] = False
    with multi.masked(mask):
        a = radial.alphas
        assert a.requires_grad
        a.sum().backward()
    # Gradients should be set only on kept rows in the unmasked param.
    g = dict(radial.named_grads())["alphas"]
    assert g is not None
    expected = torch.zeros(5, device=device)
    expected[0::2] = 1.0
    assert torch.allclose(g, expected)


def test_masked_full_true_is_identity(multi, device):
    """An all-True mask of length len(multi) preserves all per-splat params."""
    radial = multi["radial"]
    cubic = multi["cubic"]
    full = torch.ones(len(multi), dtype=torch.bool, device=device)
    pre_r = radial.alphas.detach().clone()
    pre_c = cubic.alphas.detach().clone()
    with multi.masked(full):
        assert torch.equal(radial.alphas, pre_r)
        assert torch.equal(cubic.alphas, pre_c)


def test_masked_with_all_false_yields_zero_length(multi, device):
    """An all-False mask leaves each primitive with zero rows."""
    radial = multi["radial"]
    cubic = multi["cubic"]
    none = torch.zeros(len(multi), dtype=torch.bool, device=device)
    with multi.masked(none):
        assert radial.alphas.shape[1] == 0
        assert cubic.alphas.shape[1] == 0
    assert radial.alphas.shape[1] == 5
    assert cubic.alphas.shape[1] == 3


def test_masked_ignores_extra_length(multi, device):
    """Extra trailing elements beyond len(multi) are silently truncated.

    ``MultiPrimitive.masked`` slices the mask per primitive via
    ``mask[si:ei]``; surplus elements past the last primitive are never
    read and do not raise. (Under-length masks would produce a shorter
    slice for the last primitive and surface as a shape mismatch when
    per-splat parameters are accessed inside the context.)
    """
    radial = multi["radial"]
    cubic = multi["cubic"]
    over = torch.ones(len(multi) + 3, dtype=torch.bool, device=device)
    over[1::2] = False  # pattern: [T,F,T,F,T,F,T,F,T,F,T]
    with multi.masked(over):
        assert radial.alphas.shape[1] == 3  # mask[:5]=[T,F,T,F,T]
        assert cubic.alphas.shape[1] == 1  # mask[5:8]=[F,T,F]
    assert radial.alphas.shape[1] == 5
    assert cubic.alphas.shape[1] == 3


def test_nested_multi_mask_ignores_supplied_indices(multi, device):
    """Supplied indices are ignored in nested contexts, matching MaskStack."""
    radial = multi["radial"]
    cubic = multi["cubic"]
    outer = torch.tensor([True, False, True, False, True, False, True, True], device=device)
    inner = torch.tensor([True, False, True, False, False], device=device)
    bogus = torch.arange(3, device=device)
    with multi.masked(outer):
        with multi.masked(inner, indices=bogus):
            assert radial.alphas.shape[1] == 2
            assert cubic.alphas.shape[1] == 0
        assert radial.alphas.shape[1] == 3
        assert cubic.alphas.shape[1] == 2


def test_unmasked_suspends_children(multi, device):
    """``MultiPrimitive.unmasked`` suspends every child's mask frames."""
    radial = multi["radial"]
    cubic = multi["cubic"]
    mask = torch.ones(len(multi), dtype=torch.bool, device=device)
    mask[1::2] = False
    with multi.masked(mask):
        assert multi.active
        assert radial.active and cubic.active
        with multi.unmasked():
            assert not multi.active
            assert not radial.active and not cubic.active
            assert radial.alphas.shape[1] == 5
            assert cubic.alphas.shape[1] == 3
        assert multi.active
        assert radial.alphas.shape[1] == 3
        assert cubic.alphas.shape[1] == 1
    assert not multi.active


def test_nomask_method_on_multi_sees_unmasked_children(multi, device):
    """A @nomask method on MultiPrimitive reads full child parameters."""
    expected = [g["params"].shape[0] for g in multi.param_groups()]
    mask = torch.ones(len(multi), dtype=torch.bool, device=device)
    mask[1::2] = False
    with multi.masked(mask):
        sizes = [g["params"].shape[0] for g in multi.param_groups()]
    assert sizes == expected


def test_masked_batched_partitions_by_value_range_with_tight_width(device):
    """Packed global indices are partitioned by value range, keeping width tight.

    Children must gather only their own active subset rather than their full
    raw size, otherwise batched sampling materialises dense ``(B, Nc, N)``
    intermediates for every child.
    """
    radial = RadialFreqPrimitive(size=64).to(device)
    cubic = CubicFanPrimitive(size=64).to(device)
    multi = MultiPrimitive({"radial": radial, "cubic": cubic})
    full_r = radial.alphas.detach().clone()
    full_c = cubic.alphas.detach().clone()
    # Global indices: radial 3, 17, 61 and cubic 64+5=69, 64+40=104.
    indices = torch.tensor([[3, 17, 61, 69, 104]], device=device)
    valid = torch.tensor([[True] * 5], device=device)
    with multi.masked_batched(indices, valid):
        assert radial.alphas.shape[1] <= indices.shape[1]
        assert cubic.alphas.shape[1] <= indices.shape[1]
        assert torch.equal(radial.alphas[0, :3], full_r[0, [3, 17, 61]])
        assert torch.equal(cubic.alphas[0, :2], full_c[0, [5, 40]])
