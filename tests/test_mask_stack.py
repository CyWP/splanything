"""Tests for the MaskStack frame state used by Primitive.masked."""

from __future__ import annotations

import pytest
import torch

from splanything.primitives import MaskStack


def _mask(values: list[bool]) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.bool)


def test_active_and_indices_track_push_pop():
    stack = MaskStack()
    assert not stack.active
    assert not stack.batched
    assert stack.indices is None

    mask = _mask([True, False, True, True])
    with stack.push(mask) as frame:
        assert stack.active
        assert not stack.batched
        assert stack.indices is frame.indices
        torch.testing.assert_close(frame.indices, torch.tensor([0, 2, 3]))
        assert frame.raw_size is None
        assert frame.gather_cache == {}
    assert not stack.active
    assert stack.indices is None


def test_push_uses_provided_indices_without_nonzero():
    stack = MaskStack()
    idx = torch.tensor([3, 1], dtype=torch.long)
    with stack.push(_mask([False] * 5), indices=idx) as frame:
        assert frame.indices is idx


def test_compose_rejects_incompatible_nested_mask():
    stack = MaskStack()
    with (
        stack.push(_mask([True, False, True, True])),
        pytest.raises(ValueError, match="incompatible"),
    ):
        stack.compose(_mask([True, False]))


def test_nested_compose_by_raw_and_masked_length():
    stack = MaskStack()
    outer = _mask([True, True, False, True])
    with stack.push(outer):
        inner_full = _mask([True, False, True, True])
        with stack.push(inner_full) as frame:
            torch.testing.assert_close(frame.mask, outer & inner_full)
            torch.testing.assert_close(
                frame.indices, torch.nonzero(outer & inner_full).squeeze(1)
            )
        inner_short = _mask([False, True, True])
        with stack.push(inner_short) as frame:
            assert frame.indices.numel() == 2
            assert frame.mask.sum() == 2


def test_gather_caches_per_name_and_always_adds_leading_axis():
    stack = MaskStack()
    raw = torch.arange(12).view(4, 3)
    inactive = stack.gather("centroids", raw)
    assert inactive.shape == (1, 4, 3)
    torch.testing.assert_close(inactive[0], raw)

    with stack.push(_mask([True, False, True, False])) as frame:
        first = stack.gather("centroids", raw)
        assert frame.raw_size == 4
        assert first.shape == (1, 2, 3)
        torch.testing.assert_close(first[0], raw.index_select(0, torch.tensor([0, 2])))
        assert stack.gather("centroids", raw) is first
        assert stack.gather("other", raw) is not first


def test_gather_extends_indices_for_rows_appended_in_context():
    stack = MaskStack()
    raw = torch.arange(8).view(4, 2)
    with stack.push(_mask([True, False, True, False])) as frame:
        stack.gather("centroids", raw)
        grown = torch.cat([raw, torch.arange(8, 12).view(2, 2)], dim=0)
        out = stack.gather("centroids", grown)
        torch.testing.assert_close(
            out[0], grown.index_select(0, torch.tensor([0, 2, 4, 5]))
        )
        assert frame.raw_size == 6
        assert frame.indices.numel() == 4


def test_batched_frame_gathers_per_row_subsets():
    stack = MaskStack()
    raw = torch.arange(20).view(5, 4)
    idx = torch.tensor([[0, 3, 0], [1, 2, 0]])
    val = torch.tensor([[True, True, False], [True, True, False]])
    mask = MaskStack.mask_from_indices(idx, val, 5)
    torch.testing.assert_close(
        mask,
        torch.tensor(
            [
                [True, False, False, True, False],
                [False, True, True, False, False],
            ]
        ),
    )
    with stack.push(mask, indices=idx, valid=val) as frame:
        assert stack.batched
        assert stack.primitive_count == 3
        out = stack.gather("centroids", raw)
        assert out.shape == (2, 3, 4)
        torch.testing.assert_close(out[0, :2], raw.index_select(0, idx[0, :2]))
        torch.testing.assert_close(out[1, :2], raw.index_select(0, idx[1, :2]))
        assert frame.raw_size == 5
        assert stack.gather("centroids", raw) is out


def test_batched_stack_1d_inner_broadcasts_over_batch():
    stack = MaskStack()
    outer = torch.tensor([[True, True, False, True], [False, True, True, True]])
    with stack.push(outer):
        inner = _mask([True, False, True, False])
        with stack.push(inner) as frame:
            assert stack.batched
            torch.testing.assert_close(frame.mask, outer & inner)
            assert frame.indices.shape[0] == 2
            raw = torch.arange(12).view(4, 3)
            out = stack.gather("centroids", raw)
            assert out.shape == (2, frame.indices.shape[1], 3)


def test_batched_stack_same_batch_dimension_and_rejections():
    stack = MaskStack()
    outer = torch.ones((2, 4), dtype=torch.bool)
    with stack.push(outer):
        inner = torch.tensor([[True, False, False, False], [False, True, False, False]])
        with stack.push(inner) as frame:
            torch.testing.assert_close(frame.mask, inner)
        with pytest.raises(ValueError, match="Batch size mismatch"):
            stack.compose(torch.ones((3, 4), dtype=torch.bool))
        with pytest.raises(ValueError, match="incompatible"):
            stack.compose(_mask([True, False]))


def test_masked_width_nested_mask_rejected_for_batch_gt_one():
    stack = MaskStack()
    outer = torch.ones((2, 4), dtype=torch.bool)
    with stack.push(outer), pytest.raises(ValueError, match="incompatible"):
        stack.compose(_mask([True, False]))


def test_unmasked_suspends_and_restores_frames():
    stack = MaskStack()
    raw = torch.arange(8).view(4, 2)
    with stack.push(_mask([True, False, True, False])):
        masked = stack.gather("centroids", raw)
        with stack.unmasked():
            assert not stack.active
            out = stack.gather("centroids", raw)
            assert out.shape == (1, 4, 2)
            torch.testing.assert_close(out[0], raw)
        assert stack.active
        assert stack.gather("centroids", raw) is masked
    assert not stack.active
