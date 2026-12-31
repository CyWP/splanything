"""Regression tests for review findings on the Primitive interface and mask protocol."""

import typing

import pytest
import torch
from torch import nn

from splx.primitives import (
    GaussianPrimitive,
    MetaPrimitive,
    MultiPrimitive,
    ParamDef,
)
from splx.primitives import base as base_mod
from splx.primitives import meta as meta_mod
from splx.primitives import multi as multi_mod
from splx.primitives.refinement_mask import BranchMask, LeafMask
from splx.rendering import Sampler
from splx.training import OptimizerWrapper, Trainer
from splx.training.losses import L2Loss
from splx.training.refinement.rules import ThresholdFilter
from splx.utils.img import ImageTensor, Size


def _all_param_ids(primitive) -> set[int]:
    ids = set()
    if hasattr(primitive, "per_splat_parameters"):
        ids.update(id(p) for _, p in primitive.per_splat_parameters())
    if hasattr(primitive, "primitives"):
        for child in primitive.primitives.values():
            ids.update(_all_param_ids(child))
    if getattr(primitive, "primitive", None) is not None and hasattr(
        primitive.primitive, "per_splat_parameters"
    ):
        ids.update(_all_param_ids(primitive.primitive))
    return ids


def _opt_ids(opt: OptimizerWrapper) -> set[int]:
    return {
        id(g["params"][0] if isinstance(g["params"], list) else g["params"])
        for g in opt.param_groups
    }


def _filter_child(child, opt, threshold=0.999, root_path=()):
    child.add_filter_rule(ThresholdFilter("alphas", threshold=threshold, interval=1))
    keep = child.check_filter()
    assert keep is not None
    child.filter(keep)
    opt.filter(child.param_groups(), keep, root_path=root_path)


# --- 1 / 2: exact path matching and mask path coverage ------------------------


def test_direct_refinement_of_splat_child_preserves_meta_groups():
    torch.manual_seed(0)
    child = GaussianPrimitive(4)
    meta = MetaPrimitive(child, size=4, primitive_trainable=True)
    opt = OptimizerWrapper(meta, torch.optim.Adam, lr=1e-3)
    opt.step()

    _filter_child(child, opt, root_path=("primitive",))
    assert _opt_ids(opt) == _all_param_ids(meta)


def test_direct_refinement_inside_multi_meta_preserves_siblings():
    torch.manual_seed(0)
    child = GaussianPrimitive(4)
    m = MetaPrimitive(child, size=4, primitive_trainable=True)
    root = MultiPrimitive({"m": m, "other": GaussianPrimitive(4)})
    opt = OptimizerWrapper(root, torch.optim.Adam, lr=1e-3)
    opt.step()

    _filter_child(m, opt, root_path=("m",))
    assert _opt_ids(opt) == _all_param_ids(root)


def test_direct_refinement_in_nested_multi_preserves_siblings():
    torch.manual_seed(0)
    x = GaussianPrimitive(4)
    root = MultiPrimitive({"a": MultiPrimitive({"x": x, "y": GaussianPrimitive(4)})})
    opt = OptimizerWrapper(root, torch.optim.Adam, lr=1e-3)
    opt.step()

    _filter_child(x, opt, root_path=("a", "x"))
    assert _opt_ids(opt) == _all_param_ids(root)


def test_leaf_mask_for_group_respects_path_depth():
    mask = LeafMask(torch.tensor([True, False]))
    assert mask.for_group(("centroids",)) is not None
    assert mask.for_group(("primitive", "centroids")) is None
    branch = BranchMask({"a": mask})
    assert branch.for_group(("a", "centroids")) is not None
    assert branch.for_group(("b", "centroids")) is None


# --- 3 / 4 / 5 / 6: serialization ---------------------------------------------


def test_nested_dollar_paramdef_metadata_restored():
    inner = MultiPrimitive(
        {"x": GaussianPrimitive(2, param_defs={"thetas": ParamDef(True, False, None)})}
    )
    outer = MultiPrimitive({"a": inner})
    loaded = MultiPrimitive({"a": MultiPrimitive({"x": GaussianPrimitive(2)})})
    loaded.load_state_dict(outer.state_dict(), strict=False)
    assert not loaded["a"]["x"]._param_defs["thetas"].trainable


def test_nested_param_defs_metadata_restored():
    inner = GaussianPrimitive(4, param_defs={"thetas": ParamDef(True, False, None)})
    meta = MetaPrimitive(inner, size=2)
    loaded_inner = GaussianPrimitive(4)
    loaded = MetaPrimitive(loaded_inner, size=2)
    loaded.load_state_dict(meta.state_dict(), strict=False)
    assert not loaded_inner._param_defs["thetas"].trainable


def test_size_and_update_params_after_different_size_load():
    saved = GaussianPrimitive(6)
    loaded = GaussianPrimitive(2)
    loaded.load_state_dict(saved.state_dict(), strict=False)
    assert loaded.size == 6
    assert len(loaded) == 6
    loaded.update_params()
    loaded.add_parameter("extra", torch.rand(6), per_splat=True, trainable=False)
    with loaded.masked_batched(
        torch.tensor([[0, 1, 2]]), torch.tensor([[True, True, True]])
    ):
        assert loaded.centroids.shape == (1, 3, 2)


def test_per_splat_buffer_resized_on_load():
    saved = MetaPrimitive(GaussianPrimitive(3), size=6, modify_scale=False)
    loaded = MetaPrimitive(GaussianPrimitive(3), size=2, modify_scale=False)
    loaded.load_state_dict(saved.state_dict(), strict=False)
    assert len(loaded) == 6
    assert loaded.size == 6
    assert loaded._buffers["scales_1"].shape == (6,)
    assert "scales_1" not in loaded._parameters


# --- 7 / 8 / 14: parameter updates, indexing, cat ------------------------------


def test_update_parameters_preserves_buffers_and_size():
    p = MetaPrimitive(GaussianPrimitive(2), size=4, modify_scale=False)
    p.filter(torch.tensor([True, False, True, False]))
    assert p.size == 2
    assert "scales_1" in p._buffers
    assert "scales_1" not in p._parameters
    assert "centroids" in p._parameters


def test_getitem_returns_indexed_splat():
    p = GaussianPrimitive(4)
    q = p[torch.tensor([True, False, True, False])]
    assert len(q) == 2
    assert q.size == 2
    assert q.centroids.shape == (1, 2, 2)


def test_cat_does_not_add_dummy_splat_and_meta_cat_is_explicit():
    q = GaussianPrimitive.cat([GaussianPrimitive(2), GaussianPrimitive(2)])
    assert len(q) == 4
    with pytest.raises(NotImplementedError):
        MetaPrimitive.cat([MetaPrimitive(GaussianPrimitive(2))])


# --- 9 / 10 / 11: trainer rollback and optimizer state alignment ---------------


def test_trainer_rolls_back_primitive_on_optimizer_failure():
    class BrokenOptimizer(OptimizerWrapper):
        def filter(self, *args, **kwargs):
            raise RuntimeError("sync failed")

    torch.manual_seed(0)
    p = GaussianPrimitive(4)
    p.add_filter_rule(ThresholdFilter("alphas", threshold=0.999, interval=1))
    opt = BrokenOptimizer(p, torch.optim.Adam, lr=1e-3)
    sampler = Sampler.train_sampler(Size(16, 16), patch_size=8)
    target = ImageTensor(torch.rand(1, 3, 16, 16))
    trainer = Trainer(
        "rollback", p, sampler, opt, {"loss": (L2Loss(target), 1.0)},
        [], base_folder="/tmp/opencode/test_review_rollback",
    )
    try:
        with pytest.raises(RuntimeError, match="sync failed"):
            trainer.exec_epoch()
    finally:
        trainer._log_handler.close()
        trainer._pkg_logger.removeHandler(trainer._log_handler)
    assert len(p) == 4


def test_nameless_group_fallback_with_branch_mask():
    p = MultiPrimitive({"a": GaussianPrimitive(3), "b": GaussianPrimitive(3)})
    opt = OptimizerWrapper(p, torch.optim.Adam, lr=1e-3)
    opt.step()
    for g in opt.param_groups:
        g.pop("name")
    keep = BranchMask({"a": LeafMask(torch.tensor([True, False, True]))})
    p.filter(keep)
    opt.filter(p.param_groups(), keep)  # must not raise AttributeError on mask=None
    assert p.param_groups()[0]["params"] in opt.param_groups[0]["params"]


def test_stable_trainable_param_state_not_sliced():
    p = GaussianPrimitive(4)
    stable = nn.Parameter(torch.randn(4))
    p.register_parameter("global_gain", stable)
    p._stable_params.add("global_gain")
    p._param_defs["global_gain"] = ParamDef(False, True, (4,))
    opt = OptimizerWrapper(p, torch.optim.Adam, lr=1e-3)
    (stable**2).sum().backward()
    opt.step()
    assert opt.state[stable]["exp_avg"].shape == (4,)
    keep = torch.tensor([True, False, True, False])
    p.filter(keep)
    opt.filter(p.param_groups(), keep)
    assert opt.state[stable]["exp_avg"].shape == (4,)


# --- 12 / 13 / 16: masking and caching ----------------------------------------


def test_multi_nested_masked_under_masked_batched():
    m = MultiPrimitive({"a": GaussianPrimitive(5), "b": GaussianPrimitive(5)})
    indices = torch.tensor([[0, 1, 2, 5, 6], [0, 3, 5, 8, 9]])
    valid = torch.ones_like(indices, dtype=torch.bool)
    inner = torch.tensor([
        [True, False, True, True, False, False, True, True, False, True],
        [False, True, True, False, True, True, False, True, False, True],
    ])
    with m.masked_batched(indices, valid):
        with m.masked(inner):
            assert m["a"]._mask_stack.indices[0, :2].tolist() == [0, 2]
            assert m["b"]._mask_stack.indices[1, :2].tolist() == [0, 4]


def test_reindex_mismatched_mask_types_is_noop():
    split = LeafMask(torch.tensor([True, False]))
    assert split.reindex(BranchMask({"a": LeafMask(torch.tensor([True, True]))})) is split
    branch = BranchMask({"a": LeafMask(torch.tensor([True, False]))})
    assert branch.reindex(LeafMask(torch.tensor([True, True]))) is branch


def test_meta_cache_properties_propagates_to_child():
    child = GaussianPrimitive(3)
    meta = MetaPrimitive(child, size=2)
    assert not child._cache_active
    with meta.cache_properties():
        assert meta._cache_active
        assert child._cache_active
    assert not meta._cache_active
    assert not child._cache_active


# --- 18: annotations resolvable -----------------------------------------------


def test_separator_contract_lives_with_mask_paths():
    from splx.primitives import CHILD_SEP, SUBPARAM_SEP, join_path, split_path

    assert join_path(("a",), "centroids") == f"a{SUBPARAM_SEP}centroids"
    assert split_path(join_path(("a",), "centroids")) == ("a", "centroids")
    assert split_path("_aspect_ratio") is None

    m = MultiPrimitive({"a": GaussianPrimitive(2)})
    assert any(g["name"] == join_path(("a",), g["path"][-1]) for g in m.param_groups())
    assert join_path(("a",), "centroids") in m.state_dict()

    meta = MetaPrimitive(GaussianPrimitive(2), size=2, primitive_trainable=True)
    assert any(g["name"].startswith(CHILD_SEP) for g in meta.param_groups())


def test_public_annotations_resolve():
    for module in (base_mod, meta_mod, multi_mod):
        for value in vars(module).values():
            if isinstance(value, type) and value.__module__ == module.__name__:
                typing.get_type_hints(value)
