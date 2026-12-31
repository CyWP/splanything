"""Tests for the Primitive interface, Splat, and container behavior."""

import pytest
import torch
from torch import nn

from splx.primitives import (
    BranchMask,
    CubicFanPrimitive,
    GaussianPrimitive,
    LeafMask,
    MetaPrimitive,
    MultiPrimitive,
    Primitive,
    RefinementMask,
    Splat,
)
from splx.rendering import Sampler
from splx.training import OptimizerWrapper, Trainer
from splx.training.losses import L2Loss
from splx.training.refinement.rules import ThresholdFilter, ThresholdSplit
from splx.utils.img import ImageTensor, Size


@pytest.fixture
def device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _multi(device=None):
    m = MultiPrimitive({"a": GaussianPrimitive(4), "b": CubicFanPrimitive(3)})
    if device is not None:
        m.to(device)
    return m


def test_hierarchy_and_interface():
    with pytest.raises(TypeError):
        Primitive()

    assert "sample_rgb" in Primitive.__abstractmethods__
    assert "sample_weights" in Primitive.__abstractmethods__
    assert issubclass(Splat, Primitive)
    assert issubclass(GaussianPrimitive, Splat)
    assert issubclass(MetaPrimitive, Splat)
    assert issubclass(MultiPrimitive, Primitive)
    assert not issubclass(MultiPrimitive, Splat)

    m = _multi()
    assert not hasattr(m, "add_parameter")
    assert not hasattr(m, "per_splat_parameters")
    assert not hasattr(m, "stable_parameters")
    assert not hasattr(m, "named_grads")
    assert not hasattr(m, "update_params")


def test_multi_refinement_and_unbatched_contexts():
    m = _multi()
    areas = torch.cat([m["a"].areas[0], m["b"].areas[0]])
    m.add_filter_rule(ThresholdFilter("areas", threshold=areas.median().item(), interval=1))
    m.add_split_rule(ThresholdSplit("areas", threshold=areas.median().item(), comparison="UNDER", interval=1))

    keep = m.check_filter()
    split = m.check_split()
    assert isinstance(keep, BranchMask)
    assert isinstance(split, BranchMask)
    assert keep.children.keys() <= m.primitives.keys()
    assert split.children.keys() <= m.primitives.keys()

    with m.unbatched():
        assert not m.active
    mask = torch.tensor([True, False, True, True, True, False, True])
    with m.masked(mask):
        assert len(m) == 5
        assert m.check_filter() is None or isinstance(m.check_filter(), BranchMask)


def test_multi_cache_properties_and_scale():
    m = _multi()
    before = m["a"].sigma_1[0].detach().clone()
    m.scale(4.0)
    assert torch.allclose(m["a"].sigma_1[0], before * 2.0)

    assert not m["a"]._cache_active
    with m.cache_properties():
        assert m["a"]._cache_active
        assert m["b"]._cache_active
    assert not m["a"]._cache_active
    assert not m["b"]._cache_active


def test_multi_cat_append_and_canvas():
    m1, m2 = _multi(), _multi()
    cat = MultiPrimitive.cat([m1, m2])
    assert set(cat.primitives) == {"a", "b"}
    assert len(cat) == len(m1) + len(m2)

    assert cat.adjust_to_canvas(90, 180) is cat
    assert cat._aspect_ratio.item() == pytest.approx(0.5)
    assert all(p._aspect_ratio.item() == pytest.approx(0.5) for p in cat.primitives.values())


def test_splat_append_and_cat_preserve_parameter_types():
    p = GaussianPrimitive(2).append(GaussianPrimitive(3))
    assert len(p) == 5
    assert isinstance(p._parameters["centroids"], nn.Parameter)

    q = GaussianPrimitive.cat([GaussianPrimitive(2), GaussianPrimitive(2)])
    assert len(q) == 4
    assert isinstance(q._parameters["centroids"], nn.Parameter)


def test_meta_multi_state_dict_roundtrip():
    meta = MetaPrimitive(_multi(), size=2)
    assert meta.load_state_dict(meta.state_dict(), strict=True).unexpected_keys == []

    outer = MultiPrimitive({"m": MetaPrimitive(GaussianPrimitive(2), size=2), "g": GaussianPrimitive(3)})
    assert outer.load_state_dict(outer.state_dict(), strict=True).unexpected_keys == []


def test_meta_sample_rgb_and_weights():
    meta = MetaPrimitive(GaussianPrimitive(3), size=2)
    co = torch.rand(1, 5, 2)
    sample = meta(co)
    assert meta.sample_rgb(co).shape == sample.rgb.shape
    assert meta.sample_weights(co).shape == sample.weights.shape
    assert torch.allclose(meta.sample_rgb(co), sample.rgb)
    assert torch.allclose(meta.sample_weights(co), sample.weights)

    with meta.masked(torch.tensor([True, False])):
        assert meta.sample_rgb(co).shape == (1, 5, 3, 3)
        assert meta.sample_weights(co).shape == (1, 5, 3)

    multi = MultiPrimitive({"m": meta, "g": GaussianPrimitive(2)})
    sample = multi(co)
    assert multi.sample_rgb(co).shape == sample.rgb.shape
    assert multi.sample_weights(co).shape == sample.weights.shape


def test_trainer_with_multi_primitive_and_refinements(device):
    torch.manual_seed(0)
    p = _multi(device)
    areas = torch.cat([p["a"].areas[0], p["b"].areas[0]])
    p.add_filter_rule(ThresholdFilter("areas", threshold=areas.median().item(), interval=1))
    p.add_split_rule(
        ThresholdSplit("areas", threshold=areas.median().item(), comparison="UNDER", interval=1)
    )
    target = ImageTensor(torch.rand(1, 3, 16, 16, device=device))
    sampler = Sampler.train_sampler(Size(16, 16), patch_size=8, device=device)
    opt = OptimizerWrapper(p, torch.optim.Adam, lr=1e-3)
    trainer = Trainer(
        "multi_interface", p, sampler, opt, {"loss": (L2Loss(target), 1.0)},
        [], base_folder="/tmp/opencode/test_multi_interface",
    )
    try:
        trainer.exec_epoch()
    finally:
        trainer._log_handler.close()
        trainer._pkg_logger.removeHandler(trainer._log_handler)

    assert len(p) > 0
    for g in opt.param_groups:
        state = opt.state[g["params"][0]]
        if state:
            assert state["exp_avg"].shape == g["params"][0].shape


def test_refinement_mask_tree_operations():
    assert RefinementMask.coerce(None) is None
    leaf = RefinementMask.coerce(torch.tensor([True, False, True, False]))
    assert isinstance(leaf, LeafMask)
    assert RefinementMask.coerce({"a": None}) is None

    keep = RefinementMask.coerce(
        {"a": torch.tensor([True, False, True]), "b": None}
    )
    split = RefinementMask.coerce(
        {
            "a": torch.tensor([True, True, True]),
            "b": torch.tensor([False, True]),
        }
    )
    assert isinstance(keep, BranchMask) and isinstance(split, BranchMask)
    assert torch.equal(split.for_group(("a", "centroids")), torch.tensor([True, True, True]))
    assert split.for_group(("c", "centroids")) is None
    assert split.for_group(("b", "centroids")).shape == (2,)

    reindexed = split.reindex(keep)
    assert torch.equal(reindexed.for_group(("a", "centroids")), torch.tensor([True, True]))
    assert torch.equal(reindexed.for_group(("b", "centroids")), split.for_group(("b", "centroids")))
    assert torch.equal(leaf.reindex(LeafMask(torch.tensor([True, False, True, False]))).as_leaf(),
                       torch.tensor([True, True]))


def test_param_group_paths():
    assert all(g["path"] == (g["name"],) for g in GaussianPrimitive(2).param_groups())

    multi = _multi()
    assert all(len(g["path"]) == 2 and g["path"][0] in multi.primitives for g in multi.param_groups())

    meta = MetaPrimitive(GaussianPrimitive(2), size=2, primitive_trainable=True)
    own = [g["path"] for g in meta.param_groups() if not g.get("child_owned")]
    child = [g["path"] for g in meta.param_groups() if g.get("child_owned")]
    assert all(len(p) == 1 for p in own)
    assert all(len(p) == 2 and p[0] == "primitive" for p in child)


def test_meta_trainable_child_groups_survive_meta_and_child_refinement():
    from splx.training.refinement.rules import ThresholdFilter

    torch.manual_seed(0)
    child = MultiPrimitive({"a": GaussianPrimitive(4), "b": GaussianPrimitive(4)})
    meta = MetaPrimitive(child, size=4, primitive_trainable=True)
    opt = OptimizerWrapper(meta, torch.optim.Adam, lr=1e-3)

    def owned_ids():
        ids = {id(p) for _, p in meta.per_splat_parameters()}
        for c in child.primitives.values():
            ids.update(id(p) for _, p in c.per_splat_parameters())
        return ids

    def opt_ids():
        return {
            id(g["params"][0] if isinstance(g["params"], list) else g["params"])
            for g in opt.param_groups
        }

    meta.add_filter_rule(ThresholdFilter("alphas", threshold=0.9, interval=1))
    keep = meta.check_filter()
    meta.filter(keep)
    opt.filter(meta.param_groups(), keep)
    assert opt_ids() == owned_ids()

    opt.step()
    keep2 = child.check_filter()
    child.filter(keep2)
    opt.filter(child.param_groups(), keep2)
    assert opt_ids() == owned_ids()


