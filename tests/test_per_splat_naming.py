"""Tests for the per-splat naming contract and legacy checkpoint metadata."""

from __future__ import annotations

import pytest
import torch

from splanything.primitives import (
    GaussianPrimitive,
    MultiPrimitive,
    ParamDef,
    primitive_property,
    with_sampling_batch,
    with_sampling_batch_result,
)


def test_paramdef_per_splat_serialization_and_legacy_alias():
    d = ParamDef(per_splat=True, trainable=False, channels=(2,), lr_mod=0.5)
    assert d.to_dict()["per_splat"] is True
    assert "batched" not in d.to_dict()

    restored = ParamDef.from_dict({"batched": True, "trainable": False})
    assert restored.per_splat is True
    assert restored.trainable is False
    assert ParamDef.from_dict(d.to_dict()) == d


def test_state_dict_loads_legacy_batched_metadata():
    p = GaussianPrimitive(size=4)
    state = p.state_dict()
    state["_param_defs"]["thetas"]["batched"] = state["_param_defs"]["thetas"].pop(
        "per_splat"
    )

    loaded = GaussianPrimitive(size=4)
    loaded.load_state_dict(state)
    assert loaded._param_defs["thetas"].per_splat is True
    assert "thetas" in dict(loaded.named_parameters())
    assert loaded.is_per_splat("thetas")


def test_multi_state_dict_loads_legacy_child_metadata():
    multi = MultiPrimitive({"g": GaussianPrimitive(size=4)})
    state = multi.state_dict()
    meta = state["g$$thetas"]
    meta["batched"] = meta.pop("per_splat")

    loaded = MultiPrimitive({"g": GaussianPrimitive(size=4)})
    loaded.load_state_dict(state)
    assert loaded.primitives["g"]._param_defs["thetas"].per_splat is True


def test_per_splat_api_and_decorators():
    p = GaussianPrimitive(size=4)
    assert "centroids" in dict(p.per_splat_parameters())
    assert "ref_axis" in dict(p.stable_parameters())

    def _doubled(self):
        return self.alphas * 2

    doubled_prop = primitive_property(per_splat=True, cached=True)(_doubled)

    class Probe(GaussianPrimitive):
        doubled = doubled_prop

        @with_sampling_batch
        def sample_rgb(self, co, **kwargs):
            return super().sample_rgb(co, **kwargs)

        @with_sampling_batch_result
        def sample_weights(self, co, **kwargs):
            return super().sample_weights(co, **kwargs)

    probe = Probe(size=4)
    mask = torch.tensor([1, 0, 1, 0], dtype=torch.bool)
    with probe.masked(mask):
        assert probe.doubled.shape == (1, 2)
        assert probe.sample_rgb(torch.rand(1, 3, 2)).shape == (1, 3, 2, 3)
        assert probe.sample_weights(torch.rand(1, 3, 2)).shape == (1, 3, 2)


def test_parameter_accessor_raw_flag_and_is_per_splat():
    p = GaussianPrimitive(size=4)
    mask = torch.tensor([1, 0, 1, 0], dtype=torch.bool)
    assert p.is_per_splat("centroids")
    assert p.is_per_splat("color")
    assert not p.is_per_splat("ref_axis")
    assert not p.is_per_splat("does_not_exist")

    with pytest.raises(AttributeError):
        p.parameter("does_not_exist", raw=True)
    with pytest.raises(AttributeError):
        p.parameter("does_not_exist")

    raw = dict(p.named_parameters())["centroids"]
    assert p.parameter("centroids", raw=True) is raw
    assert p.parameter("ref_axis", raw=True) is p._buffers["ref_axis"]
    torch.testing.assert_close(p.parameter("centroids"), p.centroids)
    assert p.parameter("ref_axis") is p.ref_axis

    with p.masked(mask):
        assert p.parameter("centroids") is p.centroids
        assert p.parameter("centroids").shape == (1, 2, 2)
        assert p.parameter("centroids", raw=True).shape == (4, 2)
        assert dict(p.per_splat_parameters(raw=False))["centroids"].shape == (1, 2, 2)
        assert dict(p.per_splat_parameters(raw=True))["centroids"] is raw
        assert p.unbatched_attr("centroids").shape == (2, 2)
        assert p.unbatched_attr("color").shape == (2, 3)
    assert p.unbatched_attr("centroids").shape == (4, 2)
    assert p.unbatched_attr("ref_axis").shape == (2,)

