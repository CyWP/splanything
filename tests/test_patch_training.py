"""Tests for patch-batch rendering, patch losses, and patch training."""

from __future__ import annotations

import pytest
import torch

from splx.primitives import GaussianPrimitive
from splx.rendering import Sampler
from splx.training import OptimizerWrapper, Trainer
from splx.training.losses import L1Loss, L2Loss, SSIMLoss
from splx.utils.img import ImageTensor, PatchedImage, Size


def _device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _setup(H=32, W=48, patch_size=16, patches_per_backward=1, max_batch=None, hilbert=False):
    torch.manual_seed(0)
    dev = _device()
    prim = GaussianPrimitive(size=12).to(dev)
    tgt = ImageTensor(torch.rand(1, 4, H, W, device=dev))
    wmap = ImageTensor(torch.rand(1, 1, H, W, device=dev))
    pimg = PatchedImage(tgt, patch_size=patch_size, hilbert=hilbert)
    wimg = pimg.with_image(wmap)
    sampler = Sampler.train_sampler(
        pimg,
        max_batch=max_batch,
        patches_per_backward=patches_per_backward,
    )
    return prim, pimg, wimg, sampler, tgt, wmap


def test_patch_batches_cover_all_patches_and_match_full_render():
    for ppb in (1, 3, 6):
        for max_batch in (None, 3000):
            prim, pimg, _, sampler, _, _ = _setup(
                patches_per_backward=ppb, max_batch=max_batch
            )
            full = sampler.rasterize(prim)
            seen = []
            for batch in sampler.patch_batches(prim):
                assert len(batch.patch_ids) <= ppb
                assert batch.patches.shape[0] == len(batch.patch_ids)
                seen.extend(batch.patch_ids)
                for pid, patch in zip(batch.patch_ids, batch.patches):
                    ph, pw = pimg.coords.patch_shape
                    pi, pj = pid // pimg.coords.grid_size.width, pid % pimg.coords.grid_size.width
                    expected = full[:, :, pi * ph : (pi + 1) * ph, pj * pw : (pj + 1) * pw]
                    assert torch.allclose(patch.unsqueeze(0), expected, atol=1e-6)
            assert sorted(seen) == list(range(pimg.num_patches))


def test_patch_gradient_accumulation_matches_full_render():
    prim, pimg, wimg, sampler, tgt, wmap = _setup(patches_per_backward=2, max_batch=4000)
    loss_fn = L2Loss(pimg, weight_map=wimg)

    for group in sampler.patch_batches(prim):
        s = 0
        for pid, patch in zip(group.patch_ids, group.patches):
            s = s + loss_fn(ImageTensor(patch.unsqueeze(0)), patch_id=pid)
        (s / pimg.num_patches).backward()
    got = {n: p.grad.clone() for n, p in prim.named_parameters()}

    prim.zero_grad(set_to_none=True)
    full_loss = L2Loss(tgt, weight_map=wmap)(sampler.rasterize(prim))
    full_loss.backward()
    expected = {n: p.grad for n, p in prim.named_parameters()}
    for n, value in expected.items():
        assert torch.allclose(got[n], value, atol=1e-6, rtol=1e-5)


def test_trainer_patched_matches_full_image_training():
    for ppb in (1, 4):
        prim, pimg, wimg, sampler, tgt, wmap = _setup(patches_per_backward=ppb)
        opt = OptimizerWrapper(prim, torch.optim.Adam, lr=0.01)
        trainer = Trainer(
            "patched",
            prim,
            sampler,
            opt,
            {
                "L1": (L1Loss(pimg, weight_map=wimg), 0.3),
                "L2": (L2Loss(pimg), 1.0),
            },
            [],
            base_folder="/tmp/opencode/test_patch_training",
        )
        try:
            trainer.epoch = 1
            trainer.exec_epoch()
            patched_losses = dict(trainer.last_losses)
            patched_params = {n: p.detach().clone() for n, p in prim.named_parameters()}
        finally:
            trainer._log_handler.close()
            trainer._pkg_logger.removeHandler(trainer._log_handler)

        torch.manual_seed(0)
        prim2 = GaussianPrimitive(size=12).to(_device())
        full_sampler = Sampler.train_sampler(Size(32, 48), patch_size=None, device=prim2.device)
        opt2 = OptimizerWrapper(prim2, torch.optim.Adam, lr=0.01)
        trainer2 = Trainer(
            "unpatched",
            prim2,
            full_sampler,
            opt2,
            {
                "L1": (L1Loss(tgt, weight_map=wmap), 0.3),
                "L2": (L2Loss(tgt), 1.0),
            },
            [],
            base_folder="/tmp/opencode/test_patch_training",
        )
        try:
            trainer2.epoch = 1
            trainer2.exec_epoch()
            full_losses = dict(trainer2.last_losses)
            full_params = {n: p.detach().clone() for n, p in prim2.named_parameters()}
        finally:
            trainer2._log_handler.close()
            trainer2._pkg_logger.removeHandler(trainer2._log_handler)

        assert patched_losses["L1"] == pytest.approx(full_losses["L1"], rel=1e-4)
        assert patched_losses["L2"] == pytest.approx(full_losses["L2"], rel=1e-4)
        for n, value in full_params.items():
            assert torch.allclose(patched_params[n], value, atol=1e-6)


def test_ssim_loss_with_patched_target():
    prim, pimg, wimg, sampler, _, _ = _setup(patches_per_backward=3)
    trainer = Trainer(
        "ssim_patch",
        prim,
        sampler,
        OptimizerWrapper(prim, torch.optim.Adam, lr=0.01),
        {"SSIM": (SSIMLoss(pimg, weight_map=wimg), 0.1)},
        [],
        base_folder="/tmp/opencode/test_patch_training",
    )
    try:
        trainer.epoch = 1
        trainer.exec_epoch()
        assert torch.isfinite(torch.tensor(trainer.last_losses["SSIM"]))
    finally:
        trainer._log_handler.close()
        trainer._pkg_logger.removeHandler(trainer._log_handler)


def test_trainer_rejects_unreduced_loss():
    prim, pimg, _, sampler, _, _ = _setup()
    with pytest.raises(ValueError, match="reduction='none'"):
        Trainer(
            "unreduced",
            prim,
            sampler,
            OptimizerWrapper(prim, torch.optim.Adam, lr=0.01),
            {"L2": (L2Loss(pimg, reduction="none"), 1.0)},
            [],
            base_folder="/tmp/opencode/test_patch_training",
        )


def test_loss_checks_batch_and_shape():
    _, pimg, _, _, _, _ = _setup()
    loss = L1Loss(pimg)
    with pytest.raises(ValueError, match="does not match output shape"):
        loss(ImageTensor(torch.rand(2, 4, 16, 16, device=_device())), patch_id=0)
    with pytest.raises(ValueError, match="requires a patch_id"):
        loss(ImageTensor(torch.rand(1, 4, 16, 16, device=_device())))


def test_trainer_last_image_is_imagetensor():
    prim, pimg, _, sampler, _, _ = _setup()
    trainer = Trainer(
        "last_image",
        prim,
        sampler,
        OptimizerWrapper(prim, torch.optim.Adam, lr=0.01),
        {"L2": (L2Loss(pimg), 1.0)},
        [],
        base_folder="/tmp/opencode/test_patch_training",
    )
    try:
        img = trainer.last_image()
        assert isinstance(img, ImageTensor)
        assert img.shape == (1, 4, 32, 48)
        other = trainer.last_image(sampler=sampler)
        assert isinstance(other, ImageTensor)
    finally:
        trainer._log_handler.close()
        trainer._pkg_logger.removeHandler(trainer._log_handler)


def test_checkpoint_with_epoch_suffix(tmp_path):
    prim, pimg, _, sampler, _, _ = _setup()
    trainer = Trainer(
        "ckpt_epoch",
        prim,
        sampler,
        OptimizerWrapper(prim, torch.optim.Adam, lr=0.01),
        {"L2": (L2Loss(pimg), 1.0)},
        [],
        base_folder=tmp_path,
    )
    try:
        trainer.save_checkpoint(3)
        assert (trainer.run_folder / "trainer_e3.pt").exists()
        assert (trainer.run_folder / "primitive_e3.pt").exists()
    finally:
        trainer._log_handler.close()
        trainer._pkg_logger.removeHandler(trainer._log_handler)


def test_trainer_accepts_equal_coords_from_distinct_object():
    from splx.utils.img import PatchedCoords

    prim, pimg, _, sampler, _, _ = _setup()
    same = PatchedImage(
        pimg.image,
        coords=PatchedCoords.from_size(
            pimg.coords.spec.size,
            patch_size=pimg.coords.spec.patch_size,
            padding=pimg.coords.spec.padding,
            device=pimg.coords.device,
            hilbert=False,
        ),
    )
    assert same.coords.matches(sampler.coords)
    trainer = Trainer(
        "equal_coords",
        prim,
        sampler,
        OptimizerWrapper(prim, torch.optim.Adam, lr=0.01),
        {"L2": (L2Loss(same), 1.0)},
        [],
        base_folder="/tmp/opencode/test_patch_training",
    )
    trainer._log_handler.close()
    trainer._pkg_logger.removeHandler(trainer._log_handler)


def test_trainer_rejects_mismatched_coords():
    prim, _, _, sampler, _, _ = _setup()
    other = PatchedImage(
        ImageTensor(torch.rand(1, 4, 32, 48, device=_device())), patch_size=8
    )
    with pytest.raises(ValueError, match="sampler's coords"):
        Trainer(
            "mismatch",
            prim,
            sampler,
            OptimizerWrapper(prim, torch.optim.Adam, lr=0.01),
            {"L2": (L2Loss(other), 1.0)},
            [],
            base_folder="/tmp/opencode/test_patch_training",
        )
