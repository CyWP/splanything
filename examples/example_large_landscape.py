"""Patch-based Gaussian reconstruction of ``assets/large_landscape_test.jpg``.

Trains on the full 3840x2160 landscape using the patched-image training
contract: one ``PatchedCoords`` shared by the target, sampler and losses; the
sampler yields assembled patch batches with patch IDs; the trainer accumulates
gradients over an epoch with a single optimizer step. ``patches_per_backward``
trades VRAM for fewer backward passes, while ``max_batch`` bounds the
coordinate-times-primitive budget of each forward.

A coarse low-resolution stage places structure quickly; the primitive is then
continued at full 4K resolution with patch training and gradient/area-driven
split growth. There is no splat ceiling by default — memory use is one of the
things this script is meant to probe. An optional maintenance stage disables
splitting, culls ineffective splats and fine-tunes to preserve accuracy with
fewer primitives.

Run with ``python example_large_landscape.py`` to train, and with
``--generate`` to re-render the saved checkpoint.
"""

import argparse
import math
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from splx.primitives import GaussianPrimitive
from splx.rendering import Sampler
from splx.training import OptimizerWrapper, Trainer
from splx.training.callbacks import Callback, LoopControl
from splx.training.losses import L2Loss, SSIMLoss
from splx.training.refinement.base import FilterRule
from splx.training.refinement.processors import FlexibleCriterionProcessor
from splx.training.refinement.rules import (
    GradSplit,
    IsoSplit,
    PrimitiveCeiling,
    ThresholdFilter,
    ThresholdSplit,
)
from splx.utils.img import ImageTensor, ImgUtils, PatchedImage

ASSET = Path(__file__).resolve().parent.parent / "assets" / "large_landscape_test.jpg"
BASE_FOLDER = Path(__file__).resolve().parent.parent / "test_runs"
DEVICE = torch.device("cuda:0")


class ProgressLog(Callback):
    """Print loss, splat count, VRAM and elapsed time at a fixed interval."""

    def __init__(self, every: int = 10, total: int = 0, label: str = ""):
        self.every = every
        self.total = total
        self.label = label
        self.t0 = time.perf_counter()

    def epoch_end(self, trainer: Trainer) -> None:
        ep = trainer.epoch
        if ep != 1 and ep % self.every != 0 and ep != self.total:
            return
        stats = " ".join(f"{k}={v:.6g}" for k, v in trainer.last_losses.items())
        peak = torch.cuda.max_memory_allocated(DEVICE) / 2**20
        print(
            f"[{self.label}] epoch {ep:4d}/{self.total} "
            f"splats={len(trainer.primitive):6d} lr={trainer.optimizer.lr:.5f} "
            f"{stats} peak_vram={peak:.0f}MB "
            f"elapsed={time.perf_counter() - self.t0:.1f}s",
            flush=True,
        )


def build_primitive(H: int, W: int, size: int) -> GaussianPrimitive:
    """Create a Gaussian primitive for the given canvas."""
    prim = GaussianPrimitive(size=size).to(DEVICE)
    prim.adjust_to_canvas(H, W)
    return prim


def seed_colors(prim: GaussianPrimitive, tgt: ImageTensor) -> None:
    """Initialize each splat's color from the target at its centroid."""
    co = prim.parameter("centroids", raw=True)
    prim.update_parameters({"color": tgt.image_sample(co)[0, :, :3]})


class IntegratedWeightCriterion(FilterRule):
    """Score splats by integrated Gaussian weight ``alpha * sigma_1 * sigma_2``."""

    def criterion(self, primitive: GaussianPrimitive, **kwargs):
        s1 = primitive.parameter("sigma_1").abs()
        s2 = primitive.parameter("sigma_2").abs()
        return primitive.alphas * s1 * s2

    def judge(self, criterion):
        return torch.ones_like(criterion, dtype=torch.bool)


class GradientImportanceCriterion(FilterRule):
    """Score splats by sensitivity of the loss to their alpha."""

    def criterion(self, primitive: GaussianPrimitive, **kwargs):
        alpha = primitive.parameter("alphas", raw=True)
        grad = alpha.grad
        if grad is None:
            return primitive.alphas.clone()
        return grad.abs() * primitive.alphas

    def judge(self, criterion):
        return torch.ones_like(criterion, dtype=torch.bool)


def add_refinements(
    prim: GaussianPrimitive, args: argparse.Namespace
) -> None:
    """Attach culling and split rules; optionally cap the splat count."""
    alpha_cull = ThresholdFilter(
        "alphas", threshold=args.alpha_threshold, comparison="OVER",
        interval=args.rule_interval,
    )
    def top_fraction(fraction: float, neutral: float = 0.0) -> FlexibleCriterionProcessor:
        """Keep only the top ``fraction`` of criterion values above threshold."""
        def proc(criterion):
            if fraction >= 1.0:
                return criterion
            k = max(1, int(criterion.numel() * fraction))
            cut = torch.topk(criterion, k).values[-1]
            return torch.where(
                criterion >= cut, criterion, torch.full_like(criterion, neutral)
            )
        return FlexibleCriterionProcessor(proc)

    split_proc = top_fraction(args.split_fraction)
    # IsoSplit judges both extremes; neutral 1.0 (isotropic) avoids splitting
    # all non-top splats when the criterion is masked.
    iso_proc = top_fraction(args.split_fraction, neutral=1.0)
    area_split = ThresholdSplit(
        "areas", threshold=args.area_threshold, comparison="OVER",
        interval=args.rule_interval, processors=[split_proc],
    )
    grad_split = GradSplit(
        threshold=args.grad_threshold, interval=args.rule_interval,
        processors=[split_proc],
    )
    iso_split = IsoSplit(
        threshold=args.iso_threshold, interval=args.rule_interval,
        processors=[iso_proc],
    )
    prim.add_filter_rule(alpha_cull)
    prim.add_split_rule(area_split)
    prim.add_split_rule(grad_split)
    if args.iso_threshold > 0:
        prim.add_split_rule(iso_split)
    if args.budget is not None:
        # Constant-budget maintenance: cull low-sensitivity splats on the same
        # cadence as splitting so detail migrates without growing memory.
        prim.add_filter_rule(
            PrimitiveCeiling(
                int(args.budget * (1.0 - args.split_fraction)),
                strategy="rule",
                rule=GradientImportanceCriterion(),
                descending=False,
                interval=args.rule_interval,
            )
        )
    elif args.max_splats is not None:
        prim.add_filter_rule(
            PrimitiveCeiling(
                args.max_splats,
                strategy="rule",
                rule=ThresholdFilter("alphas", threshold=0.0, comparison="OVER"),
                descending=False,
                interval=1,
            )
        )


def run_stage(
    name: str,
    prim: GaussianPrimitive,
    optimizer: OptimizerWrapper,
    tgt: ImageTensor,
    args: argparse.Namespace,
    epochs: int,
    lr: float,
    patch_size: int,
    log_every: int,
) -> None:
    """Train one resolution / refinement stage on a patched target."""
    pimg = PatchedImage(tgt, patch_size=patch_size)
    sampler = Sampler.train_sampler(
        pimg,
        patches_per_backward=args.patches_per_backward,
        max_batch=args.max_batch,
    )
    print(
        f"[{name}] target={tgt.C}x{tgt.H}x{tgt.W} patches={pimg.num_patches} "
        f"({pimg.coords.grid_size}) patches_per_backward={args.patches_per_backward} "
        f"max_batch={args.max_batch} epochs={epochs} splats={len(prim)}",
        flush=True,
    )
    for group in optimizer._optimizer.param_groups:
        mult = (
            args.shape_lr_mult
            if group.get("name") in ("sigma_1", "sigma_2", "thetas")
            else 1.0
        )
        group["lr"] = lr * mult
    scheduler = CosineAnnealingLR(
        optimizer._optimizer, T_max=max(epochs, 1), eta_min=lr * 0.02
    )
    losses = {"L2": (L2Loss(pimg), 1.0)}
    if args.ssim_weight > 0:
        losses["SSIM"] = (SSIMLoss(pimg), args.ssim_weight)
    trainer = Trainer(
        f"{args.run_name}_{name}",
        prim,
        sampler=sampler,
        optimizer=optimizer,
        scheduler=scheduler,
        losses=losses,
        callbacks=[
            LoopControl(epochs=epochs),
            ProgressLog(every=log_every, total=epochs, label=name),
        ],
        base_folder=BASE_FOLDER,
    )
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            for _ in trainer.train():
                if args.save_every and trainer.epoch % args.save_every == 0:
                    trainer.save_checkpoint(trainer.epoch)
        if args.save_every:
            trainer.save_checkpoint()
    finally:
        trainer._log_handler.close()
        trainer._pkg_logger.removeHandler(trainer._log_handler)


def evaluate(name: str, prim: GaussianPrimitive, tgt: ImageTensor, args: argparse.Namespace) -> None:
    """Render the full 4K image, save it, and report reconstruction error."""
    pimg = PatchedImage(tgt, patch_size=args.patch_size)
    sampler = Sampler.train_sampler(
        pimg,
        patches_per_backward=args.patches_per_backward,
        max_batch=args.max_batch,
    )
    with torch.no_grad():
        out = sampler.render(prim)
        diff = out.image() - tgt.image()
        mse = (diff**2).mean().item()
        mae = diff.abs().mean().item()
        psnr = 10 * math.log10(1.0 / max(mse, 1e-12))
        run_folder = BASE_FOLDER / f"{args.run_name}_full"
        run_folder.mkdir(parents=True, exist_ok=True)
        ImgUtils.tensor2pil(out.image()).save(run_folder / f"{name}.png")
        peak = torch.cuda.max_memory_allocated(DEVICE) / 2**20
        print(
            f"[{name}] splats={len(prim)}, MSE={mse:.8f}, MAE={mae:.6f}, "
            f"PSNR={psnr:.2f}dB, peak_vram={peak:.0f}MB",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=1200)
    p.add_argument("--coarse-scale", type=float, default=0.25)
    p.add_argument("--coarse-epochs", type=int, default=150)
    p.add_argument("--maintain-epochs", type=int, default=0)
    p.add_argument("--initial-splats", type=int, default=1000)
    p.add_argument("--max-splats", type=int, default=None)
    p.add_argument("--budget", type=int, default=None)
    p.add_argument("--patch-size", type=int, default=128)
    p.add_argument("--patches-per-backward", type=int, default=1)
    p.add_argument("--max-batch", type=int, default=100_000_000)
    p.add_argument("--rule-interval", type=int, default=10)
    p.add_argument("--grad-threshold", type=float, default=1e-7)
    p.add_argument("--area-threshold", type=float, default=0.0002)
    p.add_argument("--alpha-threshold", type=float, default=0.005)
    p.add_argument("--iso-threshold", type=float, default=3.0)
    p.add_argument("--shape-lr-mult", type=float, default=1.0)
    p.add_argument("--split-fraction", type=float, default=0.03)
    p.add_argument("--prune-to", type=int, default=None)
    p.add_argument("--prune-criterion", choices=["weight", "grad"], default="grad")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--ssim-weight", type=float, default=0.0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default="LargeLandscape")
    p.add_argument("--resume", default=None)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    (BASE_FOLDER / f"{args.run_name}_full").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tgt = ImageTensor(str(ASSET)).to(DEVICE)
    prim = build_primitive(tgt.H, tgt.W, args.initial_splats)
    if args.resume:
        prim.load(args.resume)
        print(f"Resumed primitive from {args.resume}", flush=True)
    else:
        seed_colors(prim, tgt)
    add_refinements(prim, args)
    if args.prune_to is not None:
        prim._split_rules.clear()
        prim.add_filter_rule(
            PrimitiveCeiling(
                args.prune_to,
                strategy="rule",
                rule=(
                    IntegratedWeightCriterion()
                    if args.prune_criterion == "weight"
                    else GradientImportanceCriterion()
                ),
                descending=False,
                interval=1,
            )
        )
    optimizer = OptimizerWrapper(prim, AdamW, lr=args.lr)

    if args.coarse_epochs > 0 and args.coarse_scale < 1.0:
        coarse_tgt = tgt.scale(args.coarse_scale)
        run_stage(
            "coarse",
            prim,
            optimizer,
            coarse_tgt,
            args,
            epochs=args.coarse_epochs,
            lr=args.lr,
            patch_size=max(16, int(args.patch_size * args.coarse_scale)),
            log_every=args.log_every,
        )
        prim.adjust_to_canvas(tgt.H, tgt.W)

    run_stage(
        "full",
        prim,
        optimizer,
        tgt,
        args,
        epochs=args.epochs,
        lr=args.lr * 0.5,
        patch_size=args.patch_size,
        log_every=args.log_every,
    )
    evaluate("reconstruction", prim, tgt, args)

    if args.maintain_epochs > 0:
        # Maintenance: stop splitting, keep culling, fine-tune at low LR.
        prim._split_rules.clear()
        run_stage(
            "maintain",
            prim,
            optimizer,
            tgt,
            args,
            epochs=args.maintain_epochs,
            lr=args.lr * 0.1,
            patch_size=args.patch_size,
            log_every=args.log_every,
        )
        evaluate("maintained", prim, tgt, args)

    print(f"Total training time: {time.perf_counter() - t0:.1f}s", flush=True)


def generate(args: argparse.Namespace) -> None:
    tgt = ImageTensor(str(ASSET)).to(DEVICE)
    prim = build_primitive(tgt.H, tgt.W, args.initial_splats)
    prim.load(BASE_FOLDER / f"{args.run_name}_full" / "primitive.pt")
    prim.requires_grad_(False)
    evaluate("reconstruction", prim, tgt, args)


if __name__ == "__main__":
    args = parse_args()
    if args.generate:
        generate(args)
    else:
        train(args)
