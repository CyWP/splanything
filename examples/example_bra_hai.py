"""Fit CubicFanPrimitive fans to the Brazil/Haiti touchline photo —
subject-focused (flag + referee + player), with a vortex-spiral theta
field giving the rotating flow — then re-render as a 3600x1200 panorama.

Structured after example_por_cro.py: a single cubic-fan primitive seeded
from a subject density map, refined by thresholds/grad/map splits, its
thetas pulled toward a vortex angle map (regularizer + per-epoch momentum
nudge — the rotating grid), and at generate time re-rendered with pinned
vortex rotations, radial-ray modulation and a palette skew.

Region masks (derived from the target photo, alpha channel = mask):
  bra_hai_1_flag_mask.png    checkered linesman flag
  bra_hai_1_referee_mask.png the referee
  bra_hai_1_players_mask.png the two figures (Haiti #19 + referee)
  bra_hai_1_crowd_mask.png   stands
  bra_hai_1_pitch_mask.png   green field
  bra_hai_1_boards_mask.png  LED boards (red/purple/blue)

Run with ``-t/--train`` to train and ``-g/--generate`` to re-render.
"""

import argparse
import glob
import math
import os
from pathlib import Path

import torch
from jaxtyping import Float
from torch import Tensor
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts

from splanything.primitives import (
    CubicFanPrimitive,
)
from splanything.primitives.initializers import MappedInitializer
from splanything.rendering import SampleOutput, Sampler
from splanything.rendering.processors import (
    ColorSkewSampleProcessor,
    FlexibleSampleProcessor,
    MultiSampleProcessor,
    VecSampleProcessor,
)
from splanything.rendering.rasterizers import (
    MultiRasterizer,
    ProbabilisticRasterizer,
    WeightedRasterizer,
)
from splanything.training import OptimizerWrapper, Trainer
from splanything.training.callbacks import (
    PreviewWindow,
    StatsPanel,
)
from splanything.training.callbacks.preview_window import _WINDOWS
from splanything.training.losses import L2Loss, SSIMLoss
from splanything.training.refinement.processors import MapCriterionProcessor
from splanything.training.refinement.rules import (
    GradSplit,
    MapSplit,
    PrimitiveCeiling,
    ThresholdFilter,
    ThresholdSplit,
)
from splanything.training.regularizers import (
    AttributeMap,
    AttributeProximity,
    AttributeRange,
)
from splanything.utils.img import ImgUtils, Splimage

# Device and output folder: checkpoints, previews and the final render are
# saved under base_folder / run_name.
device = torch.device("cuda:0")
run_name = "BraVHai"
base_folder = Path("../test_runs").resolve()
run_folder = base_folder / run_name
# Set a seed to make runs reproducible; None keeps random initialization.
seed = None
if seed is not None:
    torch.manual_seed(seed)

# Final panorama: the content canvas plus the outward margins must total
# exactly OUT_H x OUT_W pixels.
OUT_H, OUT_W = 1200, 3600
GEN_PADDING = (300, 400, 450, 650)  # (top, bottom, left, right)

# Vortex centre (the flag) and spiral twist, in normalized scene
# coordinates — the rotating grid's angle field.
VORTEX_CX, VORTEX_CY = 0.60, 0.57
VORTEX_TWIST = 2.5  # rad of extra rotation per unit radius


def load_masks():
    """Load the region masks as Splimage masks (full resolution)."""
    paths = {
        "crowd": "../assets/bra_hai_1_crowd_mask.png",
        "pitch": "../assets/bra_hai_1_pitch_mask.png",
        "boards": "../assets/bra_hai_1_boards_mask.png",
        "flag": "../assets/bra_hai_1_flag_mask.png",
        "players": "../assets/bra_hai_1_players_mask.png",
        "referee": "../assets/bra_hai_1_referee_mask.png",
    }
    return {
        name: Splimage(path, mask_mode="A", as_mask=True)
        for name, path in paths.items()
    }


def subject_density(msk):
    """Seed density: heavily on the flag and the referee, then the
    player, a little board texture — and nothing anywhere else."""
    return (
        msk["flag"] * 3.0
        + msk["referee"] * 1.5
        + msk["players"] * 0.8
        + msk["boards"] * 0.2
    )


def subject_focus(msk):
    """Focus map: strong on the subjects (flag + referee + player),
    fading out over the rest of the frame — the loss, splitting and
    vortex flow all key off this."""
    subject = (msk["flag"] * 2.0 + msk["players"] + msk["referee"] * 1.5).clamp(
        0.0, 1.0
    )
    return subject.expand(80).blur(60)


def vortex_turns():
    """Spiral angle field in fan-theta units (turns) around the flag:
    pure vortex plus a twist that winds up with radius."""
    H, W = 1092, 1948
    yn, xn = torch.meshgrid(
        torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij"
    )
    vx, vy = xn - VORTEX_CX, yn - VORTEX_CY
    return Splimage(
        (torch.atan2(vy, vx) + VORTEX_TWIST * (vx**2 + vy**2).sqrt()) / (2 * math.pi)
    )


def get_primitive():
    # Cubic-fan splats seeded inside the subject regions: the
    # MappedInitializer samples each centroid from the subject density
    # (dilated a little, like por_cro), so all fans start on the
    # subjects — nothing is initialized in the far field.
    msk = load_masks()
    cubic = CubicFanPrimitive(
        size=30,
        initializers={
            "centroids": MappedInitializer(subject_density(msk).expand(60) + 1e-3),
        },
    ).to(device)
    return cubic


def train():
    # Pick a usable X display before tkinter initialises (XWayland
    # sessions keep their cookie under /run/user/<uid>; without it the
    # window fails with "Authorization required").
    if not ensure_display():
        print("No usable X display found; previews will be save-only.")
    prev_H = 1080
    prev_W = 1080
    # Target photo (scaled down for speed) and the subject focus map
    # (scaled to match): the loss is strong on the subjects and simply
    # zero everywhere else.
    tgt = Splimage("../assets/bra_hai_1.png").to(device).scale(0.25)
    msk = {name: m.to(device).scale(0.25) for name, m in load_masks().items()}
    focus = subject_focus(msk)
    loss_weights = focus * 1.05
    vortex = vortex_turns().to(device)
    # Primitive
    prim = get_primitive()
    prim.adjust_to_canvas(tgt.H, tgt.W)

    # Refinement rules (por_cro's schedule): cull faded splats, split
    # oversized areas and high-gradient regions, split by position via
    # the focus map, cap the total splat count.
    alpha_cull = ThresholdFilter(
        attr_name="alphas", threshold=0.1, interval=52, comparison="OVER"
    )
    area_split = ThresholdSplit("areas", 0.03, interval=83, comparison="OVER")
    grad_split = GradSplit(threshold=0.04, interval=201, attr_names=["centroids"])
    map_split = MapSplit(focus.blur(5) * 0.02 + 0.005, interval=137)
    ceiling = PrimitiveCeiling(1000)
    prim.add_split_rule(map_split)
    prim.add_filter_rule(alpha_cull)
    prim.add_filter_rule(ceiling)
    prim.add_split_rule(grad_split)
    prim.add_split_rule(area_split)

    # Rule processor: scale the gradient-split criterion by the focus map
    # so splitting concentrates on the subjects.
    map_proc = MapCriterionProcessor(focus * 0.6 + 0.4)
    grad_split.add_processor(map_proc)
    area_split.add_processor(map_proc)

    # Training sampler: renders the full image each epoch; max_batch
    # bounds the per-step compute budget.
    train_H, train_W = tgt.H, tgt.W
    sampler = Sampler.train_sampler(
        train_H,
        train_W,
        patch_size=96,
        max_batch=100000,
        device=device,
    )

    # Callbacks: live preview rendered at twice the content resolution
    # (padded to the display viewport) plus a console stats panel.
    vis_H, vis_W = tgt.H * 2, tgt.W * 2
    H_pad = int(prev_H - vis_H)
    W_pad = int(prev_W - vis_W)
    vis_sampler = Sampler(
        H=vis_H,
        W=vis_W,
        patch_size=256,
        max_batch=1000000,
        padding=(H_pad // 2, H_pad // 2, W_pad // 3, W_pad * 2 // 3),
        device=device,
    )
    train_callbacks = [
        SelfHealingPreview(
            frequency=5,
            show_target=False,
            sampler=vis_sampler,
            save_folder=run_folder / "train_preview",
        ),
        StatsPanel(),
    ]

    # Optimizer with per-parameter learning-rate modifiers and a cosine
    # schedule with warm restarts; the 100 pre-steps start training
    # mid-cycle instead of at the peak learning rate.
    optimizer = OptimizerWrapper(prim, AdamW, lr=0.005)
    scheduler = CosineAnnealingWarmRestarts(
        optimizer._optimizer, T_0=200, eta_min=0.001
    )
    for _ in range(100):
        scheduler.step()
    # Losses own their target image; the focus map weights reconstruction
    # on the subjects and is simply zero elsewhere.
    losses = {
        "L2": (L2Loss(tgt, weight_map=loss_weights), 1.0),
        "SSIM": (SSIMLoss(tgt, weight_map=focus), 0.1),
    }
    # Regularizers (por_cro's set): push the two fan colors apart, keep
    # alphas high, pull thetas toward the vortex angle field, and keep
    # splat areas in a sane range.
    prim.add_regularizer(
        "Color Push",
        AttributeProximity(["color_1", "color_2"], mode="PUSH"),
        weight=1e-8,
    )
    prim.add_regularizer("Alpha Target", AttributeRange("alphas", min=0.6), weight=12.0)
    prim.add_regularizer(
        "Theta Map",
        AttributeMap(vortex, "thetas"),
        weight=1.0,
    )
    prim.add_regularizer(
        "Area_floor", AttributeRange("areas", min=1e-6, max=0.25), weight=1.0
    )

    # Trainer drives epochs; the loop body runs after every epoch and
    # nudges thetas toward the vortex angle map (momentum 0.995) — the
    # rotating grid.
    trainer = Trainer(
        run_name,
        prim,
        sampler=sampler,
        optimizer=optimizer,
        scheduler=scheduler,
        losses=losses,
        callbacks=train_callbacks,
        base_folder=base_folder,
    )
    for _ in trainer.train():
        with torch.no_grad():
            prim.update_parameters(
                {
                    "thetas": 0.005 * vortex.mask_sample(prim.centroids)[0].squeeze(-1)
                    + 0.995 * prim.thetas
                }
            )


def generate():
    """Re-render the trained fans at high resolution with vortex-pinned
    rotations, radial-ray modulation and a palette skew."""
    gen_H = OUT_H - GEN_PADDING[0] - GEN_PADDING[1]  # content height
    gen_W = OUT_W - GEN_PADDING[2] - GEN_PADDING[3]  # content width
    # Load the trained checkpoint; adapt splat size to the larger canvas.
    prim = get_primitive()
    prim.load(run_folder / "primitive.pt")
    prim.requires_grad_(False)
    prim = prim.to(device)
    prim.adjust_to_canvas(gen_H, gen_W)
    msk = subject_focus(load_masks()).to(device).resize(gen_H, gen_W)
    vortex = vortex_turns().to(device)

    # Pin fan angles to the vortex spiral and fade small splats so they
    # do not dominate the high-res render.
    prim.thetas[:] = vortex.mask_sample(prim.centroids)[0].squeeze(-1)
    areas = prim.areas
    areas_weight = 1 - ((areas - areas.min()) / (areas.max() - areas.min())) * 0.5 + 0.5
    prim.alphas[:] = prim.alphas * areas_weight

    # Sample processors for the final look: a slight weight sharpening
    # on the subjects, plain weights outside, and a color skew toward
    # the Brazil/Haiti palette; radial rays are modulated along each
    # fan's dominant axis on top.
    exp_proc = FlexibleSampleProcessor(
        lambda s, p: SampleOutput(s.rgb, s.weights**1.1, s.co)
    )
    reg_proc = FlexibleSampleProcessor(lambda s, p: s)
    color_proc = ColorSkewSampleProcessor(
        torch.tensor(
            [[1.0, 0.65, 0.0], [0.25, 0.0, 1.0], [0.95, 0.8, 0.65], [0.0, 0.0, 0.0]]
        ).to(device),
        sigma=4.0,
        reduction="MIN",
        rescale=True,
    )

    proc = MultiSampleProcessor(
        [(exp_proc, msk.blur(40)), (reg_proc, 1 - msk.blur(40)), (color_proc, 2.0)],
        normalize_weights=True,
    )

    # Rays: modulate weights along each splat's dominant axis to draw
    # radial rays at high frequency.
    def _radius_proc(s, p, x, y):
        ax_1, ax_2 = p.axes
        ax = torch.where((p.range_1 > p.range_2)[:, None], ax_1, ax_2)  # [N, 2]
        delta = torch.stack([x, y], dim=-1)  # [Nc, N, 2]
        proj = (delta * ax).sum(dim=-1)  # [Nc, N]
        W = s.weights * (torch.cos(proj * 500) * 0.2 + 0.8)
        return SampleOutput(s.rgb, W, s.co)

    radius_proc = VecSampleProcessor(
        proc,
        _radius_proc,
    )
    prim.add_sample_processor(radius_proc)

    # Rasterizer blend: weighted aggregation on the subject halo, Monte
    # Carlo sampling outside.
    rast = MultiRasterizer(
        [
            (WeightedRasterizer(), msk.blur(200)),
            (ProbabilisticRasterizer(top_k=50), 1 - msk.blur(200)),
        ]
    )

    # Inference sampler over the large canvas (content plus margins; the
    # padded output is exactly OUT_H x OUT_W), then render and save.
    sampler = Sampler(
        gen_H,
        gen_W,
        patch_size=756,
        max_batch=10000000,
        rasterizer=rast,
        padding=GEN_PADDING,
        device=device,
        low_vram=False,
    )

    # Output
    out = sampler.rasterize(prim, verbose=True)
    assert out.shape[-2:] == (OUT_H, OUT_W), (
        f"Output must be exactly {OUT_W}x{OUT_H}, got {out.shape[-1]}x{out.shape[-2]}."
    )
    img = ImgUtils.tensor2pil(out)
    img.save(run_folder / "output.png")
    print(f"Saved output to {run_folder}.")


def ensure_display() -> bool:
    """Find an X display tkinter can actually open a window on.

    Shells launched without the session's X cookie (e.g. over SSH, from
    cron, or from an agent harness) fail against the desktop's XWayland
    display with "Authorization required". Probes the current DISPLAY
    first, then every socket in /tmp/.X11-unix, each against the known
    cookie locations (mutter's XWayland auth, GDM, ~/.Xauthority); the
    first working combination is exported via DISPLAY/XAUTHORITY.

    Returns:
        True when a display connects (tkinter must not have been
        initialised yet); False when none does — previews then fall back
        to save-only.
    """
    import tkinter as tk

    def _can_connect() -> bool:
        try:
            root = tk.Tk()
            root.withdraw()
            root.destroy()
            return True
        except Exception:
            return False

    if _can_connect():
        return True
    uid = os.getuid()
    # Mutter's XWayland cookie is a hidden dotfile whose casing varies
    # (".mutter-Xwaylandauth.*"), so glob case-insensitively across both
    # hidden and visible locations.
    auths = sorted(
        set(
            glob.glob(f"/run/user/{uid}/.*[Xx]*w*auth*")
            + glob.glob(f"/run/user/{uid}/*[Xx]auth*")
            + glob.glob(f"/run/user/{uid}/gdm/Xauthority")
            + [os.path.expanduser("~/.Xauthority")]
        )
    )
    displays = sorted(
        f":{socket.rsplit('X', 1)[1]}" for socket in glob.glob("/tmp/.X11-unix/X*")
    )
    current = (os.environ.get("DISPLAY"), os.environ.get("XAUTHORITY"))
    for display in displays:
        for auth in auths:
            os.environ["DISPLAY"] = display
            os.environ["XAUTHORITY"] = auth
            if _can_connect():
                print(f"Preview display: DISPLAY={display} XAUTHORITY={auth}")
                return True
    if current[0] is None:
        os.environ.pop("DISPLAY", None)
    else:
        os.environ["DISPLAY"] = current[0]
    if current[1] is None:
        os.environ.pop("XAUTHORITY", None)
    else:
        os.environ["XAUTHORITY"] = current[1]
    return False


class SelfHealingPreview(PreviewWindow):
    """PreviewWindow that re-probes displays while the window has never
    opened: if the environment gains a usable display mid-run (or the
    first attempt had stale auth), the next refresh opens the window;
    otherwise it degrades to save-only previews (library-side)."""

    def run(self, trainer: Trainer, stage: str):
        window = _WINDOWS.get(self.window_title)
        if window is not None and window._toplevel is None:
            ensure_display()
        super().run(trainer, stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--train", action="store_true", help="Train")
    parser.add_argument("-g", "--generate", action="store_true", help="Generate")
    args = parser.parse_args()
    if args.train:
        train()
    if args.generate:
        generate()


if __name__ == "__main__":
    main()
