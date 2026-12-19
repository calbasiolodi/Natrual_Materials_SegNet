"""
Hybrid Training & Pixel-Wise Evaluation Script (`src/train_eval.py`).

Responsibilities:
  1. Class-balanced `256x256` patch dataset (`MineralPatchDataset`) with 8-fold dihedral
     augmentations to counter severe mineral class imbalance (0.77% PGMs, 2.39% Voids).
  2. Vectorized reinforcement reward (`compute_rl_reward`) combining:
       - Anti-BMS halo suppression (-15.0) around silicate-hosted PGMs
       - Hole-vs-Plagioclase separation (-12.0)
       - Strict 95% Plagioclase specificity (-8.5 for non-95% alteration speckles)
  3. Hybrid loss trainer (`train_model`): 2.0*WeightedCE + 0.5*SCST_PG + 0.8*ExpReward + 0.25*TV.
  4. Quantitative evaluator (`evaluate_pixel_metrics`, `evaluate_checkpoint`) computing
     IoU, Dice / F1, Precision, and Recall against manual annotations & 5-class targets.

Usage:
  Training + Eval:
    python -m src.train_eval --image <bse.png> --annotations <labels.json> --epochs 16 --output-dir <dir>
  Evaluation only:
    python -m src.train_eval --eval-only --checkpoint <model.pth> --image <bse.png> --annotations <labels.json> --output-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.deploy import predict_tiled
from src.model import CLASSES, PipelineConfig, SegNet, load_checkpoint, resolve_device, save_checkpoint, seed_everything
from src.processing import (
    build_feature_tensor,
    build_priors,
    extract_tescan_scale_um_per_px,
    load_bse_image,
    parse_labelme_annotations,
    postprocess_prediction,
)


# ---------------------------------------------------------------------------
# Step 1: Class-Balanced Patch Dataset & RL Reward Formulation
# ---------------------------------------------------------------------------

def compute_rl_reward(
    actions: torch.Tensor,
    target_b: torch.Tensor,
    no_bms_ring_b: torch.Tensor,
    hole_b: torch.Tensor,
) -> torch.Tensor:
    """
    Compute pixel-wise RL reward encoding mineralogical constraints:
      - Matches 5-class target (+6.0 / -6.0 baseline)
      - Enforces strict 95% Plagioclase specificity (-8.5 penalty for over-calling Plagioclase)
      - Prevents Hole/Void vs. Plagioclase confusion (-12.0 penalty)
      - Extinguishes false BMS halos around silicate-hosted PGMs (-15.0 penalty)
    """
    reward = torch.where(actions == target_b, 6.0, -6.0)

    is_plag_t = target_b == 0
    is_alt_t = target_b == 1
    reward = torch.where(is_plag_t & (actions == 0), 8.0, reward)
    reward = torch.where(is_plag_t & (actions == 1), -8.0, reward)
    reward = torch.where(is_alt_t & (actions == 1), 7.5, reward)
    reward = torch.where(is_alt_t & (actions == 0), -8.5, reward)

    reward = torch.where(hole_b & (actions == 4), 10.0, reward)
    reward = torch.where(hole_b & (actions == 0), -12.0, reward)
    reward = torch.where((~hole_b) & (actions == 4), -9.0, reward)

    reward = torch.where(no_bms_ring_b & (actions == 2), -15.0, reward)
    reward = torch.where(no_bms_ring_b & (actions == 1), 8.0, reward)
    return reward


class MineralPatchDataset(Dataset):
    """
    Stratified patch sampler targeting minority phases (25% Hole, 25% Plagioclase,
    25% Alteration silicate, 13% Bi-Te PGM, 12% BMS) with 8-fold dihedral augmentations.
    """

    def __init__(self, img_3ch: np.ndarray, priors: dict[str, Any], patch_size: int = 256, n_samples: int = 240, seed: int = 42):
        self.img_3ch = img_3ch
        self.target = priors["target_map"]
        self.no_bms_ring = priors["no_bms_ring"]
        self.hole_mask = priors["hole_mask"]
        self.patch = patch_size
        self.n_samples = n_samples

        _, H, W = img_3ch.shape
        rng = np.random.default_rng(seed)
        pools = {
            "hole": np.argwhere(priors["hole_mask"]),
            "plag": np.argwhere(priors["plag_95_sim"]),
            "alt": np.argwhere(priors["alteration_prior"]),
            "pgm": np.argwhere(priors["pgm_mask"]),
            "bms": np.argwhere(priors["sulfide_core"]),
        }

        self.coords: list[tuple[int, int]] = []
        for _ in range(n_samples):
            u = rng.random()
            if u < 0.25 and len(pools["hole"]) > 0:
                cy, cx = pools["hole"][rng.integers(len(pools["hole"]))]
            elif u < 0.50 and len(pools["plag"]) > 0:
                cy, cx = pools["plag"][rng.integers(len(pools["plag"]))]
            elif u < 0.75 and len(pools["alt"]) > 0:
                cy, cx = pools["alt"][rng.integers(len(pools["alt"]))]
            elif u < 0.88 and len(pools["pgm"]) > 0:
                cy, cx = pools["pgm"][rng.integers(len(pools["pgm"]))]
            elif len(pools["bms"]) > 0:
                cy, cx = pools["bms"][rng.integers(len(pools["bms"]))]
            else:
                cy, cx = rng.integers(0, H), rng.integers(0, W)

            top = int(np.clip(cy - patch_size // 2, 0, max(0, H - patch_size)))
            left = int(np.clip(cx - patch_size // 2, 0, max(0, W - patch_size)))
            self.coords.append((top, left))

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int):
        top, left = self.coords[idx]
        p = self.patch
        x_p = self.img_3ch[:, top : top + p, left : left + p].copy()
        y_p = self.target[top : top + p, left : left + p].copy()
        r_p = self.no_bms_ring[top : top + p, left : left + p].copy()
        h_p = self.hole_mask[top : top + p, left : left + p].copy()

        k = np.random.randint(4)
        x_p, y_p, r_p, h_p = np.rot90(x_p, k, axes=(1, 2)), np.rot90(y_p, k), np.rot90(r_p, k), np.rot90(h_p, k)
        if np.random.rand() < 0.5:
            x_p, y_p, r_p, h_p = np.flip(x_p, axis=2), np.fliplr(y_p), np.fliplr(r_p), np.fliplr(h_p)
        if np.random.rand() < 0.5:
            x_p, y_p, r_p, h_p = np.flip(x_p, axis=1), np.flipud(y_p), np.flipud(r_p), np.flipud(h_p)

        return (
            torch.from_numpy(x_p.copy()).float(),
            torch.from_numpy(y_p.copy()).long(),
            torch.from_numpy(r_p.copy()).bool(),
            torch.from_numpy(h_p.copy()).bool(),
        )


# ---------------------------------------------------------------------------
# Step 2: Hybrid Supervised + Self-Critical RL + Total Variation Trainer
# ---------------------------------------------------------------------------

def train_model(
    image_path: str | Path,
    json_path: str | Path,
    output_dir: str | Path,
    config: PipelineConfig | None = None,
    epochs: int = 16,
    n_samples: int = 240,
    batch_size: int = 8,
    lr: float = 6e-4,
    init_checkpoint: str | Path | None = None,
    scale_ref_tif: str | Path | None = None,
    scale_um_per_px: float | None = None,
) -> tuple[SegNet, dict[str, Any]]:
    """Train 5-class SegNet using weighted Cross-Entropy + SCST Policy Gradient + Total Variation loss."""
    cfg = config or PipelineConfig()
    seed_everything(cfg.seed)
    dev = resolve_device(cfg.device)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prepare features, physical scale, and 95% similarity / hole priors
    bse = load_bse_image(image_path)
    H, W = bse.shape
    px_scale_um = extract_tescan_scale_um_per_px(image_path, scale_ref_tif, scale_um_per_px)
    plag_gt, alt_gt, hole_gt = parse_labelme_annotations(json_path, H, W)
    priors = build_priors(bse, plag_gt, alt_gt, hole_gt)
    img_3ch, _, _ = build_feature_tensor(bse)

    model = SegNet(in_channels=cfg.in_channels, num_classes=cfg.num_classes, base_channels=cfg.base_channels).to(dev)
    if init_checkpoint and os.path.exists(init_checkpoint):
        old_ckpt = torch.load(init_checkpoint, map_location=dev, weights_only=False)
        old_sd = old_ckpt.get("model_state_dict", old_ckpt)
        new_sd = model.state_dict()
        transferred = 0
        for k, v in old_sd.items():
            if k in new_sd and new_sd[k].shape == v.shape:
                new_sd[k] = v
                transferred += 1
        model.load_state_dict(new_sd)
        print(f"Transferred {transferred} matching parameter tensors from {init_checkpoint}.")

    ds = MineralPatchDataset(img_3ch, priors, patch_size=cfg.patch_size, n_samples=n_samples, seed=cfg.seed)
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True, drop_last=len(ds) >= batch_size)

    # Up-weight rare Bi-Te PGM (2.5x) and Hole/Void (3.0x) classes in Cross-Entropy
    ce_criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.2, 1.1, 1.2, 2.5, 3.0], dtype=torch.float32, device=dev))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=2e-5)

    use_amp = cfg.use_amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    t0 = time.time()
    history: list[dict[str, float]] = []
    print(f"Training 5-Class SegNet on {dev} for {epochs} epoch(s) (n_samples={n_samples})...")

    for ep in range(1, epochs + 1):
        model.train()
        ep_rew, ep_loss, n_b = 0.0, 0.0, 0
        for x_b, y_b, r_b, h_b in loader:
            x_b, y_b, r_b, h_b = x_b.to(dev), y_b.to(dev), r_b.to(dev), h_b.to(dev)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x_b)
                probs = F.softmax(logits.float(), dim=1)
                loss_ce = ce_criterion(logits, y_b)

                # Self-Critical Policy Gradient (SCST) baseline & rollout
                greedy_act = torch.argmax(probs, dim=1)
                r_greedy = compute_rl_reward(greedy_act, y_b, r_b, h_b)
                dist = torch.distributions.Categorical(probs.permute(0, 2, 3, 1))
                sample_act = dist.sample()
                r_sample = compute_rl_reward(sample_act, y_b, r_b, h_b)
                loss_pg = -((r_sample - r_greedy).detach() * dist.log_prob(sample_act)).mean()

                # Expected reward across discrete classes
                bsz, ncls, ph, pw = logits.shape
                exp_rew = torch.zeros_like(probs)
                for ci in range(ncls):
                    ci_act = torch.full((bsz, ph, pw), ci, dtype=torch.long, device=dev)
                    exp_rew[:, ci] = compute_rl_reward(ci_act, y_b, r_b, h_b)
                loss_exp = -(probs * exp_rew).sum(dim=1).mean()

                # Total Variation loss suppresses pixel-level choppiness
                tv_loss = torch.abs(probs[:, :, 1:, :] - probs[:, :, :-1, :]).mean() + torch.abs(probs[:, :, :, 1:] - probs[:, :, :, :-1]).mean()
                total_loss = 2.0 * loss_ce + 0.5 * loss_pg + 0.8 * loss_exp + 0.25 * tv_loss

            if scaler is not None:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                optimizer.step()

            ep_rew += float(r_sample.mean().item())
            ep_loss += float(total_loss.item())
            n_b += 1

        scheduler.step()
        avg_r, avg_l = ep_rew / max(n_b, 1), ep_loss / max(n_b, 1)
        history.append({"epoch": ep, "avg_reward": avg_r, "loss": avg_l})
        print(f"  Epoch {ep:02d}/{epochs:02d} | Avg Reward: {avg_r:+.3f} | Loss: {avg_l:+.4f} [{time.time() - t0:.1f}s]")

    ckpt_path = out_dir / "segnet_5class_mineral.pth"
    save_checkpoint(ckpt_path, model, cfg, px_scale_um, extra={"epochs": epochs, "history": history, "plag_stats": priors["plag_stats"]})
    print(f"Saved trained checkpoint: {ckpt_path}")
    return model, {"checkpoint_path": str(ckpt_path), "history": history, "scale_um_per_px": px_scale_um}


# ---------------------------------------------------------------------------
# Step 3: Quantitative Pixel-Wise Evaluation (IoU, Dice/F1, Precision, Recall)
# ---------------------------------------------------------------------------

def evaluate_pixel_metrics(
    pred: np.ndarray,
    gt_mask: np.ndarray,
    class_names: list[str] | None = None,
    ignore_index: int = -1,
) -> dict[str, Any]:
    """Compute per-class IoU, Dice/F1, Precision, Recall, plus macro mIoU and Macro F1."""
    names = class_names or CLASSES
    valid = gt_mask != ignore_index
    p_v, g_v = pred[valid], gt_mask[valid]

    per_class: list[dict[str, Any]] = []
    ious, f1s = [], []
    for ci, cname in enumerate(names):
        gt_c = g_v == ci
        support = int(gt_c.sum())
        if support == 0:
            continue
        pr_c = p_v == ci
        tp, fp, fn = int((pr_c & gt_c).sum()), int((pr_c & (~gt_c)).sum()), int(((~pr_c) & gt_c).sum())
        iou = tp / max(tp + fp + fn, 1)
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
        ious.append(iou)
        f1s.append(f1)
        per_class.append(
            {
                "Class": cname,
                "Support_px": support,
                "IoU": round(iou, 4),
                "Dice_F1": round(f1, 4),
                "Precision": round(tp / max(tp + fp, 1), 4),
                "Recall": round(tp / max(tp + fn, 1), 4),
            }
        )
    return {
        "per_class": per_class,
        "mIoU": round(float(np.mean(ious)) if ious else 0.0, 4),
        "Macro_F1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "Evaluated_px": int(valid.sum()),
    }


def evaluate_checkpoint(
    model: SegNet,
    image_path: str | Path,
    json_path: str | Path,
    output_dir: str | Path,
    config: PipelineConfig | None = None,
) -> dict[str, Any]:
    """Evaluate a SegNet model against sparse LabelMe annotations and the 5-class reference target."""
    cfg = config or PipelineConfig()
    dev = next(model.parameters()).device
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bse = load_bse_image(image_path)
    H, W = bse.shape
    plag_gt, alt_gt, hole_gt = parse_labelme_annotations(json_path, H, W)
    priors = build_priors(bse, plag_gt, alt_gt, hole_gt)
    img_3ch, _, _ = build_feature_tensor(bse)

    raw_pred, _, _ = predict_tiled(model, img_3ch, cfg, device=dev)
    pred = postprocess_prediction(raw_pred, bse)

    # Dense 5-class reference agreement
    ref_metrics = evaluate_pixel_metrics(pred, priors["target_map"], class_names=CLASSES)

    # Sparse direct manual LabelMe ROI agreement
    sparse_gt = np.full((H, W), -1, dtype=np.int64)
    sparse_gt[plag_gt] = 0
    sparse_gt[alt_gt] = 1
    sparse_gt[hole_gt] = 4
    sparse_metrics = evaluate_pixel_metrics(pred, sparse_gt, class_names=CLASSES, ignore_index=-1)

    report = {"image_path": str(image_path), "reference_5class": ref_metrics, "sparse_manual_rois": sparse_metrics}
    with open(out_dir / f"{Path(image_path).stem}_eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n5-Class Reference Validation -> mIoU: {ref_metrics['mIoU']:.4f} | Macro Dice/F1: {ref_metrics['Macro_F1']:.4f}")
    print(f"{'Class':<22} | {'IoU':>6} | {'Dice/F1':>7} | {'Prec':>6} | {'Recall':>6} | {'Support(px)':>11}")
    print("-" * 72)
    for row in ref_metrics["per_class"]:
        print(f"{row['Class']:<22} | {row['IoU']:6.4f} | {row['Dice_F1']:7.4f} | {row['Precision']:6.4f} | {row['Recall']:6.4f} | {row['Support_px']:11,d}")
    return report


# ---------------------------------------------------------------------------
# Step 4: Training & Evaluation CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Hybrid Supervised+RL Training & Evaluation CLI")
    parser.add_argument("--image", required=True, help="SEM BSE micrograph path")
    parser.add_argument("--annotations", required=True, help="LabelMe JSON annotation path")
    parser.add_argument("--output-dir", default="outputs/train_eval", help="Directory for checkpoints and eval_metrics.json")
    parser.add_argument("--checkpoint", default=None, help="Trained checkpoint path (required when --eval-only is set)")
    parser.add_argument("--init-checkpoint", default=None, help="Optional checkpoint for weight transfer during training")
    parser.add_argument("--scale-ref-tif", default=None, help="Optional TESCAN parent TIFF for scale calibration")
    parser.add_argument("--scale-um-per-px", type=float, default=None, help="Explicit um/px override")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run evaluation on --checkpoint")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-samples", type=int, default=240)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    cfg = PipelineConfig(device=args.device)
    dev = resolve_device(cfg.device)

    if args.eval_only:
        if not args.checkpoint:
            raise ValueError("--checkpoint must be provided with --eval-only")
        model, _ = load_checkpoint(args.checkpoint, dev)
        evaluate_checkpoint(model, args.image, args.annotations, args.output_dir, cfg)
    else:
        model, _ = train_model(
            image_path=args.image,
            json_path=args.annotations,
            output_dir=args.output_dir,
            config=cfg,
            epochs=args.epochs,
            n_samples=args.n_samples,
            batch_size=args.batch_size,
            lr=args.lr,
            init_checkpoint=args.init_checkpoint,
            scale_ref_tif=args.scale_ref_tif,
            scale_um_per_px=args.scale_um_per_px,
        )
        evaluate_checkpoint(model, args.image, args.annotations, args.output_dir, cfg)


if __name__ == "__main__":
    main()
