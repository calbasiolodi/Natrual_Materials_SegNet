"""
Scalable Model Deployment Script (`src/deploy.py`).

Responsibilities:
  1. Mini-batched sliding-window tiled inference (`predict_tiled`) with 2D sine-window blending
     and automatic reflection padding for arbitrary micrograph resolutions.
  2. End-to-end deployment helper (`deploy_on_image`) generating composite phase maps, modal
     mineralogy CSVs, PGM/BMS instance & perimeter locking CSVs, summary JSON, and figures.
  3. Portable CLI supporting single micrographs, entire folders, or glob patterns.

Usage:
  python -m src.deploy --input <file|dir|glob> --checkpoint <model.pth> --scale-ref-tif <ref.tif> --output-dir <dir>
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.model import CLASSES, COLORS, DEFAULT_SCALE_UM_PER_PX, PipelineConfig, SegNet, load_checkpoint, resolve_device
from src.processing import (
    build_feature_tensor,
    compute_modal_mineralogy,
    extract_instances_and_contacts,
    extract_tescan_scale_um_per_px,
    load_bse_image,
    plot_insitu_pgm_association,
    plot_modal_bar_charts,
    plot_perimeter_contacts,
    plot_segmentation_comparison,
    postprocess_prediction,
    write_csv,
)


# ---------------------------------------------------------------------------
# Step 1: Scalable Mini-Batched Tiled Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_tiled(
    model: SegNet,
    img_3ch: np.ndarray,
    config: PipelineConfig,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Run sliding-window inference with 2D sine-window blending across arbitrary image dimensions.
    Batches `config.tile_batch_size` patches per forward pass and uses AMP automatically on CUDA.
    """
    dev = torch.device(device) if isinstance(device, str) else device
    model.eval()
    patch, stride = config.patch_size, config.stride
    _, orig_h, orig_w = img_3ch.shape

    # Step 1a: Reflection-pad images smaller than a single tile so inference never fails
    pad_h, pad_w = max(0, patch - orig_h), max(0, patch - orig_w)
    img_pad = np.pad(img_3ch, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect") if (pad_h > 0 or pad_w > 0) else img_3ch

    _, H, W = img_pad.shape
    acc = np.zeros((config.num_classes, H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)

    # Smooth 2D sine taper weights down-weight tile edges to prevent stitch seams
    yy, xx = np.mgrid[:patch, :patch]
    window = (np.sin(np.pi * (yy + 0.5) / patch) * np.sin(np.pi * (xx + 0.5) / patch)).astype(np.float32)

    y_starts = list(range(0, H - patch + 1, stride))
    if (H - patch) % stride != 0 and (H - patch) not in y_starts:
        y_starts.append(H - patch)
    x_starts = list(range(0, W - patch + 1, stride))
    if (W - patch) % stride != 0 and (W - patch) not in x_starts:
        x_starts.append(W - patch)
    coords = [(y, x) for y in y_starts for x in x_starts]

    # Step 1b: Mini-batch inference loop across tile coordinates
    amp_enabled = config.use_amp and dev.type == "cuda"
    for i in range(0, len(coords), config.tile_batch_size):
        batch_coords = coords[i : i + config.tile_batch_size]
        batch_arr = np.stack([img_pad[:, y : y + patch, x : x + patch] for y, x in batch_coords], axis=0)
        x_t = torch.from_numpy(batch_arr).float().to(dev)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            probs_b = F.softmax(model(x_t).float(), dim=1).cpu().numpy()

        for (y, x), pr in zip(batch_coords, probs_b):
            acc[:, y : y + patch, x : x + patch] += pr * window[None]
            wsum[y : y + patch, x : x + patch] += window

    # Step 1c: Crop back to original dimensions and compute PyTorch perimeter contacts
    prob = (acc / np.clip(wsum[None], 1e-6, None))[:, :orig_h, :orig_w]
    pred_map = np.argmax(prob, axis=0).astype(np.int64)
    perim_contacts = model.compute_perimeter_adjacency_torch(
        torch.from_numpy(pred_map),
        class_names=CLASSES,
        pgm_class_idx=3,
        bms_class_idx=2,
        ring_px=config.ring_px,
    )
    return pred_map, prob, perim_contacts


# ---------------------------------------------------------------------------
# Step 2: End-to-End Micrograph Deployment Pipeline
# ---------------------------------------------------------------------------

def deploy_on_image(
    image_path: str | Path,
    model: SegNet,
    output_dir: str | Path,
    px_scale_um: float,
    config: PipelineConfig | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Run segmentation, post-processing, quantitative mineral locking, and deliverable export for one micrograph."""
    cfg = config or PipelineConfig()
    dev = next(model.parameters()).device
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(image_path).stem

    # 1) Load BSE image & build 3-channel feature representation
    bse = load_bse_image(image_path)
    img_3ch, _, _ = build_feature_tensor(bse)

    # 2) Tiled inference & morphological speckle/void refinement
    raw_pred, prob, _ = predict_tiled(model, img_3ch, cfg, device=dev)
    pred = postprocess_prediction(raw_pred, bse)

    # 3) PyTorch perimeter locking summary + calibrated instance segmentation for PGMs & BMS
    model_perim = model.compute_perimeter_adjacency_torch(
        torch.from_numpy(pred),
        class_names=CLASSES,
        pgm_class_idx=3,
        bms_class_idx=2,
        ring_px=cfg.ring_px,
    )
    modal = compute_modal_mineralogy(pred, bse, px_scale_um)
    pgm_instances, pgm_lbl_map, pgm_pop = extract_instances_and_contacts(
        pred, bse, target_class_idx=3, prefix="PGM_", px_scale_um=px_scale_um, min_px=cfg.pgm_min_px, ring_px=cfg.ring_px
    )
    bms_instances, bms_lbl_map, bms_pop = extract_instances_and_contacts(
        pred, bse, target_class_idx=2, prefix="BMS_", px_scale_um=px_scale_um, min_px=cfg.bms_min_px, ring_px=cfg.ring_px
    )

    # 4) Export composite RGB mask, tabular CSVs, and structured JSON
    Image.fromarray(COLORS[pred]).save(out_dir / f"{stem}_composite.png")
    write_csv(out_dir / f"{stem}_modal_mineralogy.csv", modal)
    write_csv(out_dir / f"{stem}_pgm_instances.csv", pgm_instances)
    write_csv(out_dir / f"{stem}_bms_instances.csv", bms_instances)

    summary = {
        "image_path": str(image_path),
        "dimensions_px": [int(bse.shape[1]), int(bse.shape[0])],
        "scale_um_per_px": px_scale_um,
        "modal_mineralogy": modal,
        "torch_model_perimeter_contacts": model_perim,
        "pgm_population_contacts": pgm_pop,
        "bms_population_contacts": bms_pop,
        "num_pgm_instances": len(pgm_instances),
        "num_bms_instances": len(bms_instances),
    }
    with open(out_dir / f"{stem}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 5) Export publication visualizations
    if save_plots:
        plot_segmentation_comparison(bse, pred, modal, out_dir / f"{stem}_segmentation_comparison.png")
        plot_modal_bar_charts(modal, out_dir / f"{stem}_modal_bar_charts.png")
        plot_perimeter_contacts(pgm_instances, bms_instances, pgm_pop, bms_pop, out_dir / f"{stem}_perimeter_contacts.png")
        plot_insitu_pgm_association(bse, pgm_lbl_map, pgm_instances, px_scale_um, out_dir / f"{stem}_pgm_insitu_association_viridis.png")

    return {
        "bse": bse,
        "pred": pred,
        "prob": prob,
        "modal": modal,
        "model_perim": model_perim,
        "pgm_instances": pgm_instances,
        "pgm_lbl_map": pgm_lbl_map,
        "pgm_pop": pgm_pop,
        "bms_instances": bms_instances,
        "bms_lbl_map": bms_lbl_map,
        "bms_pop": bms_pop,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Step 3: Batch Input Resolution & Deployment CLI
# ---------------------------------------------------------------------------

def resolve_input_images(input_arg: str) -> list[Path]:
    """Expand a file path, directory, or glob pattern into a sorted list of image paths."""
    p = Path(input_arg)
    if p.is_file():
        return [p]
    if p.is_dir():
        exts = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
        return sorted([f for f in p.iterdir() if f.suffix.lower() in exts])
    return [Path(m) for m in sorted(glob.glob(input_arg)) if Path(m).is_file()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scalable Deployment CLI for 5-Class SEM-BSE Mineral & In-Situ PGM Locking")
    parser.add_argument("--input", required=True, help="Single image path, directory, or glob pattern")
    parser.add_argument("--checkpoint", required=True, help="Trained 5-class SegNet checkpoint (.pth)")
    parser.add_argument("--output-dir", default="outputs/deploy", help="Output directory")
    parser.add_argument("--scale-ref-tif", default=None, help="Optional TESCAN parent TIFF for scale calibration")
    parser.add_argument("--scale-um-per-px", type=float, default=None, help="Explicit um/px override")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--tile-batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    cfg = PipelineConfig(patch_size=args.patch_size, stride=args.stride, tile_batch_size=args.tile_batch_size, device=args.device)
    dev = resolve_device(cfg.device)
    model, ckpt = load_checkpoint(args.checkpoint, dev)
    images = resolve_input_images(args.input)
    if not images:
        raise FileNotFoundError(f"No input images matched: {args.input}")

    print(f"Loaded checkpoint on {dev} | Deploying on {len(images)} micrograph(s)...")
    for img_path in images:
        px_scale = args.scale_um_per_px or ckpt.get("scale_um_per_px") or DEFAULT_SCALE_UM_PER_PX
        if args.scale_ref_tif or str(img_path).lower().endswith((".tif", ".tiff")):
            px_scale = extract_tescan_scale_um_per_px(img_path, args.scale_ref_tif, args.scale_um_per_px)

        target_out = Path(args.output_dir) / img_path.stem if len(images) > 1 else Path(args.output_dir)
        res = deploy_on_image(img_path, model, target_out, float(px_scale), cfg, save_plots=True)

        print(f"\n[{img_path.name}] Scale = {px_scale:.6f} um/px | PGMs = {len(res['pgm_instances'])} | BMS = {len(res['bms_instances'])}")
        for m in res["modal"]:
            print(f"  - {m['Class']:<22}: {m['Area_pct']:6.2f}% (Solid: {m['Solid_pct']:6.2f}%, {m['Area_um2']:6.2f} um2)")
        for phase_name, pinfo in res["model_perim"].items():
            adj = ", ".join(f"{k}={v:.2f}%" for k, v in pinfo["adjacent_perimeter_pct"].items())
            print(f"  * {phase_name} perimeter -> {adj}")


if __name__ == "__main__":
    main()
