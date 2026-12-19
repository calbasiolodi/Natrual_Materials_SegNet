"""
Image Processing, Feature Engineering, Annotation Priors, Instance Metrics, and
Visualization (`src/processing.py`).

Responsibilities:
  1. Load 8/16-bit SEM BSE micrographs and calibrate physical scale from TESCAN TIFF metadata.
  2. Engineer 3-channel inputs [BSE, Local Mean, Local Std] to separate smooth plagioclase
     from textured alteration zones and topographic pit walls.
  3. Parse LabelMe annotations and derive 95% Plagioclase similarity + Hole/Void training priors.
  4. Post-process raw segmentation predictions and compute modal mineralogy & unified
     PGM/BMS instance dimensions + perimeter locking percentages.
  5. Render clean diagnostic figures (including size-sorted Viridis in-situ association maps).

Standalone CLI check:
  python -m src.processing --image <bse.png> --annotations <labels.json> --scale-ref-tif <ref.tif> --output-dir <dir>
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import re
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from matplotlib.colors import Normalize
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from skimage.measure import regionprops

from src.model import CLASSES, COLORS, DEFAULT_SCALE_UM_PER_PX, HEX_COLORS


# ---------------------------------------------------------------------------
# Step 1: Image Loading, TESCAN Scale Calibration & 3-Channel Features
# ---------------------------------------------------------------------------

def load_bse_image(path: str | Path) -> np.ndarray:
    """
    Load an 8-bit or 16-bit SEM BSE image and normalize to uint8 [0, 255].
    16-bit PNGs/TIFFs from TESCAN Essence are scaled via `/ 257.0` so grey levels
    match the 8-bit training distribution.
    """
    raw = np.array(Image.open(path))
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY) if raw.shape[2] >= 3 else raw[:, :, 0]
    if raw.dtype == np.uint16:
        return (raw.astype(np.float32) / 257.0).astype(np.uint8)
    return raw.astype(np.uint8)


def extract_tescan_scale_um_per_px(
    image_path: str | Path,
    scale_ref_tif: str | Path | None = None,
    explicit_um_per_px: float | None = None,
) -> float:
    """
    Resolve pixel size (um/px) in priority order:
      1) Explicit CLI/user override
      2) TESCAN TIFF Tag 50431 or raw tail `PixelSizeX` from `scale_ref_tif` or `image_path`
      3) Calibrated TESCAN CLARA fallback (0.015674028 um/px = 15.674 nm/px)
    """
    if explicit_um_per_px is not None and explicit_um_per_px > 0:
        return float(explicit_um_per_px)

    candidates: list[str | Path] = []
    if scale_ref_tif is not None and os.path.exists(scale_ref_tif):
        candidates.append(scale_ref_tif)
    if str(image_path).lower().endswith((".tif", ".tiff")) and os.path.exists(image_path):
        candidates.append(image_path)

    for cand in candidates:
        # Check structured TIFF tag 50431 first, then fallback to scanning the trailing metadata block
        for reader in ("tag", "tail"):
            try:
                if reader == "tag":
                    with Image.open(cand) as im:
                        raw_tag = im.tag_v2.get(50431)
                        text = raw_tag.decode("utf-8", errors="ignore") if isinstance(raw_tag, bytes) else str(raw_tag or "")
                else:
                    with open(cand, "rb") as f:
                        f.seek(0, os.SEEK_END)
                        f.seek(max(0, f.tell() - 65536))
                        text = f.read().decode("latin1", errors="ignore")
                match = re.search(r"PixelSizeX\s*=\s*([0-9eE.+\-]+)", text)
                if match:
                    return float(match.group(1)) * 1e6  # meters/px -> um/px
            except Exception:
                continue

    print(f"[WARN] No TESCAN PixelSizeX header found; using fallback scale {DEFAULT_SCALE_UM_PER_PX:.6f} um/px.")
    return DEFAULT_SCALE_UM_PER_PX


def build_feature_tensor(bse: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a 2D uint8 BSE image (H, W) into a 3-channel float32 tensor (3, H, W):
      - ch0: Normalized BSE intensity (I / 255)
      - ch1: 9x9 local mean intensity (captures smooth host mineral background)
      - ch2: 9x9 local standard deviation / 15 (highlights grain margins, alteration & pit walls)
    """
    bse_f = bse.astype(np.float32)
    local_mean = cv2.blur(bse_f, (9, 9))
    local_sq_mean = cv2.blur(bse_f ** 2, (9, 9))
    local_std = np.sqrt(np.maximum(0.0, local_sq_mean - local_mean ** 2))

    img_3ch = np.stack(
        [
            bse_f / 255.0,
            local_mean / 255.0,
            np.clip(local_std / 15.0, 0.0, 1.0),
        ],
        axis=0,
    ).astype(np.float32)
    return img_3ch, local_mean, local_std


# ---------------------------------------------------------------------------
# Step 2: LabelMe Parsing & 95% Plagioclase Similarity / Hole Priors
# ---------------------------------------------------------------------------

def parse_labelme_annotations(json_path: str | Path, H: int, W: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize LabelMe shapes (`mask`, `polygon`, `rectangle`, `point`) into Plagioclase, Alteration, and Hole masks."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    plag_gt = np.zeros((H, W), dtype=bool)
    alt_gt = np.zeros((H, W), dtype=bool)
    hole_gt = np.zeros((H, W), dtype=bool)

    for s in data.get("shapes", []):
        lbl = str(s.get("label", "")).strip().lower()
        target = plag_gt if "plag" in lbl else alt_gt if "alt" in lbl else hole_gt if ("hole" in lbl or "void" in lbl) else None
        if target is None:
            continue

        stype = s.get("shape_type", "")
        pts = s.get("points", [])
        if stype == "mask" and s.get("mask") and len(pts) >= 2:
            m_arr = cv2.imdecode(np.frombuffer(base64.b64decode(s["mask"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            if m_arr is None:
                continue
            xmin, xmax = max(0, int(round(min(pts[0][0], pts[1][0])))), min(W, int(round(max(pts[0][0], pts[1][0]))))
            ymin, ymax = max(0, int(round(min(pts[0][1], pts[1][1])))), min(H, int(round(max(pts[0][1], pts[1][1]))))
            if xmax > xmin and ymax > ymin:
                if m_arr.shape != (ymax - ymin, xmax - xmin):
                    m_arr = cv2.resize(m_arr, (xmax - xmin, ymax - ymin), interpolation=cv2.INTER_NEAREST)
                target[ymin:ymax, xmin:xmax] |= (m_arr > 0)
        elif stype == "polygon" and len(pts) >= 3:
            poly = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(poly, [np.array(pts, dtype=np.int32)], 1)
            target |= (poly > 0)
        elif stype == "rectangle" and len(pts) >= 2:
            xmin, xmax = max(0, int(round(min(pts[0][0], pts[1][0])))), min(W, int(round(max(pts[0][0], pts[1][0]))))
            ymin, ymax = max(0, int(round(min(pts[0][1], pts[1][1])))), min(H, int(round(max(pts[0][1], pts[1][1]))))
            target[ymin:ymax, xmin:xmax] = True
        elif stype == "point" and len(pts) >= 1:
            cv2.circle(target.view(np.uint8), (int(round(pts[0][0])), int(round(pts[0][1]))), 12, 1, -1)

    # Give explicit Plagioclase seeds priority over overlapping boxes/points
    alt_gt &= (~plag_gt)
    hole_gt &= (~plag_gt)
    return plag_gt, alt_gt, hole_gt


def build_priors(
    bse: np.ndarray,
    plag_gt: np.ndarray,
    alt_gt: np.ndarray,
    hole_gt: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Construct 5-class statistical & morphological training targets:
      - Plagioclase (0): pixels within the 95% confidence window [mu +/- 1.96*sd] and low texture
        derived from user-annotated Plagioclase.
      - Alteration silicate (1): silicate matrix (< 80 BSE) outside the 95% Plagioclase envelope,
        plus the 6-px transition halo around silicate-hosted PGMs (anti-BMS beam-bloom guard).
      - Chalcopyrite BMS (2): opened bulk sulfide cores (80..165 BSE).
      - Bi-Te PGM (3): opened bright high-Z grains (> 165 BSE, independently EDS-verified).
      - Hole / Void (4): dark topographic depressions (<= 23.5 BSE) and sloping pit rims.
    """
    H, W = bse.shape
    bse_f = bse.astype(np.float32)
    _, local_mean, local_std = build_feature_tensor(bse)
    broad_mean = cv2.GaussianBlur(bse_f, (15, 15), 3.0)

    # Step 2a: Extract reference 95% Plagioclase profile from user annotations
    if plag_gt.any():
        raw_vals = bse_f[plag_gt]
        p90 = float(np.percentile(raw_vals, 90))
        core_mask = plag_gt & (bse_f <= max(p90, 32.0))
        core_vals = bse_f[core_mask] if core_mask.any() else raw_vals
        core_stds = local_std[core_mask] if core_mask.any() else local_std[plag_gt]
        mu_bse, sd_bse = float(np.mean(core_vals)), max(float(np.std(core_vals)), 1.0)
        mu_tex, sd_tex = float(np.mean(core_stds)), max(float(np.std(core_stds)), 0.25)
    else:
        mu_bse, sd_bse, mu_tex, sd_tex = 27.8, 1.5, 1.1, 0.4

    low_95 = max(24.0, mu_bse - 1.96 * sd_bse)
    high_95 = mu_bse + 1.96 * sd_bse
    tex_upper = max(1.85, min(2.4, mu_tex + 1.96 * sd_tex))

    # Step 2b: Detect topographic Holes / Voids via morphological hysteresis
    hole_core = (bse_f <= 23.5) | (local_mean <= 24.2)
    deep_seeds = ndi.binary_opening(bse_f <= 22.5, structure=np.ones((3, 3)))
    hole_rim = (bse_f <= 25.5) & ndi.binary_dilation(deep_seeds, iterations=6)
    hole_mask = ndi.binary_opening(hole_core | hole_rim, structure=np.ones((3, 3)))
    if hole_gt is not None and hole_gt.any():
        hole_mask |= hole_gt
    hole_mask = ndi.binary_closing(hole_mask, structure=np.ones((5, 5))) & (~plag_gt)

    # Step 2c: Enforce 95% similarity & spatial smoothness for Plagioclase
    plag_95 = (
        (local_mean >= low_95)
        & (local_mean <= high_95)
        & (broad_mean <= high_95 + 0.6)
        & (bse_f >= low_95 - 0.8)
        & (bse_f <= high_95 + 1.0)
        & (local_std <= tex_upper)
        & (~hole_mask)
        & (~alt_gt)
    ) | (plag_gt & (bse_f <= high_95 + 2.0) & (~hole_mask))
    plag_95 = ndi.binary_opening(ndi.binary_closing(plag_95, structure=np.ones((5, 5))), structure=np.ones((4, 4)))
    plag_95 &= (~hole_mask) & (~alt_gt)

    # Step 2d: Separate PGM grains, bulk BMS sulfides, and silicate-hosted PGM beam-bloom ring
    pgm_mask = ndi.binary_opening(bse_f > 165.0, structure=np.ones((2, 2)))
    sulfide_core = ndi.binary_opening((bse_f >= 80.0) & (bse_f <= 165.0), structure=np.ones((4, 4)))
    pgm_ring = ndi.binary_dilation(pgm_mask, iterations=6) ^ pgm_mask
    no_bms_ring = pgm_ring & ndi.binary_dilation(bse_f < 75.0, iterations=8) & (~sulfide_core)

    alteration_prior = ((bse_f < 80.0) & (~plag_95) & (~hole_mask) & (~pgm_mask) & (~sulfide_core)) | alt_gt | no_bms_ring

    target_map = np.ones((H, W), dtype=np.int64)
    target_map[plag_95] = 0
    target_map[alteration_prior] = 1
    target_map[sulfide_core] = 2
    target_map[no_bms_ring] = 1
    target_map[pgm_mask] = 3
    target_map[hole_mask] = 4

    return {
        "target_map": target_map,
        "plag_95_sim": plag_95,
        "alteration_prior": alteration_prior,
        "sulfide_core": sulfide_core,
        "pgm_mask": pgm_mask,
        "hole_mask": hole_mask,
        "no_bms_ring": no_bms_ring,
        "local_mean": local_mean,
        "local_std": local_std,
        "plag_stats": {"mu_bse": mu_bse, "sd_bse": sd_bse, "range_95": (low_95, high_95), "tex_upper": tex_upper},
    }


# ---------------------------------------------------------------------------
# Step 3: Post-Processing, Modal Mineralogy & Unified Instance Extraction
# ---------------------------------------------------------------------------

def postprocess_prediction(pred: np.ndarray, bse: np.ndarray, enforce_hole_mask: np.ndarray | None = None) -> np.ndarray:
    """Eliminate isolated Plagioclase salt-and-pepper speckles and refine dark topographic voids."""
    out = pred.copy()
    plag = out == 0
    plag_clean = ndi.binary_closing(ndi.binary_opening(plag, structure=np.ones((3, 3))), structure=np.ones((4, 4)))
    out[plag & (~plag_clean)] = 1
    out[plag_clean] = 0

    pits = enforce_hole_mask if enforce_hole_mask is not None else ndi.binary_opening(bse.astype(np.float32) <= 22.0, structure=np.ones((3, 3)))
    out[(out == 4) | pits] = 4
    return out


def compute_modal_mineralogy(pred: np.ndarray, bse: np.ndarray, px_scale_um: float) -> list[dict[str, Any]]:
    """Compute Total Field-of-View Mode (%) and Void-Free Solid Mineral Mode (%) across all 5 classes."""
    total_px = pred.size
    solid_px = max(int((pred != 4).sum()), 1)
    px_area = px_scale_um ** 2

    modal: list[dict[str, Any]] = []
    for ci, cname in enumerate(CLASSES):
        mask = pred == ci
        cnt = int(mask.sum())
        modal.append(
            {
                "Class": cname,
                "Area_pct": round(100.0 * cnt / total_px, 2),
                "Solid_pct": round(100.0 * cnt / solid_px, 2) if ci != 4 else 0.0,
                "Pixels": cnt,
                "Area_um2": round(cnt * px_area, 2),
                "Mean_BSE": round(float(bse[mask].mean()), 1) if cnt > 0 else 0.0,
                "Color": HEX_COLORS[ci],
            }
        )
    return modal


def extract_instances_and_contacts(
    pred: np.ndarray,
    bse: np.ndarray,
    target_class_idx: int,
    prefix: str,
    px_scale_um: float,
    min_px: int = 20,
    ring_px: int = 4,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, float]]:
    """
    Unified instance segmentation & perimeter contact analyzer for both PGMs (class 3) and BMS (class 2).
    Sorts detected bodies largest -> smallest, measures calibrated dimensions (Area, Deq, Feret Max,
    Major/Minor axes, Aspect Ratio, Perimeter), and computes the % of exterior perimeter shared with
    each neighboring phase.
    """
    lbl_map, _ = ndi.label(pred == target_class_idx)
    props = sorted([p for p in regionprops(lbl_map, intensity_image=bse) if p.area >= min_px], key=lambda p: p.area, reverse=True)
    other_classes = [(ci, CLASSES[ci], "pct_" + re.sub(r"[^A-Za-z0-9]+", "_", CLASSES[ci]).strip("_")) for ci in range(len(CLASSES)) if ci != target_class_idx]

    relabeled = np.zeros_like(lbl_map)
    instances: list[dict[str, Any]] = []
    tot_shell_by_cls = {ci: 0 for ci, _, _ in other_classes}
    tot_shell = 0

    for rank, p in enumerate(props, start=1):
        gm = lbl_map == p.label
        relabeled[gm] = rank

        # Compute maximum caliper length (Feret Max) on the convex hull via cdist
        pts = np.argwhere(gm)
        if len(pts) >= 4:
            try:
                pts = pts[ConvexHull(pts).vertices]
            except Exception:
                pass
        feret_px = float(cdist(pts, pts).max()) + 1.0 if len(pts) > 1 else 1.0

        # Extract exterior contact shell (`ring_px` = 4 -> ~62.7 nm) and tally neighboring phases
        shell = ndi.binary_dilation(gm, iterations=ring_px) & (~gm) & (pred != target_class_idx)
        sh_cnt = int(shell.sum())
        contacts: dict[str, float] = {}
        if sh_cnt > 0:
            sh_vals = pred[shell]
            tot_shell += sh_cnt
            for ci, _, col_key in other_classes:
                cnt = int((sh_vals == ci).sum())
                tot_shell_by_cls[ci] += cnt
                contacts[col_key] = round(100.0 * cnt / sh_cnt, 2)
        else:
            for _, _, col_key in other_classes:
                contacts[col_key] = 0.0

        area_um2 = float(p.area) * (px_scale_um ** 2)
        major_um = float(p.axis_major_length) * px_scale_um
        minor_um = max(float(p.axis_minor_length) * px_scale_um, px_scale_um)
        dominant = max(contacts.items(), key=lambda kv: kv[1])[0].replace("pct_", "").replace("_", " ") if sh_cnt > 0 else "None"

        row: dict[str, Any] = {
            "Grain_ID": f"{prefix}{rank}",
            "Centroid_X_px": round(float(p.centroid[1]), 1),
            "Centroid_Y_px": round(float(p.centroid[0]), 1),
            "Centroid_X_um": round(float(p.centroid[1]) * px_scale_um, 2),
            "Centroid_Y_um": round(float(p.centroid[0]) * px_scale_um, 2),
            "Pixels": int(p.area),
            "Area_um2": round(area_um2, 3),
            "Deq_um": round(2.0 * np.sqrt(area_um2 / np.pi), 3),
            "Feret_Max_um": round(feret_px * px_scale_um, 3),
            "Major_Axis_um": round(major_um, 3),
            "Minor_Axis_um": round(minor_um, 3),
            "Aspect_Ratio": round(major_um / minor_um if minor_um > 0 else 1.0, 2),
            "Perimeter_um": round(max(float(p.perimeter) * px_scale_um, 4.0 * px_scale_um), 3),
            "Mean_BSE": round(float(p.intensity_mean), 1),
            "Dominant_Contact": dominant,
        }
        row.update(contacts)
        instances.append(row)

    pop_summary = {col_key: round(100.0 * tot_shell_by_cls[ci] / max(tot_shell, 1), 2) for ci, _, col_key in other_classes}
    return instances, relabeled, pop_summary


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write a non-empty list of dictionaries to UTF-8 CSV."""
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Step 4: Diagnostic & Publication Visualization Suite
# ---------------------------------------------------------------------------

def plot_segmentation_comparison(bse: np.ndarray, pred: np.ndarray, modal: list[dict[str, Any]], out_path: str | Path, show: bool = False) -> None:
    """Save side-by-side raw SEM BSE micrograph and 5-class phase segmentation map."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 11), dpi=160)
    axes[0].imshow(bse, cmap="gray")
    axes[0].set_title("Input SEM BSE Micrograph", fontsize=13, fontweight="bold")
    axes[1].imshow(COLORS[pred])
    axes[1].set_title(
        f"5-Class SegNet Segmentation (Plag={modal[0]['Area_pct']:.1f}%, Alt={modal[1]['Area_pct']:.1f}%, "
        f"BMS={modal[2]['Area_pct']:.1f}%, PGM={modal[3]['Area_pct']:.2f}%)",
        fontsize=12, fontweight="bold",
    )
    for ax in axes:
        ax.axis("off")
    handles = [mpatches.Patch(color=COLORS[i] / 255.0, label=f"{CLASSES[i]} ({modal[i]['Area_pct']:.2f}%)") for i in range(5)]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=10.5, frameon=True)
    plt.tight_layout(rect=(0, 0.05, 1, 1))
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_modal_bar_charts(modal: list[dict[str, Any]], out_path: str | Path, show: bool = False) -> None:
    """Save Total Field-of-View Mode (%) and Void-Free Solid Mineral Mode (%) bar charts."""
    rows_all = sorted(modal, key=lambda r: r["Area_pct"], reverse=True)
    rows_solid = sorted([r for r in modal if "Hole" not in r["Class"]], key=lambda r: r["Solid_pct"], reverse=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16, 6.2), dpi=160)
    x0 = np.arange(len(rows_all))
    bars0 = ax0.bar(x0, [r["Area_pct"] for r in rows_all], color=[r["Color"] for r in rows_all], width=0.58, edgecolor="#222", zorder=3)
    ax0.set_xticks(x0)
    ax0.set_xticklabels([r["Class"] for r in rows_all], rotation=18, ha="right", fontsize=10.5, fontweight="bold")
    ax0.set_ylabel("Modal Abundance (% Total Area)", fontsize=11.5, fontweight="bold")
    ax0.set_title("A. Total Field-of-View Mode (% Area)", fontsize=12.5, fontweight="bold")
    ax0.set_ylim(0, max([r["Area_pct"] for r in rows_all] + [1.0]) * 1.2)
    ax0.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    for b, r in zip(bars0, rows_all):
        ax0.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{r['Area_pct']:.2f}%\n({r['Area_um2']:.1f} um2)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    y1 = np.arange(len(rows_solid))[::-1]
    bars1 = ax1.barh(y1, [r["Solid_pct"] for r in rows_solid], color=[r["Color"] for r in rows_solid], height=0.55, edgecolor="#222", zorder=3)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([r["Class"] for r in rows_solid], fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Normalized Mineral Mode (% Void-Free Solid)", fontsize=11.5, fontweight="bold")
    ax1.set_title("B. Void-Free Mineral Mode (% Solid Rock)", fontsize=12.5, fontweight="bold")
    ax1.set_xlim(0, max([r["Solid_pct"] for r in rows_solid] + [1.0]) * 1.28)
    ax1.grid(axis="x", linestyle="--", alpha=0.5, zorder=0)
    for b, r in zip(bars1, rows_solid):
        ax1.text(b.get_width() + 1.0, b.get_y() + b.get_height() / 2, f"{r['Solid_pct']:.2f}% ({r['Area_um2']:.1f} um2)", va="center", ha="left", fontsize=9.5, fontweight="bold")

    for ax in (ax0, ax1):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.suptitle("Modal Mineralogy Distribution (5-Class 95% Similarity Model)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_perimeter_contacts(
    pgm_instances: list[dict[str, Any]],
    bms_instances: list[dict[str, Any]],
    pgm_pop: dict[str, float],
    bms_pop: dict[str, float],
    out_path: str | Path,
    show: bool = False,
) -> None:
    """Save population-wide and per-instance perimeter locking bar charts for PGMs and BMS."""
    fig = plt.figure(figsize=(17, 10.5), dpi=160)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.1])

    ax0 = fig.add_subplot(gs[0, 0])
    cats = ["Alteration silicate", "Plagioclase", "Chalcopyrite (BMS)", "Bi-Te PGM", "Hole / Void"]
    pgm_vals = [pgm_pop.get("pct_Alteration_silicate", 0.0), pgm_pop.get("pct_Plagioclase", 0.0), pgm_pop.get("pct_Chalcopyrite_BMS", 0.0), 0.0, pgm_pop.get("pct_Hole_Void", 0.0)]
    bms_vals = [bms_pop.get("pct_Alteration_silicate", 0.0), bms_pop.get("pct_Plagioclase", 0.0), 0.0, bms_pop.get("pct_Bi_Te_PGM", 0.0), bms_pop.get("pct_Hole_Void", 0.0)]
    x = np.arange(len(cats))
    b1 = ax0.bar(x - 0.18, pgm_vals, 0.36, label="Bi-Te PGM", color="#e62633", edgecolor="#222", zorder=3)
    b2 = ax0.bar(x + 0.18, bms_vals, 0.36, label="Chalcopyrite (BMS)", color="#f2a626", edgecolor="#222", zorder=3)
    ax0.set_xticks(x)
    ax0.set_xticklabels(cats, rotation=18, ha="right", fontsize=10, fontweight="bold")
    ax0.set_ylabel("% of Total Phase Perimeter", fontsize=11, fontweight="bold")
    ax0.set_title("A. Population Perimeter Adjacency (PGM vs BMS)", fontsize=12, fontweight="bold")
    ax0.set_ylim(0, 110)
    ax0.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax0.legend()
    for bar in list(b1) + list(b2):
        if bar.get_height() > 0:
            ax0.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1 = fig.add_subplot(gs[0, 1])
    if pgm_instances:
        pgm_rev = pgm_instances[::-1]
        yp = np.arange(len(pgm_rev))
        cols = [("pct_Alteration_silicate", HEX_COLORS[1], "Alteration silicate"), ("pct_Chalcopyrite_BMS", HEX_COLORS[2], "Chalcopyrite (BMS)"), ("pct_Plagioclase", HEX_COLORS[0], "Plagioclase"), ("pct_Hole_Void", HEX_COLORS[4], "Hole / Void")]
        left = np.zeros(len(pgm_rev))
        for key, col, lbl in cols:
            vals = np.array([g.get(key, 0.0) for g in pgm_rev])
            ax1.barh(yp, vals, left=left, color=col, edgecolor="white", label=lbl)
            left += vals
        ax1.set_yticks(yp)
        ax1.set_yticklabels([f"{g['Grain_ID']} ({g['Area_um2']:.2f} um2)" for g in pgm_rev], fontsize=9.5, fontweight="bold")
        ax1.set_xlim(0, 100)
        ax1.legend(loc="lower right", fontsize=8.5)
    ax1.set_xlabel("Perimeter Contact Distribution (%)", fontsize=11, fontweight="bold")
    ax1.set_title("B. Per-Grain PGM Perimeter Adjacency", fontsize=12, fontweight="bold")

    ax2 = fig.add_subplot(gs[1, :])
    top_bms = bms_instances[:20]
    if top_bms:
        xb = np.arange(len(top_bms))
        cols_b = [("pct_Alteration_silicate", HEX_COLORS[1], "Alteration silicate"), ("pct_Plagioclase", HEX_COLORS[0], "Plagioclase"), ("pct_Bi_Te_PGM", HEX_COLORS[3], "Bi-Te PGM"), ("pct_Hole_Void", HEX_COLORS[4], "Hole / Void")]
        bottom = np.zeros(len(top_bms))
        for key, col, lbl in cols_b:
            vals = np.array([g.get(key, 0.0) for g in top_bms])
            ax2.bar(xb, vals, bottom=bottom, color=col, edgecolor="white", width=0.62, label=lbl)
            bottom += vals
        ax2.set_xticks(xb)
        ax2.set_xticklabels([f"{g['Grain_ID']}\n({g['Area_um2']:.1f} um2)" for g in top_bms], rotation=22, ha="right", fontsize=9, fontweight="bold")
        ax2.set_ylim(0, 105)
        ax2.legend(loc="upper right", ncol=4, fontsize=9.5)
    ax2.set_ylabel("Perimeter Contact Distribution (%)", fontsize=11, fontweight="bold")
    ax2.set_title("C. Top BMS Sulfide Bodies Perimeter Adjacency", fontsize=12, fontweight="bold")
    for ax in (ax0, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("PGM & BMS Instance Perimeter Adjacency Analysis", fontsize=14.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_insitu_pgm_association(
    bse: np.ndarray,
    pgm_lbl_map: np.ndarray,
    pgm_instances: list[dict[str, Any]],
    px_scale_um: float,
    out_path: str | Path,
    show: bool = False,
) -> list[dict[str, Any]]:
    """
    Render size-sorted Bi-Te PGM grains shaded with Viridis [0 -> 1] by Alteration Silicate
    Enclosure Coefficient C (in-situ mineral association / perimeter locking on an intact
    thin section, predicting future liberation difficulty).
    """
    if not pgm_instances:
        print("[INFO] No PGM instances >= min_px found; skipping in-situ association plot.")
        return []

    H, W = bse.shape
    viridis = matplotlib.colormaps["viridis"]
    norm = Normalize(vmin=0.0, vmax=1.0)
    props_by_label = {p.label: p for p in regionprops(pgm_lbl_map)}

    grains_vis: list[dict[str, Any]] = []
    for rank, g in enumerate(pgm_instances, start=1):
        p = props_by_label.get(rank)
        if p is None:
            continue
        coeff_alt = g.get("pct_Alteration_silicate", 0.0) / 100.0
        v_rgb = np.array(viridis(norm(coeff_alt))[:3], dtype=np.float32)

        r0, c0, r1, c1 = p.bbox
        y0, y1 = max(0, r0 - 8), min(H, r1 + 8)
        x0, x1 = max(0, c0 - 8), min(W, c1 + 8)
        gm_crop = pgm_lbl_map[y0:y1, x0:x1] == rank
        bse_crop = bse[y0:y1, x0:x1].astype(np.float32)

        v_patch = np.full((*gm_crop.shape, 3), [18, 20, 26], dtype=np.uint8)
        if gm_crop.any():
            bse_g = bse_crop[gm_crop]
            bse_mod = np.clip(1.0 + 0.08 * (bse_g - bse_g.mean()) / max(bse_g.std(), 5.0), 0.86, 1.14)[:, None]
            v_patch[gm_crop] = np.clip(v_rgb[None, :] * bse_mod * 255.0, 0, 255).astype(np.uint8)

        grains_vis.append({**g, "Rank": rank, "Alteration_Coeff": round(coeff_alt, 4), "Hex": matplotlib.colors.to_hex(v_rgb), "Patch_RGB": v_patch, "H": gm_crop.shape[0], "W": gm_crop.shape[1]})

    max_h = max(gv["H"] for gv in grains_vis) + 96
    spacing = 50
    total_w = sum(gv["W"] for gv in grains_vis) + spacing * (len(grains_vis) + 1) + 190
    strip = np.full((max_h, total_w, 3), [18, 20, 26], dtype=np.uint8)

    x_cur = spacing
    centers = []
    for gv in grains_vis:
        gh, gw = gv["H"], gv["W"]
        yt = (max_h - 42 - gh) // 2 + 18
        strip[yt : yt + gh, x_cur : x_cur + gw] = gv["Patch_RGB"]
        centers.append((x_cur + gw / 2.0, yt, yt + gh, gv))
        x_cur += gw + spacing

    sb_2um = int(round(2.0 / px_scale_um))
    sb_x1 = max(sb_2um + 10, total_w - 30)
    sb_x0 = sb_x1 - sb_2um
    sb_y = max_h - 30
    strip[sb_y - 4 : sb_y, sb_x0:sb_x1] = [255, 255, 255]

    fig = plt.figure(figsize=(20, 10.6), dpi=180, facecolor="#12141a")
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.15, 0.34], hspace=0.34)

    ax0 = fig.add_subplot(gs[0, 0], facecolor="#12141a")
    ax0.imshow(strip)
    ax0.text((sb_x0 + sb_x1) / 2.0, sb_y - 9, "2.0 um", color="white", fontsize=10, fontweight="bold", ha="center", va="bottom")
    for cx, yt, yb, gv in centers:
        ax0.text(cx, max(10, yt - 5), f"{gv['Grain_ID']}\n({gv['Alteration_Coeff']:.2f})", color=gv["Hex"], fontsize=8.5, fontweight="bold", ha="center", va="bottom", path_effects=[pe.withStroke(linewidth=2.0, foreground="black")])
        if gv["Rank"] >= 8:
            y_lbl = yb + (8 if gv["Rank"] % 2 == 0 else 28)
            ax0.plot([cx, cx], [yb + 2, y_lbl - 2], color="#7b8494", linewidth=0.9, alpha=0.85)
        else:
            y_lbl = yb + 10
        ax0.text(cx, min(max_h - 4, y_lbl), f"{gv['Area_um2']:.2f} um2", color="#d8dee9", fontsize=8, fontweight="bold", ha="center", va="top")

    ax0.set_title("A. In-Situ Bi-Te PGM Mineral Association & Perimeter Locking (Largest -> Smallest, True Relative Scale | Viridis Coeff C)", color="white", fontsize=12.2, fontweight="bold", pad=12)
    ax0.axis("off")

    gs_cards = gs[1, 0].subgridspec(1, len(grains_vis), wspace=0.14)
    for idx, gv in enumerate(grains_vis):
        ax_g = fig.add_subplot(gs_cards[0, idx], facecolor="#181b24")
        ax_g.imshow(gv["Patch_RGB"])
        ax_g.set_title(gv["Grain_ID"], color=gv["Hex"], fontsize=9, fontweight="bold", pad=4)
        ax_g.set_xlabel(f"{gv['Area_um2']:.3f} um2\n{gv['Deq_um']:.2f} um\nC={gv['Alteration_Coeff']:.2f}", color="#e5e9f0", fontsize=7.5, fontweight="bold")
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        for sp in ax_g.spines.values():
            sp.set_edgecolor(gv["Hex"])
            sp.set_linewidth(1.6)

    fig.add_subplot(gs[2, 0], facecolor="#12141a").axis("off")
    cbar_ax = fig.add_axes([0.16, 0.095, 0.68, 0.025])
    sm = cm.ScalarMappable(cmap=viridis, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("In-Situ Alteration Silicate Perimeter Enclosure Coefficient C [0.00 = No Alteration -> 1.00 = 100% Alteration]", color="white", fontsize=10.5, fontweight="bold")
    cbar.ax.xaxis.set_tick_params(color="white", labelcolor="white")
    cbar.outline.set_edgecolor("white")
    for gv in grains_vis:
        cbar_ax.plot(gv["Alteration_Coeff"], 0.5, "o", color="white", markeredgecolor="black", markersize=6, zorder=5)

    fig.text(
        0.5, 0.012,
        f"Intact thin section: C quantifies in-situ mineral association / perimeter locking (predicting liberation difficulty), not crushed-particle liberation. Scale: {px_scale_um * 1000:.3f} nm/px.\n"
        "Bright-phase verification: Bi-Te PGMs confirmed via SEM-EDS spectra (separate spectra file), ruling out galena, sperrylite, or Au-Ag alloys; grains < 0.25 um approach pixel stair-stepping limits.",
        color="#b8c2d1", fontsize=8.5, ha="center", va="bottom", linespacing=1.35,
    )

    plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)
    return grains_vis


# ---------------------------------------------------------------------------
# Step 5: Standalone Processing Verification CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Standalone SEM-BSE Preprocessing, Scale Calibration & Prior Builder")
    parser.add_argument("--image", required=True, help="Input SEM BSE micrograph (.png/.tif)")
    parser.add_argument("--annotations", default=None, help="Optional LabelMe JSON annotation file")
    parser.add_argument("--scale-ref-tif", default=None, help="Optional TESCAN parent TIFF for scale calibration")
    parser.add_argument("--scale-um-per-px", type=float, default=None, help="Explicit um/px scale override")
    parser.add_argument("--output-dir", default="outputs/processing", help="Output directory for feature/prior previews")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem

    bse = load_bse_image(args.image)
    px_scale_um = extract_tescan_scale_um_per_px(args.image, args.scale_ref_tif, args.scale_um_per_px)
    img_3ch, local_mean, local_std = build_feature_tensor(bse)
    H, W = bse.shape
    print(f"Processed {Path(args.image).name}: {W}x{H} px | Scale = {px_scale_um:.6f} um/px ({px_scale_um * 1000:.3f} nm/px)")
    print(f"Feature tensor shape: {img_3ch.shape}, FoV: {W * px_scale_um:.2f} x {H * px_scale_um:.2f} um")

    if args.annotations:
        plag_gt, alt_gt, hole_gt = parse_labelme_annotations(args.annotations, H, W)
        priors = build_priors(bse, plag_gt, alt_gt, hole_gt)
        st = priors["plag_stats"]
        print(f"95% Plagioclase profile: mean={st['mu_bse']:.2f} +/- {st['sd_bse']:.2f}, range={st['range_95'][0]:.1f}..{st['range_95'][1]:.1f}, tex_upper={st['tex_upper']:.2f}")

        fig, axes = plt.subplots(1, 3, figsize=(18, 7), dpi=140)
        axes[0].imshow(bse, cmap="gray"); axes[0].set_title("Normalized BSE")
        axes[1].imshow(np.clip(local_std, 0, 15), cmap="magma"); axes[1].set_title("Local Std (9x9 Texture)")
        axes[2].imshow(COLORS[priors["target_map"]]); axes[2].set_title("5-Class Prior Target Map")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(out_dir / f"{stem}_processing_preview.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved processing preview: {out_dir / f'{stem}_processing_preview.png'}")


if __name__ == "__main__":
    main()
