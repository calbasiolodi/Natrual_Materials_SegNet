"""
Core PyTorch Architecture, Configuration, and Checkpoint I/O (`src/model.py`).

Serves as the single source of truth for:
  - Mineral class palette & physical defaults
  - `PipelineConfig` dataclass
  - Device selection & deterministic seeding
  - Symmetric 4-stage `SegNet` architecture + PyTorch morphological perimeter-locking head
  - Portable checkpoint save/load helpers
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Step 1: Canonical 5-Class Mineral Schema & Visual Palette
# ---------------------------------------------------------------------------
CLASSES: list[str] = [
    "Plagioclase",
    "Alteration silicate",
    "Chalcopyrite (BMS)",
    "Bi-Te PGM",
    "Hole / Void",
]

COLORS: np.ndarray = np.array(
    [
        [46, 79, 120],    # 0: Plagioclase (Deep Blue)
        [61, 179, 112],   # 1: Alteration silicate (Emerald Green)
        [242, 166, 38],   # 2: Chalcopyrite / BMS (Gold / Amber)
        [230, 38, 51],    # 3: Bi-Te PGM (Crimson Red)
        [25, 25, 30],     # 4: Hole / Void (Dark Charcoal)
    ],
    dtype=np.uint8,
)

HEX_COLORS: list[str] = ["#2e4f78", "#3db370", "#f2a626", "#e62633", "#19191e"]

# Default calibrated TESCAN CLARA S8151 pixel spacing (15.674 nm/px -> 0.015674028 um/px)
DEFAULT_SCALE_UM_PER_PX: float = 0.015674028


@dataclass
class PipelineConfig:
    """Shared hyperparameters for preprocessing, training, tiled inference, and instance analysis."""

    patch_size: int = 256
    stride: int = 128
    tile_batch_size: int = 8
    base_channels: int = 32
    num_classes: int = 5
    in_channels: int = 3
    ring_px: int = 4          # 4-pixel exterior shell (~62.7 nm at 15.674 nm/px) for perimeter contacts
    pgm_min_px: int = 20      # Minimum connected component area (px) for Bi-Te PGM grains
    bms_min_px: int = 50      # Minimum connected component area (px) for Chalcopyrite (BMS) bodies
    seed: int = 42
    use_amp: bool = True
    device: str = "auto"


# ---------------------------------------------------------------------------
# Step 2: Portable Device & Reproducibility Helpers
# ---------------------------------------------------------------------------

def resolve_device(device_str: str = "auto") -> torch.device:
    """Select the fastest available compute backend (CUDA -> Apple MPS -> CPU)."""
    req = (device_str or "auto").lower().strip()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def seed_everything(seed: int = 42) -> None:
    """Fix NumPy and PyTorch PRNG seeds for reproducible patch sampling and training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Step 3: SegNet Encoder-Decoder with PyTorch Perimeter Adjacency Operator
# ---------------------------------------------------------------------------

class ConvBatchNormReLU(nn.Module):
    """Core convolutional unit: 3x3 Conv (no bias before BatchNorm) -> BatchNorm2d -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SegNetEncoderBlock(nn.Module):
    """Encoder stage that retains 2x2 MaxPool indices so the decoder can unpool exact boundary locations."""

    def __init__(self, in_channels: int, out_channels: int, num_convs: int = 2):
        super().__init__()
        layers = [ConvBatchNormReLU(in_channels, out_channels)]
        for _ in range(num_convs - 1):
            layers.append(ConvBatchNormReLU(out_channels, out_channels))
        self.convs = nn.Sequential(*layers)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)

    def forward(self, x: torch.Tensor):
        x = self.convs(x)
        size = x.size()
        pooled, indices = self.pool(x)
        return pooled, indices, size


class SegNetDecoderBlock(nn.Module):
    """Symmetric decoder stage applying MaxUnpool2d with encoder indices to preserve thin grain boundaries."""

    def __init__(self, in_channels: int, out_channels: int, num_convs: int = 2):
        super().__init__()
        self.unpool = nn.MaxUnpool2d(kernel_size=2, stride=2)
        layers = [ConvBatchNormReLU(in_channels, in_channels)]
        for _ in range(num_convs - 2):
            layers.append(ConvBatchNormReLU(in_channels, in_channels))
        layers.append(ConvBatchNormReLU(in_channels, out_channels))
        self.convs = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, indices: torch.Tensor, output_size: torch.Size) -> torch.Tensor:
        x = self.unpool(x, indices, output_size=output_size)
        return self.convs(x)


class SegNet(nn.Module):
    """
    4-stage symmetric SegNet for SEM-BSE mineral segmentation.

    Layer names (`enc1..enc4`, `dec4..dec1`, `classifier`) match existing trained checkpoints.
    Includes a native PyTorch morphological operator (`compute_perimeter_adjacency_torch`)
    that extracts exterior contact percentages for Bi-Te PGMs and Chalcopyrite (BMS).
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 5, base_channels: int = 32):
        super().__init__()
        c = base_channels
        # Encoder hierarchy: extracts multi-scale textural and intensity features
        self.enc1 = SegNetEncoderBlock(in_channels, c, num_convs=2)
        self.enc2 = SegNetEncoderBlock(c, c * 2, num_convs=2)
        self.enc3 = SegNetEncoderBlock(c * 2, c * 4, num_convs=3)
        self.enc4 = SegNetEncoderBlock(c * 4, c * 8, num_convs=3)

        # Decoder hierarchy: unpools features back to native pixel resolution
        self.dec4 = SegNetDecoderBlock(c * 8, c * 4, num_convs=3)
        self.dec3 = SegNetDecoderBlock(c * 4, c * 2, num_convs=3)
        self.dec2 = SegNetDecoderBlock(c * 2, c, num_convs=2)
        self.dec1 = SegNetDecoderBlock(c, c, num_convs=2)

        # Pixel-wise 1x1 classification head
        self.classifier = nn.Conv2d(c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p1, idx1, size1 = self.enc1(x)
        p2, idx2, size2 = self.enc2(p1)
        p3, idx3, size3 = self.enc3(p2)
        p4, idx4, size4 = self.enc4(p3)

        d4 = self.dec4(p4, idx4, output_size=size4)
        d3 = self.dec3(d4, idx3, output_size=size3)
        d2 = self.dec2(d3, idx2, output_size=size2)
        d1 = self.dec1(d2, idx1, output_size=size1)
        return self.classifier(d1)

    @staticmethod
    def compute_perimeter_adjacency_torch(
        pred_map: torch.Tensor,
        class_names: list[str] | None = None,
        pgm_class_idx: int = 3,
        bms_class_idx: int = 2,
        ring_px: int = 4,
    ) -> dict[str, Any]:
        """
        Compute exterior boundary shell contacts for Bi-Te PGMs and Chalcopyrite (BMS) using
        iterative 3x3 max-pooling dilation in PyTorch (avoiding CPU round-trips during inference).
        """
        pred_b = pred_map.unsqueeze(0) if pred_map.dim() == 2 else pred_map
        num_classes = int(max(int(pred_b.max().item()) + 1, 5))
        names = (class_names or CLASSES)[:num_classes]

        results: dict[str, Any] = {}
        for phase_key, target_idx in [("Bi-Te PGM", pgm_class_idx), ("Chalcopyrite (BMS)", bms_class_idx)]:
            # Step A: Dilate binary target mask by `ring_px` steps via 3x3 max_pool2d
            mask_f = (pred_b == target_idx).float().unsqueeze(1)
            dil_f = mask_f
            for _ in range(ring_px):
                dil_f = F.max_pool2d(dil_f, kernel_size=3, stride=1, padding=1)

            # Step B: Isolate exterior boundary pixels (excluding interior target pixels)
            shell = (dil_f.squeeze(1) > 0.5) & (pred_b != target_idx)
            total_shell_px = int(shell.sum().item())

            # Step C: Tally pixel counts and % of perimeter shared with each neighboring phase
            adj_pct: dict[str, float] = {}
            adj_px: dict[str, int] = {}
            for ci, cname in enumerate(names):
                if ci == target_idx:
                    continue
                cnt = int((shell & (pred_b == ci)).sum().item())
                adj_px[cname] = cnt
                adj_pct[cname] = round(100.0 * cnt / max(total_shell_px, 1), 2)

            results[phase_key] = {
                "target_class_idx": target_idx,
                "total_perimeter_shell_pixels": total_shell_px,
                "adjacent_perimeter_pct": adj_pct,
                "adjacent_perimeter_pixels": adj_px,
            }
        return results

    @torch.no_grad()
    def forward_with_perimeter_contacts(
        self,
        x: torch.Tensor,
        class_names: list[str] | None = None,
        pgm_class_idx: int = 3,
        bms_class_idx: int = 2,
        ring_px: int = 4,
    ):
        """Run forward pass and return `(logits, argmax_pred, perimeter_contacts_dict)`."""
        logits = self.forward(x)
        pred_map = torch.argmax(logits, dim=1)
        perim = self.compute_perimeter_adjacency_torch(
            pred_map,
            class_names=class_names,
            pgm_class_idx=pgm_class_idx,
            bms_class_idx=bms_class_idx,
            ring_px=ring_px,
        )
        return logits, pred_map, perim


# ---------------------------------------------------------------------------
# Step 4: Checkpoint Serialization & Loading
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str | Path,
    model: SegNet,
    config: PipelineConfig,
    scale_um_per_px: float,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist model weights, architecture hyperparameters, and SEM scale metadata."""
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "arch": {
            "in_channels": config.in_channels,
            "num_classes": config.num_classes,
            "base_channels": config.base_channels,
        },
        "class_names": CLASSES,
        "scale_nm_per_px": scale_um_per_px * 1000.0,
        "scale_um_per_px": scale_um_per_px,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(ckpt_path: str | Path, device: torch.device) -> tuple[SegNet, dict[str, Any]]:
    """Reconstruct `SegNet` from checkpoint architecture metadata and load weights in eval mode."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", {})
    model = SegNet(
        in_channels=int(arch.get("in_channels", 3)),
        num_classes=int(arch.get("num_classes", 5)),
        base_channels=int(arch.get("base_channels", 32)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt
