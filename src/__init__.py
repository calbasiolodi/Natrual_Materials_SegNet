"""Modular PyTorch pipeline for SEM-BSE mineral segmentation & in-situ PGM perimeter locking."""

from src.model import (
    CLASSES,
    COLORS,
    DEFAULT_SCALE_UM_PER_PX,
    HEX_COLORS,
    PipelineConfig,
    SegNet,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    seed_everything,
)

__version__ = "1.0.0"

__all__ = [
    "CLASSES",
    "COLORS",
    "DEFAULT_SCALE_UM_PER_PX",
    "HEX_COLORS",
    "PipelineConfig",
    "SegNet",
    "load_checkpoint",
    "resolve_device",
    "save_checkpoint",
    "seed_everything",
]
