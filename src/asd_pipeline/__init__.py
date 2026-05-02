"""Lightweight active speaker detection validation prototype."""

from .config import PrototypeConfig
from .pipeline import run_samples_prototype, run_video_prototype

__all__ = ["PrototypeConfig", "run_samples_prototype", "run_video_prototype"]
