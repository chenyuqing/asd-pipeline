"""Active speaker detection package with LR-ASD as the public mainline."""

from .api import run_active_speaker_detection
from .config import PrototypeConfig
from .exceptions import (
    ASDError,
    ASDArtifactParseError,
    ASDBackendExecutionError,
    ASDDependencyError,
    ASDInputError,
)
from .models import ActiveSpeakerResult, ArtifactPaths
from .pipeline import run_samples_prototype, run_video_prototype

__all__ = [
    "ASDError",
    "ASDArtifactParseError",
    "ASDBackendExecutionError",
    "ASDDependencyError",
    "ASDInputError",
    "ActiveSpeakerResult",
    "ArtifactPaths",
    "PrototypeConfig",
    "run_active_speaker_detection",
    "run_samples_prototype",
    "run_video_prototype",
]
