from dataclasses import asdict, dataclass
from typing import Dict


@dataclass(frozen=True)
class PrototypeConfig:
    sample_fps: float = 8.0
    detector_backend: str = "auto"
    detector_min_face_size: int = 36
    detector_min_confidence: float = 0.5
    detector_merge_iou_threshold: float = 0.35
    detector_use_profile_faces: bool = True
    tracker_iou_threshold: float = 0.3
    tracker_center_distance_threshold: float = 1.25
    tracker_min_area_ratio: float = 0.45
    tracker_match_score_threshold: float = 0.18
    tracker_max_missed_frames: int = 2
    tracker_min_track_length: int = 2
    audio_sample_rate: int = 16000
    audio_window_ms: int = 200
    audio_smoothing_radius: int = 1
    visual_resize_width: int = 48
    visual_resize_height: int = 48
    visual_weight: float = 0.7
    audio_weight: float = 0.3
    active_threshold: float = 0.45
    min_audio_gate: float = 0.2

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
