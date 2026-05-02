from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

GrayImage = Sequence[Sequence[int]]


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int

    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def iou(self, other: "BoundingBox") -> float:
        left = max(self.x, other.x)
        top = max(self.y, other.y)
        right = min(self.x + self.width, other.x + other.width)
        bottom = min(self.y + self.height, other.y + other.height)
        intersection_width = max(0, right - left)
        intersection_height = max(0, bottom - top)
        intersection_area = intersection_width * intersection_height
        union_area = self.area() + other.area() - intersection_area
        if union_area <= 0:
            return 0.0
        return intersection_area / union_area

    def clip(self, frame_width: int, frame_height: int) -> "BoundingBox":
        x = min(max(0, self.x), max(0, frame_width))
        y = min(max(0, self.y), max(0, frame_height))
        right = min(frame_width, max(x, self.x + self.width))
        bottom = min(frame_height, max(y, self.y + self.height))
        return BoundingBox(x=x, y=y, width=max(0, right - x), height=max(0, bottom - y))

    def center(self) -> Tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def diagonal(self) -> float:
        return (self.width * self.width + self.height * self.height) ** 0.5

    def to_dict(self) -> Dict[str, int]:
        return {
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class DetectedFace:
    bbox: BoundingBox
    face_crop: Optional[GrayImage] = None
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": self.bbox.to_dict(),
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class FrameStamp:
    frame_index: int
    timestamp_s: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
        }


@dataclass
class FrameSample:
    frame_index: int
    timestamp_s: float
    detections: List[DetectedFace]


@dataclass
class TrackObservation:
    frame_index: int
    timestamp_s: float
    bbox: BoundingBox
    visual_score: float
    visual_score_normalized: float = 0.0
    audio_score: float = 0.0
    audio_score_normalized: float = 0.0
    fused_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "bbox": self.bbox.to_dict(),
            "visual_score": self.visual_score,
            "visual_score_normalized": self.visual_score_normalized,
            "audio_score": self.audio_score,
            "audio_score_normalized": self.audio_score_normalized,
            "fused_score": self.fused_score,
        }


@dataclass
class Track:
    track_id: str
    observations: List[TrackObservation] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.observations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "length": self.length,
            "start_s": self.observations[0].timestamp_s if self.observations else 0.0,
            "end_s": self.observations[-1].timestamp_s if self.observations else 0.0,
            "observations": [observation.to_dict() for observation in self.observations],
        }


@dataclass
class CandidateScore:
    track_id: str
    bbox: BoundingBox
    visual_score: float
    visual_score_normalized: float
    audio_score: float
    audio_score_normalized: float
    fused_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "bbox": self.bbox.to_dict(),
            "visual_score": self.visual_score,
            "visual_score_normalized": self.visual_score_normalized,
            "audio_score": self.audio_score,
            "audio_score_normalized": self.audio_score_normalized,
            "fused_score": self.fused_score,
        }


@dataclass
class FrameScore:
    frame_index: int
    timestamp_s: float
    candidates: List[CandidateScore]
    winning_track_id: Optional[str]
    winning_score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "winning_track_id": self.winning_track_id,
            "winning_score": self.winning_score,
        }


@dataclass
class Prediction:
    frame_index: int
    timestamp_s: float
    active_track_id: Optional[str]
    score: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "active_track_id": self.active_track_id,
            "score": self.score,
        }


@dataclass
class RunArtifacts:
    config: Dict[str, Any]
    timeline: List[FrameStamp]
    tracks: List[Track]
    frame_scores: List[FrameScore]
    predictions: List[Prediction]
    metrics: Optional[Dict[str, Any]] = None
