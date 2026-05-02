from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .config import PrototypeConfig
from .models import BoundingBox, DetectedFace, FrameSample, FrameStamp, Track, TrackObservation
from .visual import compute_face_similarity, compute_mouth_motion


@dataclass
class _TrackState:
    track: Track
    last_bbox: BoundingBox
    previous_bbox: Optional[BoundingBox] = None
    last_face_crop: object = None
    missed_frames: int = 0
    creation_index: int = 0


@dataclass
class TrackBuildResult:
    timeline: List[FrameStamp] = field(default_factory=list)
    tracks: List[Track] = field(default_factory=list)


class GreedyIoUTracker:
    def __init__(self, config: PrototypeConfig):
        self.config = config
        self._active_tracks: Dict[str, _TrackState] = {}
        self._completed_tracks: List[Track] = []
        self._next_track_number = 1
        self._creation_index = 0

    def process_frames(self, frames: Iterable[FrameSample]) -> TrackBuildResult:
        timeline: List[FrameStamp] = []
        for frame in frames:
            timeline.append(FrameStamp(frame_index=frame.frame_index, timestamp_s=frame.timestamp_s))
            self._step(frame)

        self._completed_tracks.extend(state.track for state in self._active_tracks.values())
        self._active_tracks.clear()

        filtered_tracks = [
            track
            for track in sorted(self._completed_tracks, key=lambda item: item.track_id)
            if track.length >= self.config.tracker_min_track_length
        ]
        return TrackBuildResult(timeline=timeline, tracks=filtered_tracks)

    def _step(self, frame: FrameSample) -> None:
        matches, unmatched_tracks, unmatched_detections = self._match(frame)

        for track_id, detection_index in matches:
            track_state = self._active_tracks[track_id]
            detection = frame.detections[detection_index]
            visual_score = 0.0
            if track_state.last_face_crop is not None and detection.face_crop is not None:
                visual_score = compute_mouth_motion(
                    track_state.last_face_crop,
                    detection.face_crop,
                    resize_width=self.config.visual_resize_width,
                    resize_height=self.config.visual_resize_height,
                )
            observation = TrackObservation(
                frame_index=frame.frame_index,
                timestamp_s=frame.timestamp_s,
                bbox=detection.bbox,
                visual_score=visual_score,
            )
            track_state.track.observations.append(observation)
            track_state.previous_bbox = track_state.last_bbox
            track_state.last_bbox = detection.bbox
            track_state.last_face_crop = detection.face_crop
            track_state.missed_frames = 0

        for track_id in unmatched_tracks:
            track_state = self._active_tracks[track_id]
            track_state.missed_frames += 1

        expired_track_ids = [
            track_id
            for track_id, track_state in self._active_tracks.items()
            if track_state.missed_frames > self.config.tracker_max_missed_frames
        ]
        for track_id in expired_track_ids:
            self._completed_tracks.append(self._active_tracks.pop(track_id).track)

        for detection_index in unmatched_detections:
            detection = frame.detections[detection_index]
            track_id = f"track_{self._next_track_number:04d}"
            self._next_track_number += 1
            self._creation_index += 1
            observation = TrackObservation(
                frame_index=frame.frame_index,
                timestamp_s=frame.timestamp_s,
                bbox=detection.bbox,
                visual_score=0.0,
            )
            track = Track(track_id=track_id, observations=[observation])
            self._active_tracks[track_id] = _TrackState(
                track=track,
                last_bbox=detection.bbox,
                previous_bbox=None,
                last_face_crop=detection.face_crop,
                missed_frames=0,
                creation_index=self._creation_index,
            )

    def _match(self, frame: FrameSample) -> Tuple[List[Tuple[str, int]], List[str], List[int]]:
        if not self._active_tracks:
            return [], [], list(range(len(frame.detections)))

        candidate_pairs: List[Tuple[float, float, int, str, int]] = []
        active_track_ids = sorted(self._active_tracks.keys())
        for track_id in active_track_ids:
            track_state = self._active_tracks[track_id]
            for detection_index, detection in enumerate(frame.detections):
                match_score, center_distance = self._score_detection_match(track_state, detection)
                if match_score < self.config.tracker_match_score_threshold:
                    continue
                candidate_pairs.append(
                    (
                        match_score,
                        center_distance,
                        track_state.creation_index,
                        track_id,
                        detection_index,
                    )
                )

        candidate_pairs.sort(key=lambda item: (-item[0], item[1], item[2], item[4]))
        unmatched_tracks = set(active_track_ids)
        unmatched_detections = set(range(len(frame.detections)))
        matches: List[Tuple[str, int]] = []
        for _, _, _, track_id, detection_index in candidate_pairs:
            if track_id not in unmatched_tracks or detection_index not in unmatched_detections:
                continue
            matches.append((track_id, detection_index))
            unmatched_tracks.remove(track_id)
            unmatched_detections.remove(detection_index)

        return (
            matches,
            sorted(unmatched_tracks),
            sorted(unmatched_detections),
        )

    def _score_detection_match(
        self,
        track_state: _TrackState,
        detection: DetectedFace,
    ) -> Tuple[float, float]:
        predicted_bbox = self._predict_bbox(track_state)
        overlap_score = max(
            track_state.last_bbox.iou(detection.bbox),
            predicted_bbox.iou(detection.bbox),
        )
        center_distance = self._normalized_center_distance(predicted_bbox, detection.bbox)
        if (
            overlap_score < self.config.tracker_iou_threshold
            and center_distance > self.config.tracker_center_distance_threshold
        ):
            return 0.0, center_distance

        area_ratio = self._area_ratio(predicted_bbox, detection.bbox)
        if area_ratio < self.config.tracker_min_area_ratio:
            return 0.0, center_distance

        center_score = self._center_score(center_distance)
        appearance_score = 0.5
        if track_state.last_face_crop is not None and detection.face_crop is not None:
            appearance_score = compute_face_similarity(
                track_state.last_face_crop,
                detection.face_crop,
                resize_width=self.config.visual_resize_width,
                resize_height=self.config.visual_resize_height,
            )

        match_score = (
            0.5 * overlap_score
            + 0.2 * center_score
            + 0.15 * area_ratio
            + 0.15 * appearance_score
        )
        return match_score, center_distance

    def _predict_bbox(self, track_state: _TrackState) -> BoundingBox:
        if track_state.previous_bbox is None:
            return track_state.last_bbox

        delta_x = track_state.last_bbox.x - track_state.previous_bbox.x
        delta_y = track_state.last_bbox.y - track_state.previous_bbox.y
        delta_width = track_state.last_bbox.width - track_state.previous_bbox.width
        delta_height = track_state.last_bbox.height - track_state.previous_bbox.height
        return BoundingBox(
            x=int(round(track_state.last_bbox.x + delta_x)),
            y=int(round(track_state.last_bbox.y + delta_y)),
            width=max(1, int(round(track_state.last_bbox.width + delta_width))),
            height=max(1, int(round(track_state.last_bbox.height + delta_height))),
        )

    def _normalized_center_distance(self, left: BoundingBox, right: BoundingBox) -> float:
        left_center_x, left_center_y = left.center()
        right_center_x, right_center_y = right.center()
        distance = (
            (left_center_x - right_center_x) ** 2 + (left_center_y - right_center_y) ** 2
        ) ** 0.5
        normalization = max(left.diagonal(), right.diagonal(), 1.0)
        return distance / normalization

    def _area_ratio(self, left: BoundingBox, right: BoundingBox) -> float:
        left_area = left.area()
        right_area = right.area()
        if left_area <= 0 or right_area <= 0:
            return 0.0
        return min(left_area, right_area) / max(left_area, right_area)

    def _center_score(self, center_distance: float) -> float:
        threshold = self.config.tracker_center_distance_threshold
        if threshold <= 0:
            return 1.0 if center_distance <= 0 else 0.0
        normalized_distance = min(1.0, center_distance / threshold)
        return 1.0 - normalized_distance


def build_tracks(frames: Iterable[FrameSample], config: PrototypeConfig) -> TrackBuildResult:
    return GreedyIoUTracker(config).process_frames(frames)
