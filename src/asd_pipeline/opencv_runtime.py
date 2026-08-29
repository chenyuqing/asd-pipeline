from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .config import PrototypeConfig
from .models import BoundingBox, DetectedFace, FrameSample


def _require_cv2():
    try:
        import cv2  # type: ignore
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "OpenCV is only required for video runtime. Install the optional dependency with "
            "`uv sync --extra video` (or `uv sync --extra api --extra video`) before running the pipeline."
        ) from error
    return cv2


@dataclass(frozen=True)
class SampledVideoFrame:
    frame_index: int
    timestamp_s: float
    frame: object


class _BaseFaceDetector:
    backend_name = "unknown"
    runtime_metadata: Dict[str, object] = {}

    def detect(self, bgr_frame, gray_frame) -> List[DetectedFace]:
        raise NotImplementedError

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class _CascadeSpec:
    classifier: object
    mirror: bool = False
    confidence_bias: float = 0.0


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ensure_mplconfigdir() -> Path:
    mpl_config_dir = Path(os.environ.get("MPLCONFIGDIR", _repo_root() / ".tmp_mpl"))
    mpl_config_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_config_dir)
    return mpl_config_dir


def _resolve_mediapipe_task_model_path() -> Path:
    configured_path = os.environ.get("ASD_MEDIAPIPE_FACE_MODEL")
    candidate_paths = []
    if configured_path:
        candidate_paths.append(Path(configured_path))
    candidate_paths.extend(
        [
            _repo_root() / "models" / "face_detection_short_range.tflite",
            Path.cwd() / "models" / "face_detection_short_range.tflite",
        ]
    )
    for candidate_path in candidate_paths:
        if candidate_path.is_file():
            return candidate_path
    searched_paths = ", ".join(str(path) for path in candidate_paths)
    raise RuntimeError(
        "MediaPipe tasks face detection requires a local model file. "
        "Set `ASD_MEDIAPIPE_FACE_MODEL` or place `face_detection_short_range.tflite` under "
        f"`models/`. Checked: {searched_paths}"
    )


class MediaPipeFaceDetector(_BaseFaceDetector):
    backend_name = "mediapipe"

    def __init__(self, config: PrototypeConfig) -> None:
        self._config = config
        self._cv2 = _require_cv2()
        self.runtime_metadata = {}
        _ensure_mplconfigdir()
        try:
            import mediapipe as mp  # type: ignore
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "MediaPipe face detection is unavailable because the `mediapipe` package is not installed."
            ) from error

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
            self._api_variant = "solutions"
            self.runtime_metadata["mediapipe_api_variant"] = self._api_variant
            self._detector = mp.solutions.face_detection.FaceDetection(
                model_selection=0,
                min_detection_confidence=config.detector_min_confidence,
            )
            return

        try:
            from mediapipe.tasks.python.core.base_options import BaseOptions  # type: ignore
            from mediapipe.tasks.python.vision import (  # type: ignore
                FaceDetector,
                FaceDetectorOptions,
                RunningMode,
            )
            from mediapipe.tasks.python.vision.core.image import (  # type: ignore
                Image,
                ImageFormat,
            )
        except Exception as error:
            raise RuntimeError(
                "The installed `mediapipe` package does not expose a supported face detection API."
            ) from error

        class _PatchedBaseOptions(BaseOptions):
            def to_ctypes(self):
                options = super().to_ctypes()
                if self.delegate is not None:
                    options.delegate = int(self.delegate)
                return options

        model_path = _resolve_mediapipe_task_model_path()
        self._api_variant = "tasks"
        self.runtime_metadata["mediapipe_api_variant"] = self._api_variant
        self.runtime_metadata["mediapipe_model_path"] = str(model_path)
        self._task_image_cls = Image
        self._task_image_format = ImageFormat
        options = FaceDetectorOptions(
            base_options=_PatchedBaseOptions(
                model_asset_path=str(model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=RunningMode.IMAGE,
            min_detection_confidence=config.detector_min_confidence,
            min_suppression_threshold=config.detector_merge_iou_threshold,
        )
        self._detector = FaceDetector.create_from_options(options)

    def detect(self, bgr_frame, gray_frame) -> List[DetectedFace]:
        if self._api_variant == "tasks":
            return self._detect_with_tasks(bgr_frame, gray_frame)
        return self._detect_with_solutions(bgr_frame, gray_frame)

    def _detect_with_solutions(self, bgr_frame, gray_frame) -> List[DetectedFace]:
        frame_height, frame_width = gray_frame.shape[:2]
        rgb_frame = self._cv2.cvtColor(bgr_frame, self._cv2.COLOR_BGR2RGB)
        result = self._detector.process(rgb_frame)
        detections: List[DetectedFace] = []
        for detection in result.detections or []:
            score = float(detection.score[0]) if detection.score else 1.0
            if score < self._config.detector_min_confidence:
                continue
            relative_bbox = detection.location_data.relative_bounding_box
            bbox = BoundingBox(
                x=int(round(relative_bbox.xmin * frame_width)),
                y=int(round(relative_bbox.ymin * frame_height)),
                width=int(round(relative_bbox.width * frame_width)),
                height=int(round(relative_bbox.height * frame_height)),
            ).clip(frame_width=frame_width, frame_height=frame_height)
            if (
                bbox.area() == 0
                or bbox.width < self._config.detector_min_face_size
                or bbox.height < self._config.detector_min_face_size
            ):
                continue
            detections.append(DetectedFace(bbox=bbox, confidence=score))
        return _merge_detections(detections, self._config.detector_merge_iou_threshold)

    def _detect_with_tasks(self, bgr_frame, gray_frame) -> List[DetectedFace]:
        del gray_frame
        frame_height, frame_width = bgr_frame.shape[:2]
        rgb_frame = self._cv2.cvtColor(bgr_frame, self._cv2.COLOR_BGR2RGB)
        mp_image = self._task_image_cls(self._task_image_format.SRGB, rgb_frame)
        result = self._detector.detect(mp_image)
        detections: List[DetectedFace] = []
        for detection in result.detections or []:
            score = 1.0
            if detection.categories:
                first_category = detection.categories[0]
                score = float(first_category.score) if first_category.score is not None else 1.0
            if score < self._config.detector_min_confidence:
                continue
            task_bbox = detection.bounding_box
            bbox = BoundingBox(
                x=int(task_bbox.origin_x),
                y=int(task_bbox.origin_y),
                width=int(task_bbox.width),
                height=int(task_bbox.height),
            ).clip(frame_width=frame_width, frame_height=frame_height)
            if (
                bbox.area() == 0
                or bbox.width < self._config.detector_min_face_size
                or bbox.height < self._config.detector_min_face_size
            ):
                continue
            detections.append(DetectedFace(bbox=bbox, confidence=score))
        return _merge_detections(detections, self._config.detector_merge_iou_threshold)

    def close(self) -> None:
        if hasattr(self._detector, "close"):
            self._detector.close()


class HybridFaceDetector(_BaseFaceDetector):
    backend_name = "hybrid"

    def __init__(
        self,
        config: PrototypeConfig,
        primary_detector: Optional[_BaseFaceDetector] = None,
        fallback_detector: Optional[_BaseFaceDetector] = None,
    ) -> None:
        self._primary_detector = primary_detector or MediaPipeFaceDetector(config)
        self._fallback_detector = fallback_detector or OpenCVEnsembleFaceDetector(config)
        self.runtime_metadata = {
            "hybrid_primary_backend": self._primary_detector.backend_name,
            "hybrid_fallback_backend": self._fallback_detector.backend_name,
            "hybrid_primary_frames": 0,
            "hybrid_primary_nonempty_frames": 0,
            "hybrid_fallback_frames": 0,
            "hybrid_fallback_due_to_error_frames": 0,
        }
        primary_metadata = getattr(self._primary_detector, "runtime_metadata", None)
        if primary_metadata:
            self.runtime_metadata.update(primary_metadata)

    def detect(self, bgr_frame, gray_frame) -> List[DetectedFace]:
        self.runtime_metadata["hybrid_primary_frames"] = (
            int(self.runtime_metadata["hybrid_primary_frames"]) + 1
        )
        try:
            detections = self._primary_detector.detect(bgr_frame, gray_frame)
        except RuntimeError as error:
            self.runtime_metadata["hybrid_last_fallback_error"] = str(error)
            self.runtime_metadata["hybrid_fallback_due_to_error_frames"] = (
                int(self.runtime_metadata["hybrid_fallback_due_to_error_frames"]) + 1
            )
            detections = []
        if detections:
            self.runtime_metadata["hybrid_primary_nonempty_frames"] = (
                int(self.runtime_metadata["hybrid_primary_nonempty_frames"]) + 1
            )
            return detections
        self.runtime_metadata["hybrid_fallback_frames"] = (
            int(self.runtime_metadata["hybrid_fallback_frames"]) + 1
        )
        return self._fallback_detector.detect(bgr_frame, gray_frame)

    def close(self) -> None:
        self._primary_detector.close()
        self._fallback_detector.close()


class OpenCVEnsembleFaceDetector(_BaseFaceDetector):
    backend_name = "opencv-cascade"

    def __init__(self, config: PrototypeConfig) -> None:
        self._config = config
        cv2 = _require_cv2()
        self._cv2 = cv2
        cascade_dir = Path(cv2.data.haarcascades)
        frontal_default = _load_cascade(cv2, cascade_dir / "haarcascade_frontalface_default.xml")
        frontal_alt2 = _load_cascade(cv2, cascade_dir / "haarcascade_frontalface_alt2.xml")
        self._cascade_specs = [
            _CascadeSpec(classifier=frontal_default, confidence_bias=0.08),
            _CascadeSpec(classifier=frontal_alt2, confidence_bias=0.04),
        ]
        if config.detector_use_profile_faces:
            profile = _load_cascade(cv2, cascade_dir / "haarcascade_profileface.xml")
            self._cascade_specs.extend(
                [
                    _CascadeSpec(classifier=profile, mirror=False, confidence_bias=0.02),
                    _CascadeSpec(classifier=profile, mirror=True, confidence_bias=0.02),
                ]
            )

    def detect(self, bgr_frame, gray_frame) -> List[DetectedFace]:
        frame_height, frame_width = gray_frame.shape[:2]
        detections: List[DetectedFace] = []
        for cascade_spec in self._cascade_specs:
            scan_frame = gray_frame if not cascade_spec.mirror else self._cv2.flip(gray_frame, 1)
            boxes, _, weights = cascade_spec.classifier.detectMultiScale3(
                scan_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(
                    self._config.detector_min_face_size,
                    self._config.detector_min_face_size,
                ),
                outputRejectLevels=True,
            )
            for (x, y, width, height), weight in zip(boxes, weights):
                raw_x = int(x)
                raw_y = int(y)
                raw_width = int(width)
                raw_height = int(height)
                if cascade_spec.mirror:
                    raw_x = frame_width - raw_x - raw_width
                bbox = BoundingBox(
                    x=raw_x,
                    y=raw_y,
                    width=raw_width,
                    height=raw_height,
                ).clip(frame_width=frame_width, frame_height=frame_height)
                if bbox.area() == 0:
                    continue
                detections.append(
                    DetectedFace(
                        bbox=bbox,
                        confidence=min(
                            1.0,
                            _normalize_cascade_weight(weight) + cascade_spec.confidence_bias,
                        ),
                    )
                )
        return _merge_detections(detections, self._config.detector_merge_iou_threshold)


def _load_cascade(cv2, cascade_path: Path):
    classifier = cv2.CascadeClassifier(str(cascade_path))
    if classifier.empty():
        raise RuntimeError(f"failed to load Haar cascade from {cascade_path}")
    return classifier


def _normalize_cascade_weight(weight: float) -> float:
    return max(0.05, min(0.99, 1.0 / (1.0 + math.exp(-(float(weight) - 2.0)))))


def _merge_detections(
    detections: List[DetectedFace],
    merge_iou_threshold: float,
) -> List[DetectedFace]:
    if len(detections) < 2:
        return sorted(detections, key=lambda item: (item.bbox.x, item.bbox.y))

    pending = sorted(
        detections,
        key=lambda item: (item.confidence, item.bbox.area()),
        reverse=True,
    )
    consumed = [False] * len(pending)
    merged: List[DetectedFace] = []

    for index, detection in enumerate(pending):
        if consumed[index]:
            continue
        consumed[index] = True
        cluster = [detection]
        for other_index in range(index + 1, len(pending)):
            other_detection = pending[other_index]
            if consumed[other_index]:
                continue
            if detection.bbox.iou(other_detection.bbox) < merge_iou_threshold:
                continue
            consumed[other_index] = True
            cluster.append(other_detection)
        merged.append(_merge_cluster(cluster))

    return sorted(merged, key=lambda item: (item.bbox.x, item.bbox.y))


def _merge_cluster(cluster: List[DetectedFace]) -> DetectedFace:
    total_weight = sum(max(face.confidence, 0.01) for face in cluster)
    left = int(round(sum(face.bbox.x * max(face.confidence, 0.01) for face in cluster) / total_weight))
    top = int(round(sum(face.bbox.y * max(face.confidence, 0.01) for face in cluster) / total_weight))
    right = int(
        round(
            sum(
                (face.bbox.x + face.bbox.width) * max(face.confidence, 0.01)
                for face in cluster
            )
            / total_weight
        )
    )
    bottom = int(
        round(
            sum(
                (face.bbox.y + face.bbox.height) * max(face.confidence, 0.01)
                for face in cluster
            )
            / total_weight
        )
    )
    return DetectedFace(
        bbox=BoundingBox(
            x=left,
            y=top,
            width=max(0, right - left),
            height=max(0, bottom - top),
        ),
        confidence=max(face.confidence for face in cluster),
    )


def _create_face_detector(
    config: PrototypeConfig,
    runtime_metadata: Optional[Dict[str, object]] = None,
) -> _BaseFaceDetector:
    requested_backend = config.detector_backend.strip().lower()
    if requested_backend not in {"auto", "hybrid", "mediapipe", "opencv-cascade"}:
        raise ValueError(
            "detector_backend must be one of 'auto', 'hybrid', 'mediapipe', or 'opencv-cascade'"
        )

    if requested_backend == "hybrid":
        try:
            detector = HybridFaceDetector(config)
        except RuntimeError as error:
            if runtime_metadata is not None:
                runtime_metadata["detector_fallback_reason"] = str(error)
            return OpenCVEnsembleFaceDetector(config)
        if runtime_metadata is not None and getattr(detector, "runtime_metadata", None):
            runtime_metadata.update(detector.runtime_metadata)
        return detector

    if requested_backend in {"auto", "mediapipe"}:
        try:
            detector = MediaPipeFaceDetector(config)
        except RuntimeError as error:
            if requested_backend == "mediapipe":
                raise
            if runtime_metadata is not None:
                runtime_metadata["detector_fallback_reason"] = str(error)
        else:
            if runtime_metadata is not None and getattr(detector, "runtime_metadata", None):
                runtime_metadata.update(detector.runtime_metadata)
            return detector
    return OpenCVEnsembleFaceDetector(config)


def iter_sampled_video_frames(video_path: Path, sample_fps: float) -> Iterable[SampledVideoFrame]:
    cv2 = _require_cv2()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")

    native_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if native_fps <= 0:
        native_fps = sample_fps
    raw_frame_step = max(1.0, native_fps / sample_fps)
    next_sample_frame = 0.0
    raw_frame_index = 0
    sampled_frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if raw_frame_index + 1e-9 < next_sample_frame:
                raw_frame_index += 1
                continue

            yield SampledVideoFrame(
                frame_index=sampled_frame_index,
                timestamp_s=raw_frame_index / native_fps,
                frame=frame,
            )
            sampled_frame_index += 1
            raw_frame_index += 1
            next_sample_frame += raw_frame_step
    finally:
        capture.release()


def build_frame_samples(
    video_path: Path,
    config: PrototypeConfig,
    runtime_metadata: Optional[Dict[str, object]] = None,
) -> Iterable[FrameSample]:
    cv2 = _require_cv2()
    detector = _create_face_detector(config, runtime_metadata=runtime_metadata)
    if runtime_metadata is not None:
        runtime_metadata["detector_backend_requested"] = config.detector_backend
        runtime_metadata["detector_backend_resolved"] = detector.backend_name

    try:
        for sampled_frame in iter_sampled_video_frames(video_path, config.sample_fps):
            gray_frame = cv2.cvtColor(sampled_frame.frame, cv2.COLOR_BGR2GRAY)
            detections = []
            frame_height, frame_width = gray_frame.shape[:2]
            for detection in detector.detect(sampled_frame.frame, gray_frame):
                clipped_bbox = detection.bbox.clip(frame_width=frame_width, frame_height=frame_height)
                if clipped_bbox.area() == 0:
                    continue
                face_crop = gray_frame[
                    clipped_bbox.y : clipped_bbox.y + clipped_bbox.height,
                    clipped_bbox.x : clipped_bbox.x + clipped_bbox.width,
                ]
                detections.append(
                    DetectedFace(
                        bbox=clipped_bbox,
                        face_crop=face_crop,
                        confidence=detection.confidence,
                    )
                )

            yield FrameSample(
                frame_index=sampled_frame.frame_index,
                timestamp_s=sampled_frame.timestamp_s,
                detections=detections,
            )
    finally:
        if runtime_metadata is not None and getattr(detector, "runtime_metadata", None):
            runtime_metadata.update(detector.runtime_metadata)
        detector.close()
