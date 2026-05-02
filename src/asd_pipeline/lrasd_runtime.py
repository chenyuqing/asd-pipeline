from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import pickle
import shutil
import subprocess
import sys

from .config import PrototypeConfig
from .metrics import evaluate_predictions, load_annotations
from .models import BoundingBox, CandidateScore, FrameScore, FrameStamp, Prediction, RunArtifacts, Track, TrackObservation
from .pipeline import write_artifacts


def run_lrasd_video(
    video_path: Path,
    output_dir: Path,
    annotations_path: Optional[Path] = None,
    config: Optional[PrototypeConfig] = None,
    start_s: float = 0.0,
    duration_s: float = 0.0,
    face_det_scale: Optional[float] = None,
    face_det_stride: Optional[int] = None,
    detector_backend: Optional[str] = None,
) -> RunArtifacts:
    del config
    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staged_input_path = output_dir.with_suffix(video_path.suffix or ".mp4")
    if staged_input_path.exists() or staged_input_path.is_symlink():
        staged_input_path.unlink()
    staged_input_path.symlink_to(video_path.resolve())

    try:
        _run_lrasd_demo(
            video_name=output_dir.name,
            video_folder=output_dir.parent,
            start_s=start_s,
            duration_s=duration_s,
            face_det_scale=face_det_scale,
            face_det_stride=face_det_stride,
            detector_backend=detector_backend,
        )
        _ensure_playable_mp4(output_dir)
        artifacts = _convert_lrasd_outputs(
            output_dir,
            start_s=start_s,
            duration_s=duration_s,
            face_det_scale=face_det_scale,
            face_det_stride=face_det_stride,
            detector_backend=detector_backend,
        )
        if annotations_path is not None:
            annotations = load_annotations(annotations_path)
            artifacts.metrics = evaluate_predictions(artifacts.predictions, annotations)
        write_artifacts(output_dir, artifacts)
        return artifacts
    finally:
        staged_input_path.unlink(missing_ok=True)


def _run_lrasd_demo(
    video_name: str,
    video_folder: Path,
    start_s: float = 0.0,
    duration_s: float = 0.0,
    face_det_scale: Optional[float] = None,
    face_det_stride: Optional[int] = None,
    detector_backend: Optional[str] = None,
) -> None:
    script_path = _third_party_root() / "Columbia_test.py"
    requested_device = os.environ.get("ASD_LRASD_DEVICE")
    if requested_device is None and sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        # On Apple Silicon, the stable default path is full CPU inference.
        requested_device = "cpu"
    resolved_face_det_scale = (
        face_det_scale if face_det_scale is not None
        else float(os.environ.get("ASD_LRASD_FACEDET_SCALE", "0.25"))
    )
    resolved_face_det_stride = (
        face_det_stride if face_det_stride is not None
        else int(os.environ.get("ASD_LRASD_FACEDET_STRIDE", "3"))
    )
    resolved_detector_backend = (
        detector_backend if detector_backend is not None
        else os.environ.get("ASD_LRASD_DETECTOR_BACKEND", "s3fd")
    )
    command = [
        sys.executable,
        str(script_path),
        "--detectorBackend",
        resolved_detector_backend,
        "--faceDetStride",
        str(resolved_face_det_stride),
        "--facedetScale",
        format(resolved_face_det_scale, ".3f"),
        "--videoName",
        video_name,
        "--videoFolder",
        str(video_folder),
    ]
    if start_s > 0:
        command.extend(["--start", format(start_s, ".3f")])
    if duration_s > 0:
        command.extend(["--duration", format(duration_s, ".3f")])
    if requested_device:
        if requested_device == "mps":
            command[2:2] = [
                "--device",
                "cpu",
                "--detectorDevice",
                "cpu",
                "--asdDevice",
                "mps",
            ]
        else:
            command[2:2] = ["--device", requested_device]
    completed = subprocess.run(
        command,
        cwd=str(_third_party_root()),
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip() or "LR-ASD demo failed")


def _ensure_playable_mp4(output_dir: Path) -> Path:
    avi_path = output_dir / "pyavi" / "video_out.avi"
    mp4_path = output_dir / "pyavi" / "video_out.mp4"
    if not mp4_path.exists():
        command = [
            "ffmpeg",
            "-y",
            "-i",
            str(avi_path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ]
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or "failed to convert LR-ASD AVI output to MP4")
    shutil.copy2(mp4_path, output_dir / "validation_overlay.mp4")
    return mp4_path


def _convert_lrasd_outputs(
    output_dir: Path,
    start_s: float = 0.0,
    duration_s: float = 0.0,
    face_det_scale: Optional[float] = None,
    face_det_stride: Optional[int] = None,
    detector_backend: Optional[str] = None,
) -> RunArtifacts:
    pyframes_dir = output_dir / "pyframes"
    frame_paths = sorted(pyframes_dir.glob("*.jpg"))
    timeline = [
        FrameStamp(frame_index=index, timestamp_s=index / 25.0)
        for index in range(len(frame_paths))
    ]

    tracks_payload = pickle.loads((output_dir / "pywork" / "tracks.pckl").read_bytes())
    scores_payload = pickle.loads((output_dir / "pywork" / "scores.pckl").read_bytes())
    tracks: List[Track] = []
    candidate_map: Dict[int, List[CandidateScore]] = {}

    for track_index, (track_payload, raw_scores) in enumerate(zip(tracks_payload, scores_payload), start=1):
        track_id = f"track_{track_index:04d}"
        smoothed_scores = _smooth_scores(list(float(score) for score in raw_scores))
        frames = track_payload["track"]["frame"].tolist()
        bboxes = track_payload["track"]["bbox"].tolist()
        observations: List[TrackObservation] = []
        for observation_index, (frame_index, bbox_values) in enumerate(zip(frames, bboxes)):
            score_index = min(observation_index, len(smoothed_scores) - 1)
            score = smoothed_scores[score_index] if smoothed_scores else 0.0
            bbox = _bbox_from_lrasd(bbox_values)
            timestamp_s = frame_index / 25.0
            observation = TrackObservation(
                frame_index=int(frame_index),
                timestamp_s=timestamp_s,
                bbox=bbox,
                visual_score=score,
                visual_score_normalized=score,
                audio_score=0.0,
                audio_score_normalized=0.0,
                fused_score=score,
            )
            observations.append(observation)
            candidate_map.setdefault(int(frame_index), []).append(
                CandidateScore(
                    track_id=track_id,
                    bbox=bbox,
                    visual_score=score,
                    visual_score_normalized=score,
                    audio_score=0.0,
                    audio_score_normalized=0.0,
                    fused_score=score,
                )
            )
        tracks.append(Track(track_id=track_id, observations=observations))

    frame_scores: List[FrameScore] = []
    predictions: List[Prediction] = []
    for stamp in timeline:
        candidates = sorted(
            candidate_map.get(stamp.frame_index, []),
            key=lambda candidate: candidate.fused_score,
            reverse=True,
        )
        winning_track_id = None
        winning_score = 0.0
        if candidates and candidates[0].fused_score >= 0.0:
            winning_track_id = candidates[0].track_id
            winning_score = candidates[0].fused_score
        frame_scores.append(
            FrameScore(
                frame_index=stamp.frame_index,
                timestamp_s=stamp.timestamp_s,
                candidates=candidates,
                winning_track_id=winning_track_id,
                winning_score=winning_score,
            )
        )
        predictions.append(
            Prediction(
                frame_index=stamp.frame_index,
                timestamp_s=stamp.timestamp_s,
                active_track_id=winning_track_id,
                score=winning_score,
            )
        )

    config_payload = PrototypeConfig().to_dict()
    config_payload["runtime"] = {
        "asd_backend_requested": "lrasd",
        "asd_backend_resolved": "lrasd",
        "lrasd_device": os.environ.get("ASD_LRASD_DEVICE", "auto"),
        "lrasd_detector_device": "cpu" if os.environ.get("ASD_LRASD_DEVICE") == "mps" else os.environ.get("ASD_LRASD_DEVICE", "auto"),
        "lrasd_asd_device": "mps" if os.environ.get("ASD_LRASD_DEVICE") == "mps" else os.environ.get("ASD_LRASD_DEVICE", "auto"),
        "lrasd_detector_backend": detector_backend if detector_backend is not None else os.environ.get("ASD_LRASD_DETECTOR_BACKEND", "s3fd"),
        "lrasd_face_det_stride": face_det_stride if face_det_stride is not None else int(os.environ.get("ASD_LRASD_FACEDET_STRIDE", "3")),
        "lrasd_face_det_scale": face_det_scale if face_det_scale is not None else float(os.environ.get("ASD_LRASD_FACEDET_SCALE", "0.25")),
        "lrasd_track_count": len(tracks),
        "lrasd_frame_count": len(timeline),
        "lrasd_start_s": start_s,
        "lrasd_duration_s": duration_s,
        "lrasd_raw_output_dir": str(output_dir),
    }

    return RunArtifacts(
        config=config_payload,
        timeline=timeline,
        tracks=tracks,
        frame_scores=frame_scores,
        predictions=predictions,
        metrics=None,
    )


def _third_party_root() -> Path:
    return Path(__file__).resolve().parents[2] / "third_party" / "LR-ASD"


def _bbox_from_lrasd(values: Sequence[float]) -> BoundingBox:
    x1, y1, x2, y2 = (float(value) for value in values)
    x = int(round(x1))
    y = int(round(y1))
    width = max(1, int(round(x2 - x1)))
    height = max(1, int(round(y2 - y1)))
    return BoundingBox(x=x, y=y, width=width, height=height)


def _smooth_scores(values: List[float]) -> List[float]:
    if not values:
        return []
    smoothed: List[float] = []
    for index in range(len(values)):
        start_index = max(0, index - 2)
        end_index = min(len(values), index + 3)
        window = values[start_index:end_index]
        smoothed.append(sum(window) / len(window))
    return smoothed
