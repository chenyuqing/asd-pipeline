from __future__ import annotations

import os
import pickle
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .config import PrototypeConfig
from .exceptions import ASDArtifactParseError, ASDBackendExecutionError, ASDDependencyError
from .lrasd_pipeline import (
    LRASDPipelineResult,
    LRASDStage,
    build_pipeline_context,
    collect_artifact_paths,
    require_stage_outputs,
    run_lrasd_pipeline,
)
from .metrics import evaluate_predictions, load_annotations
from .models import (
    ActiveSpeakerResult,
    ArtifactPaths,
    BoundingBox,
    CandidateScore,
    FrameScore,
    FrameStamp,
    Prediction,
    RunArtifacts,
    Track,
    TrackObservation,
)
from .pipeline import write_artifacts

BACKEND_NAME = "lrasd"


def run_lrasd_backend(
    video_path: Path,
    output_dir: Path,
    annotations_path: Optional[Path] = None,
    start_s: float = 0.0,
    duration_s: float = 0.0,
    face_det_scale: Optional[float] = None,
    face_det_stride: Optional[int] = None,
    detector_backend: Optional[str] = None,
) -> ActiveSpeakerResult:
    """运行 vendored LR-ASD，并组装为公共结果对象。"""

    pipeline_result = run_lrasd_pipeline_backend(
        video_path=video_path,
        output_dir=output_dir,
        annotations_path=annotations_path,
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
        from_stage=None,
        to_stage=LRASDStage.RENDER_OVERLAY.value,
        reuse_existing_artifacts=False,
        force_rerun_stages=None,
    )
    if pipeline_result.result is None:
        raise ASDArtifactParseError(
            "LR-ASD pipeline completed without producing a structured result",
            backend=BACKEND_NAME,
            output_dir=output_dir,
        )
    return pipeline_result.result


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
    """兼容旧调用方：返回 legacy RunArtifacts 结构。"""

    del config
    result = run_lrasd_backend(
        video_path=video_path,
        output_dir=output_dir,
        annotations_path=annotations_path,
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
    )
    return result.to_run_artifacts()


def run_lrasd_pipeline_backend(
    video_path: Path,
    output_dir: Path,
    annotations_path: Optional[Path] = None,
    start_s: float = 0.0,
    duration_s: float = 0.0,
    face_det_scale: Optional[float] = None,
    face_det_stride: Optional[int] = None,
    detector_backend: Optional[str] = None,
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
    reuse_existing_artifacts: bool = True,
    force_rerun_stages: Optional[Sequence[str]] = None,
) -> LRASDPipelineResult:
    """运行阶段式 LR-ASD pipeline，并在可用时组装结构化结果。"""

    output_dir = output_dir.resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    pipeline_result = run_lrasd_pipeline(
        video_path=video_path,
        output_dir=output_dir,
        annotations_path=annotations_path,
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
        from_stage=from_stage,
        to_stage=to_stage,
        reuse_existing_artifacts=reuse_existing_artifacts,
        force_rerun_stages=force_rerun_stages,
    )
    context = build_pipeline_context(
        video_path=video_path,
        output_dir=output_dir,
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
        annotations_path=annotations_path,
    )
    pipeline_result.artifacts = collect_artifact_paths(context)
    result = None
    if _stage_reached(to_stage, LRASDStage.SCORE_ASD):
        result = _build_public_result(
            output_dir=output_dir,
            annotations_path=annotations_path,
            start_s=start_s,
            duration_s=duration_s,
            face_det_scale=face_det_scale,
            face_det_stride=face_det_stride,
            detector_backend=detector_backend,
            include_overlay=_stage_reached(to_stage, LRASDStage.RENDER_OVERLAY),
        )
        pipeline_result.artifacts = result.artifacts or pipeline_result.artifacts
        pipeline_result.result = result
    return pipeline_result


def _ensure_playable_mp4(output_dir: Path) -> Path:
    """确保生成可播放的 MP4 overlay，并同步顶层 validation_overlay.mp4。"""

    avi_path = output_dir / "pyavi" / "video_out.avi"
    mp4_path = output_dir / "pyavi" / "video_out.mp4"
    if not avi_path.exists():
        raise ASDArtifactParseError(
            f"expected LR-ASD overlay AVI at {avi_path}",
            backend=BACKEND_NAME,
            output_dir=output_dir,
        )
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
        try:
            completed = subprocess.run(command, check=False, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise ASDDependencyError(
                "ffmpeg is required to convert the LR-ASD overlay to MP4",
                backend=BACKEND_NAME,
                output_dir=output_dir,
                command=command,
            ) from exc
        if completed.returncode != 0:
            raise ASDBackendExecutionError(
                completed.stderr.strip() or "failed to convert LR-ASD AVI output to MP4",
                backend=BACKEND_NAME,
                output_dir=output_dir,
                command=command,
                returncode=completed.returncode,
                stdout=completed.stdout.strip() or None,
                stderr=completed.stderr.strip() or None,
            )
    validation_overlay = output_dir / "validation_overlay.mp4"
    shutil.copy2(mp4_path, validation_overlay)
    return mp4_path


def _build_public_result(
    *,
    output_dir: Path,
    annotations_path: Optional[Path],
    start_s: float,
    duration_s: float,
    face_det_scale: Optional[float],
    face_det_stride: Optional[int],
    detector_backend: Optional[str],
    include_overlay: bool,
) -> ActiveSpeakerResult:
    """基于已存在的阶段工件组装公共结果。"""

    context = build_pipeline_context(
        video_path=output_dir.with_suffix(".mp4"),
        output_dir=output_dir,
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
        annotations_path=annotations_path,
    )
    if include_overlay:
        require_stage_outputs(context, [LRASDStage.RENDER_OVERLAY])
        playable_overlay = _ensure_playable_mp4(output_dir)
    else:
        require_stage_outputs(context, [LRASDStage.SCORE_ASD])
        playable_overlay = None
    result = _convert_lrasd_outputs(
        output_dir,
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
    )
    if annotations_path is not None:
        annotations = load_annotations(annotations_path)
        result.metrics = evaluate_predictions(result.predictions, annotations)
    result.artifacts = _collect_artifact_paths(output_dir, playable_overlay=playable_overlay)
    write_artifacts(output_dir, result.to_run_artifacts())
    return result


def _convert_lrasd_outputs(
    output_dir: Path,
    start_s: float = 0.0,
    duration_s: float = 0.0,
    face_det_scale: Optional[float] = None,
    face_det_stride: Optional[int] = None,
    detector_backend: Optional[str] = None,
) -> ActiveSpeakerResult:
    """把 LR-ASD 的原始 pickle/目录工件转换成仓库统一结果结构。"""

    try:
        pyframes_dir = _require_path(output_dir / "pyframes", output_dir=output_dir, kind="directory")
        pywork_dir = _require_path(output_dir / "pywork", output_dir=output_dir, kind="directory")
        # LR-ASD 默认按 25 FPS 导出帧，当前时间轴也以这个假设构造。
        frame_paths = sorted(pyframes_dir.glob("*.jpg"))
        timeline = [
            FrameStamp(frame_index=index, timestamp_s=index / 25.0)
            for index in range(len(frame_paths))
        ]

        tracks_pickle = _require_path(pywork_dir / "tracks.pckl", output_dir=output_dir)
        scores_pickle = _require_path(pywork_dir / "scores.pckl", output_dir=output_dir)
        tracks_payload = pickle.loads(tracks_pickle.read_bytes())
        scores_payload = pickle.loads(scores_pickle.read_bytes())
    except ASDArtifactParseError:
        raise
    except Exception as exc:
        raise ASDArtifactParseError(
            f"failed to parse LR-ASD output artifacts: {exc}",
            backend=BACKEND_NAME,
            output_dir=output_dir,
        ) from exc

    tracks: List[Track] = []
    candidate_map: Dict[int, List[CandidateScore]] = {}

    # 把第三方 track 和 score 转成仓库内部的 Track / FrameScore / Prediction。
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
    runtime = _build_runtime_metadata(
        output_dir=output_dir,
        track_count=len(tracks),
        frame_count=len(timeline),
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
    )

    return ActiveSpeakerResult(
        backend=BACKEND_NAME,
        config=config_payload,
        runtime=runtime,
        timeline=timeline,
        tracks=tracks,
        frame_scores=frame_scores,
        predictions=predictions,
        metrics=None,
    )


def _build_runtime_metadata(
    output_dir: Path,
    track_count: int,
    frame_count: int,
    start_s: float,
    duration_s: float,
    face_det_scale: Optional[float],
    face_det_stride: Optional[int],
    detector_backend: Optional[str],
) -> Dict[str, object]:
    """收集运行时元数据，供上层调试、展示和落盘。"""

    return {
        "asd_backend_requested": BACKEND_NAME,
        "asd_backend_resolved": BACKEND_NAME,
        "lrasd_device": os.environ.get("ASD_LRASD_DEVICE", "auto"),
        "lrasd_detector_device": (
            "cpu"
            if os.environ.get("ASD_LRASD_DEVICE") == "mps"
            else os.environ.get("ASD_LRASD_DEVICE", "auto")
        ),
        "lrasd_asd_device": (
            "mps"
            if os.environ.get("ASD_LRASD_DEVICE") == "mps"
            else os.environ.get("ASD_LRASD_DEVICE", "auto")
        ),
        "lrasd_detector_backend": (
            detector_backend
            if detector_backend is not None
            else os.environ.get("ASD_LRASD_DETECTOR_BACKEND", "s3fd")
        ),
        "lrasd_face_det_stride": (
            face_det_stride
            if face_det_stride is not None
            else int(os.environ.get("ASD_LRASD_FACEDET_STRIDE", "3"))
        ),
        "lrasd_face_det_scale": (
            face_det_scale
            if face_det_scale is not None
            else float(os.environ.get("ASD_LRASD_FACEDET_SCALE", "0.25"))
        ),
        "lrasd_track_count": track_count,
        "lrasd_frame_count": frame_count,
        "lrasd_start_s": start_s,
        "lrasd_duration_s": duration_s,
        "lrasd_raw_output_dir": str(output_dir),
    }


def _collect_artifact_paths(output_dir: Path, playable_overlay: Optional[Path]) -> ArtifactPaths:
    """汇总本次运行生成的关键工件路径。"""

    pyavi_dir = output_dir / "pyavi"
    pyframes_dir = output_dir / "pyframes"
    pywork_dir = output_dir / "pywork"
    validation_overlay = output_dir / "validation_overlay.mp4"
    return ArtifactPaths(
        output_dir=output_dir,
        validation_overlay=validation_overlay if validation_overlay.exists() else None,
        playable_overlay=playable_overlay if playable_overlay is not None and playable_overlay.exists() else None,
        raw_output_dir=output_dir,
        pyavi_dir=pyavi_dir if pyavi_dir.exists() else None,
        pyframes_dir=pyframes_dir if pyframes_dir.exists() else None,
        pywork_dir=pywork_dir if pywork_dir.exists() else None,
        raw_raw_track_pickle=(pywork_dir / "raw_tracks.pckl") if (pywork_dir / "raw_tracks.pckl").exists() else None,
        raw_track_pickle=(pywork_dir / "tracks.pckl") if (pywork_dir / "tracks.pckl").exists() else None,
        raw_score_pickle=(pywork_dir / "scores.pckl") if (pywork_dir / "scores.pckl").exists() else None,
    )


def _require_path(path: Path, *, output_dir: Path, kind: str = "file") -> Path:
    """统一校验 LR-ASD 预期输出是否存在。"""

    if path.exists():
        return path
    raise ASDArtifactParseError(
        f"expected LR-ASD {kind} at {path}",
        backend=BACKEND_NAME,
        output_dir=output_dir,
    )


def _stage_reached(to_stage: Optional[str], target_stage: LRASDStage) -> bool:
    """判断本次运行是否覆盖到某个目标阶段。"""

    if to_stage is None:
        return True
    requested_stage = LRASDStage(to_stage.strip().lower())
    stage_order = list(LRASDStage)
    return stage_order.index(requested_stage) >= stage_order.index(target_stage)


def _bbox_from_lrasd(values: Sequence[float]) -> BoundingBox:
    """把 LR-ASD 的 xyxy 框格式转换为仓库统一的 xywh。"""

    x1, y1, x2, y2 = (float(value) for value in values)
    x = int(round(x1))
    y = int(round(y1))
    width = max(1, int(round(x2 - x1)))
    height = max(1, int(round(y2 - y1)))
    return BoundingBox(x=x, y=y, width=width, height=height)


def _smooth_scores(values: List[float]) -> List[float]:
    """对 LR-ASD 原始分数做一个局部平滑，降低逐帧抖动。"""

    if not values:
        return []
    smoothed: List[float] = []
    for index in range(len(values)):
        start_index = max(0, index - 2)
        end_index = min(len(values), index + 3)
        window = values[start_index:end_index]
        smoothed.append(sum(window) / len(window))
    return smoothed
