from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Union

from .exceptions import ASDInputError
from .lrasd_pipeline import LRASDPipelineResult, select_stages
from .lrasd_runtime import run_lrasd_backend, run_lrasd_pipeline_backend
from .models import ActiveSpeakerResult

PathLike = Union[str, Path]


def run_active_speaker_detection(
    video_path: PathLike,
    *,
    output_dir: PathLike,
    start_s: float = 0.0,
    duration_s: float = 0.0,
    face_det_scale: Optional[float] = None,
    face_det_stride: Optional[int] = None,
    detector_backend: Optional[str] = None,
    annotations_path: Optional[PathLike] = None,
) -> ActiveSpeakerResult:
    """公共入口：运行 LR-ASD，并返回统一的结构化结果对象。"""

    resolved_video_path, resolved_output_dir, resolved_annotations_path = _validate_common_inputs(
        video_path=video_path,
        output_dir=output_dir,
        annotations_path=annotations_path,
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
    )

    return run_lrasd_backend(
        video_path=resolved_video_path,
        output_dir=resolved_output_dir,
        annotations_path=resolved_annotations_path,
        start_s=float(start_s or 0.0),
        duration_s=float(duration_s or 0.0),
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
    )


def run_active_speaker_detection_pipeline(
    video_path: PathLike,
    *,
    output_dir: PathLike,
    start_s: float = 0.0,
    duration_s: float = 0.0,
    face_det_scale: Optional[float] = None,
    face_det_stride: Optional[int] = None,
    detector_backend: Optional[str] = None,
    annotations_path: Optional[PathLike] = None,
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
    reuse_existing_artifacts: bool = True,
    force_rerun_stages: Optional[Iterable[str]] = None,
) -> LRASDPipelineResult:
    """公共入口：按阶段运行 LR-ASD，并在可用时返回结构化结果。"""

    resolved_video_path, resolved_output_dir, resolved_annotations_path = _validate_common_inputs(
        video_path=video_path,
        output_dir=output_dir,
        annotations_path=annotations_path,
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
    )
    try:
        select_stages(from_stage=from_stage, to_stage=to_stage)
    except ValueError as exc:
        raise ASDInputError(str(exc)) from exc
    try:
        if force_rerun_stages is not None:
            for stage_name in force_rerun_stages:
                select_stages(from_stage=stage_name, to_stage=stage_name)
    except ValueError as exc:
        raise ASDInputError(str(exc)) from exc

    return run_lrasd_pipeline_backend(
        video_path=resolved_video_path,
        output_dir=resolved_output_dir,
        annotations_path=resolved_annotations_path,
        start_s=float(start_s or 0.0),
        duration_s=float(duration_s or 0.0),
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
        from_stage=from_stage,
        to_stage=to_stage,
        reuse_existing_artifacts=reuse_existing_artifacts,
        force_rerun_stages=list(force_rerun_stages) if force_rerun_stages is not None else None,
    )


def _validate_common_inputs(
    *,
    video_path: PathLike,
    output_dir: PathLike,
    annotations_path: Optional[PathLike],
    start_s: float,
    duration_s: float,
    face_det_scale: Optional[float],
    face_det_stride: Optional[int],
) -> tuple[Path, Path, Optional[Path]]:
    """统一校验公共 API 输入，避免整跑与分阶段入口分叉。"""

    resolved_video_path = Path(video_path).expanduser().resolve()
    resolved_output_dir = Path(output_dir).expanduser().resolve()
    resolved_annotations_path = (
        Path(annotations_path).expanduser().resolve()
        if annotations_path is not None
        else None
    )

    # 在公共 API 层做输入校验，把错误尽早转换成稳定的 typed error。
    if not resolved_video_path.exists():
        raise ASDInputError(f"video file does not exist: {resolved_video_path}")
    if not resolved_video_path.is_file():
        raise ASDInputError(f"video path must be a file: {resolved_video_path}")
    if start_s < 0:
        raise ASDInputError("start_s must be >= 0")
    if duration_s < 0:
        raise ASDInputError("duration_s must be >= 0")
    if face_det_stride is not None and face_det_stride <= 0:
        raise ASDInputError("face_det_stride must be > 0")
    if face_det_scale is not None and face_det_scale <= 0:
        raise ASDInputError("face_det_scale must be > 0")
    if resolved_annotations_path is not None and not resolved_annotations_path.exists():
        raise ASDInputError(f"annotations file does not exist: {resolved_annotations_path}")
    if resolved_annotations_path is not None and not resolved_annotations_path.is_file():
        raise ASDInputError(f"annotations path must be a file: {resolved_annotations_path}")
    return resolved_video_path, resolved_output_dir, resolved_annotations_path
