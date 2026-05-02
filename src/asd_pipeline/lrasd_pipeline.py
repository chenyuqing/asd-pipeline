from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set

from .exceptions import ASDArtifactParseError, ASDBackendExecutionError
from .models import ActiveSpeakerResult, ArtifactPaths

BACKEND_NAME = "lrasd"


class LRASDStage(str, Enum):
    """LR-ASD 阶段枚举，顺序即执行顺序。"""

    EXTRACT_VIDEO = "extract_video"
    EXTRACT_AUDIO = "extract_audio"
    EXTRACT_FRAMES = "extract_frames"
    DETECT_SCENES = "detect_scenes"
    DETECT_FACES = "detect_faces"
    TRACK_FACES = "track_faces"
    CROP_TRACKS = "crop_tracks"
    SCORE_ASD = "score_asd"
    RENDER_OVERLAY = "render_overlay"


STAGE_ORDER: List[LRASDStage] = [
    LRASDStage.EXTRACT_VIDEO,
    LRASDStage.EXTRACT_AUDIO,
    LRASDStage.EXTRACT_FRAMES,
    LRASDStage.DETECT_SCENES,
    LRASDStage.DETECT_FACES,
    LRASDStage.TRACK_FACES,
    LRASDStage.CROP_TRACKS,
    LRASDStage.SCORE_ASD,
    LRASDStage.RENDER_OVERLAY,
]


@dataclass(frozen=True)
class LRASDPipelineContext:
    """阶段式 pipeline 的共享上下文。"""

    video_path: Path
    output_dir: Path
    start_s: float
    duration_s: float
    face_det_scale: Optional[float]
    face_det_stride: Optional[int]
    detector_backend: Optional[str]
    annotations_path: Optional[Path]
    requested_device: Optional[str]
    save_path: Path
    pyavi_dir: Path
    pyframes_dir: Path
    pywork_dir: Path
    pycrop_dir: Path


@dataclass
class LRASDPipelineResult:
    """阶段式运行结果。"""

    completed_stages: List[str]
    skipped_stages: List[str]
    result: Optional[ActiveSpeakerResult]
    artifacts: ArtifactPaths


def run_lrasd_pipeline(
    *,
    video_path: Path,
    output_dir: Path,
    start_s: float = 0.0,
    duration_s: float = 0.0,
    face_det_scale: Optional[float] = None,
    face_det_stride: Optional[int] = None,
    detector_backend: Optional[str] = None,
    annotations_path: Optional[Path] = None,
    from_stage: Optional[str] = None,
    to_stage: Optional[str] = None,
    reuse_existing_artifacts: bool = True,
    force_rerun_stages: Optional[Iterable[str]] = None,
) -> LRASDPipelineResult:
    """按阶段运行 LR-ASD，并支持阶段恢复与工件复用。"""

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
    selected_stages = select_stages(from_stage=from_stage, to_stage=to_stage)
    force_rerun = {normalize_stage_name(stage) for stage in (force_rerun_stages or [])}

    # 在不复用已有工件时，先整体清理一次，再逐阶段用 --skipClean 保持目录不被重复删除。
    if context.output_dir.exists() and reuse_existing_artifacts is False:
        shutil.rmtree(context.output_dir)

    staged_input_path = stage_input_video(context)
    completed_stages: List[str] = []
    skipped_stages: List[str] = []
    try:
        for stage in selected_stages:
            if reuse_existing_artifacts and stage.value not in force_rerun and is_stage_complete(context, stage):
                skipped_stages.append(stage.value)
                continue
            run_stage_subprocess(context, stage)
            completed_stages.append(stage.value)
        return LRASDPipelineResult(
            completed_stages=completed_stages,
            skipped_stages=skipped_stages,
            result=None,
            artifacts=collect_artifact_paths(context),
        )
    finally:
        staged_input_path.unlink(missing_ok=True)


def build_pipeline_context(
    *,
    video_path: Path,
    output_dir: Path,
    start_s: float,
    duration_s: float,
    face_det_scale: Optional[float],
    face_det_stride: Optional[int],
    detector_backend: Optional[str],
    annotations_path: Optional[Path],
) -> LRASDPipelineContext:
    """构造阶段式 pipeline 共享上下文。"""

    resolved_output_dir = output_dir.resolve()
    return LRASDPipelineContext(
        video_path=video_path.resolve(),
        output_dir=resolved_output_dir,
        start_s=start_s,
        duration_s=duration_s,
        face_det_scale=face_det_scale,
        face_det_stride=face_det_stride,
        detector_backend=detector_backend,
        annotations_path=annotations_path,
        requested_device=os.environ.get("ASD_LRASD_DEVICE"),
        save_path=resolved_output_dir,
        pyavi_dir=resolved_output_dir / "pyavi",
        pyframes_dir=resolved_output_dir / "pyframes",
        pywork_dir=resolved_output_dir / "pywork",
        pycrop_dir=resolved_output_dir / "pycrop",
    )


def select_stages(from_stage: Optional[str], to_stage: Optional[str]) -> List[LRASDStage]:
    """根据起止阶段选择本次要执行的阶段序列。"""

    start_stage = LRASDStage(normalize_stage_name(from_stage)) if from_stage else STAGE_ORDER[0]
    end_stage = LRASDStage(normalize_stage_name(to_stage)) if to_stage else STAGE_ORDER[-1]
    start_index = STAGE_ORDER.index(start_stage)
    end_index = STAGE_ORDER.index(end_stage)
    if start_index > end_index:
        raise ValueError(f"from_stage {start_stage.value} must not come after to_stage {end_stage.value}")
    return STAGE_ORDER[start_index:end_index + 1]


def normalize_stage_name(stage_name: Optional[str]) -> str:
    """统一阶段名大小写与空值处理。"""

    if stage_name is None:
        raise ValueError("stage name cannot be None")
    return stage_name.strip().lower()


def stage_input_video(context: LRASDPipelineContext) -> Path:
    """把输入视频软链接到 vendored LR-ASD 约定的目录结构。"""

    context.output_dir.parent.mkdir(parents=True, exist_ok=True)
    staged_input_path = context.output_dir.with_suffix(context.video_path.suffix or ".mp4")
    if staged_input_path.exists() or staged_input_path.is_symlink():
        staged_input_path.unlink()
    staged_input_path.symlink_to(context.video_path)
    return staged_input_path


def run_stage_subprocess(context: LRASDPipelineContext, stage: LRASDStage) -> None:
    """调用 vendored Columbia_test.py 的单阶段入口。"""

    script_path = third_party_root() / "Columbia_test.py"
    command = [
        sys.executable,
        str(script_path),
        "--videoName",
        context.output_dir.name,
        "--videoFolder",
        str(context.output_dir.parent),
        "--stage",
        stage.value,
        "--skipClean",
    ]
    if context.face_det_scale is not None:
        command.extend(["--facedetScale", format(context.face_det_scale, ".3f")])
    if context.face_det_stride is not None:
        command.extend(["--faceDetStride", str(context.face_det_stride)])
    if context.detector_backend is not None:
        command.extend(["--detectorBackend", context.detector_backend])
    if context.start_s > 0:
        command.extend(["--start", format(context.start_s, ".3f")])
    if context.duration_s > 0:
        command.extend(["--duration", format(context.duration_s, ".3f")])
    if context.requested_device:
        if context.requested_device == "mps":
            command[2:2] = [
                "--device",
                "cpu",
                "--detectorDevice",
                "cpu",
                "--asdDevice",
                "mps",
            ]
        else:
            command[2:2] = ["--device", context.requested_device]

    completed = subprocess.run(
        command,
        cwd=str(third_party_root()),
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise ASDBackendExecutionError(
            completed.stderr.strip() or completed.stdout.strip() or f"LR-ASD stage {stage.value} failed",
            backend=BACKEND_NAME,
            output_dir=context.output_dir,
            command=command,
            returncode=completed.returncode,
            stdout=completed.stdout.strip() or None,
            stderr=completed.stderr.strip() or None,
        )


def is_stage_complete(context: LRASDPipelineContext, stage: LRASDStage) -> bool:
    """根据工件存在性判断某个阶段是否已经完成。"""

    if stage == LRASDStage.EXTRACT_VIDEO:
        return (context.pyavi_dir / "video.avi").exists()
    if stage == LRASDStage.EXTRACT_AUDIO:
        return (context.pyavi_dir / "audio.wav").exists()
    if stage == LRASDStage.EXTRACT_FRAMES:
        return any(context.pyframes_dir.glob("*.jpg"))
    if stage == LRASDStage.DETECT_SCENES:
        return (context.pywork_dir / "scene.pckl").exists()
    if stage == LRASDStage.DETECT_FACES:
        return (context.pywork_dir / "faces.pckl").exists()
    if stage == LRASDStage.TRACK_FACES:
        return (context.pywork_dir / "raw_tracks.pckl").exists()
    if stage == LRASDStage.CROP_TRACKS:
        return (context.pywork_dir / "tracks.pckl").exists() and any(context.pycrop_dir.glob("*.avi"))
    if stage == LRASDStage.SCORE_ASD:
        return (context.pywork_dir / "scores.pckl").exists()
    if stage == LRASDStage.RENDER_OVERLAY:
        return (context.pyavi_dir / "video_out.avi").exists()
    return False


def require_stage_outputs(context: LRASDPipelineContext, stages: Sequence[LRASDStage]) -> None:
    """确保指定阶段对应的输出工件都已经存在。"""

    missing = [stage.value for stage in stages if is_stage_complete(context, stage) is False]
    if missing:
        raise ASDArtifactParseError(
            f"missing required stage outputs: {', '.join(missing)}",
            backend=BACKEND_NAME,
            output_dir=context.output_dir,
        )


def collect_artifact_paths(context: LRASDPipelineContext) -> ArtifactPaths:
    """收集当前输出目录下已经存在的关键工件。"""

    pywork_dir = context.pywork_dir
    return ArtifactPaths(
        output_dir=context.output_dir,
        validation_overlay=(context.output_dir / "validation_overlay.mp4") if (context.output_dir / "validation_overlay.mp4").exists() else None,
        playable_overlay=(context.pyavi_dir / "video_out.mp4") if (context.pyavi_dir / "video_out.mp4").exists() else None,
        raw_output_dir=context.output_dir,
        pyavi_dir=context.pyavi_dir if context.pyavi_dir.exists() else None,
        pyframes_dir=context.pyframes_dir if context.pyframes_dir.exists() else None,
        pywork_dir=pywork_dir if pywork_dir.exists() else None,
        raw_raw_track_pickle=(pywork_dir / "raw_tracks.pckl") if (pywork_dir / "raw_tracks.pckl").exists() else None,
        raw_track_pickle=(pywork_dir / "tracks.pckl") if (pywork_dir / "tracks.pckl").exists() else None,
        raw_score_pickle=(pywork_dir / "scores.pckl") if (pywork_dir / "scores.pckl").exists() else None,
    )


def third_party_root() -> Path:
    """返回 vendored LR-ASD 根目录。"""

    return Path(__file__).resolve().parents[2] / "third_party" / "LR-ASD"
