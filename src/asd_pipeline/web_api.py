from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .api import run_active_speaker_detection, run_active_speaker_detection_pipeline
from .exceptions import ASDError, ASDInputError
from .focus import (
    DEFAULT_FOCUS_HOLD_S,
    build_focus_predictions,
    render_focus_overlay,
    write_focus_predictions,
)


class RunRequest(BaseModel):
    """`/run` 接口请求体。"""

    video_path: str
    output_dir: str
    start_s: float = 0.0
    duration_s: float = 0.0
    face_det_scale: Optional[float] = None
    face_det_stride: Optional[int] = None
    detector_backend: Optional[str] = None
    annotations_path: Optional[str] = None


class RunPipelineRequest(RunRequest):
    """`/run-pipeline` 接口请求体。"""

    from_stage: Optional[str] = None
    to_stage: Optional[str] = None
    reuse_existing_artifacts: bool = True
    force_rerun_stages: Optional[List[str]] = Field(default=None)


class RunTrackedRequest(RunRequest):
    """`/run-tracked` 接口请求体。"""

    focus_hold_s: float = Field(default=DEFAULT_FOCUS_HOLD_S, ge=0)


def create_app() -> FastAPI:
    """创建本机开发用 HTTP API 服务。"""

    app = FastAPI(
        title="asd-pipeline API",
        version="0.2.0",
        description="本机开发用的 LR-ASD HTTP 包装服务",
    )

    @app.exception_handler(ASDInputError)
    async def handle_input_error(_: Request, exc: ASDInputError) -> JSONResponse:
        """把公共 API 输入错误映射为 400。"""

        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "type": "ASDInputError",
                    "detail": exc.to_dict(),
                }
            },
        )

    @app.exception_handler(ASDError)
    async def handle_asd_error(_: Request, exc: ASDError) -> JSONResponse:
        """把其他公共 API 错误映射为 500。"""

        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "type": exc.__class__.__name__,
                    "detail": exc.to_dict(),
                }
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        """兜底处理未预期异常，避免直接暴露 traceback。"""

        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "type": exc.__class__.__name__,
                    "detail": {"message": str(exc)},
                }
            },
        )

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        """服务健康检查接口。"""

        return {
            "status": "ok",
            "service": "asd-pipeline",
            "version": "0.2.0",
        }

    @app.post("/run")
    async def run(request: RunRequest) -> Dict[str, Any]:
        """执行整跑入口，并返回结构化结果。"""

        result = run_active_speaker_detection(
            video_path=request.video_path,
            output_dir=request.output_dir,
            start_s=request.start_s,
            duration_s=request.duration_s,
            face_det_scale=request.face_det_scale,
            face_det_stride=request.face_det_stride,
            detector_backend=request.detector_backend,
            annotations_path=request.annotations_path,
        )
        return result.to_dict()

    @app.post("/run-tracked")
    async def run_tracked(request: RunTrackedRequest) -> Dict[str, Any]:
        """执行整跑入口，并追加带短暂停顿保持的 focus 输出。"""

        result = run_active_speaker_detection(
            video_path=request.video_path,
            output_dir=request.output_dir,
            start_s=request.start_s,
            duration_s=request.duration_s,
            face_det_scale=request.face_det_scale,
            face_det_stride=request.face_det_stride,
            detector_backend=request.detector_backend,
            annotations_path=request.annotations_path,
        )
        focus_result = build_focus_predictions(
            result=result,
            hold_s=request.focus_hold_s,
        )
        output_dir = result.artifacts.output_dir if result.artifacts else Path(request.output_dir)
        focus_predictions_path = write_focus_predictions(
            output_dir=output_dir,
            focus_result=focus_result,
        )
        focus_overlay_path = render_focus_overlay(
            output_dir=output_dir,
            focus_result=focus_result,
        )
        return {
            "result": result.to_dict(),
            "focus": {
                "hold_s": focus_result.hold_s,
                "active_frames": focus_result.active_frames,
                "focused_frames": focus_result.focused_frames,
                "focus_predictions_path": str(focus_predictions_path),
                "focus_overlay_path": str(focus_overlay_path),
            },
        }

    @app.post("/run-pipeline")
    async def run_pipeline(request: RunPipelineRequest) -> Dict[str, Any]:
        """执行阶段式入口，并返回阶段结果与结构化输出。"""

        pipeline_result = run_active_speaker_detection_pipeline(
            video_path=request.video_path,
            output_dir=request.output_dir,
            start_s=request.start_s,
            duration_s=request.duration_s,
            face_det_scale=request.face_det_scale,
            face_det_stride=request.face_det_stride,
            detector_backend=request.detector_backend,
            annotations_path=request.annotations_path,
            from_stage=request.from_stage,
            to_stage=request.to_stage,
            reuse_existing_artifacts=request.reuse_existing_artifacts,
            force_rerun_stages=request.force_rerun_stages,
        )
        return {
            "completed_stages": list(pipeline_result.completed_stages),
            "skipped_stages": list(pipeline_result.skipped_stages),
            "result": pipeline_result.result.to_dict() if pipeline_result.result is not None else None,
            "artifacts": pipeline_result.artifacts.to_dict(),
        }

    return app


app = create_app()
