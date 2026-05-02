from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import argparse
import json
import subprocess

from .models import BoundingBox
from .opencv_runtime import _require_cv2, iter_sampled_video_frames


@dataclass(frozen=True)
class CandidateOverlay:
    track_id: str
    bbox: BoundingBox
    fused_score: float


@dataclass(frozen=True)
class FrameOverlay:
    frame_index: int
    timestamp_s: float
    candidates: List[CandidateOverlay]
    active_track_id: Optional[str]
    active_score: float


@dataclass(frozen=True)
class RenderContext:
    sample_fps: float
    overlays_by_frame: Dict[int, FrameOverlay]
    audio_path: Optional[Path]
    output_path: Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asd-pipeline-visualize",
        description="Render validation overlays for an existing ASD run",
    )
    parser.add_argument("--video", required=True, help="Source clip used for the ASD run")
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Directory containing config.json, frame_scores.json, and predictions.json",
    )
    parser.add_argument(
        "--output",
        help="Output MP4 path; defaults to <run-dir>/validation_overlay.mp4",
    )
    return parser


def default_output_path(run_dir: Path) -> Path:
    return run_dir / "validation_overlay.mp4"


def load_render_context(run_dir: Path, output_path: Optional[Path] = None) -> RenderContext:
    config_payload = _load_json(run_dir / "config.json")
    frame_scores_payload = _load_json(run_dir / "frame_scores.json")
    predictions_payload = _load_json(run_dir / "predictions.json")

    sample_fps = float(config_payload.get("config", {}).get("sample_fps", 8.0))
    predictions_by_frame = {
        int(item["frame_index"]): item for item in predictions_payload.get("predictions", [])
    }
    overlays_by_frame: Dict[int, FrameOverlay] = {}

    for frame_payload in frame_scores_payload.get("frames", []):
        frame_index = int(frame_payload["frame_index"])
        prediction_payload = predictions_by_frame.get(frame_index, {})
        overlays_by_frame[frame_index] = FrameOverlay(
            frame_index=frame_index,
            timestamp_s=float(frame_payload["timestamp_s"]),
            candidates=[
                CandidateOverlay(
                    track_id=str(candidate["track_id"]),
                    bbox=_parse_bbox(candidate["bbox"]),
                    fused_score=float(candidate.get("fused_score", 0.0)),
                )
                for candidate in frame_payload.get("candidates", [])
            ],
            active_track_id=prediction_payload.get(
                "active_track_id",
                frame_payload.get("winning_track_id"),
            ),
            active_score=float(
                prediction_payload.get("score", frame_payload.get("winning_score", 0.0)) or 0.0
            ),
        )

    for prediction_payload in predictions_payload.get("predictions", []):
        frame_index = int(prediction_payload["frame_index"])
        overlays_by_frame.setdefault(
            frame_index,
            FrameOverlay(
                frame_index=frame_index,
                timestamp_s=float(prediction_payload["timestamp_s"]),
                candidates=[],
                active_track_id=prediction_payload.get("active_track_id"),
                active_score=float(prediction_payload.get("score", 0.0) or 0.0),
            ),
        )

    audio_path = run_dir / "audio.wav"
    resolved_output_path = output_path or default_output_path(run_dir)
    return RenderContext(
        sample_fps=sample_fps,
        overlays_by_frame=dict(sorted(overlays_by_frame.items())),
        audio_path=audio_path if audio_path.exists() else None,
        output_path=resolved_output_path,
    )


def render_validation_video(
    video_path: Path,
    run_dir: Path,
    output_path: Optional[Path] = None,
) -> Path:
    cv2 = _require_cv2()
    context = load_render_context(run_dir=run_dir, output_path=output_path)
    context.output_path.parent.mkdir(parents=True, exist_ok=True)
    encoder_process = None
    rendered_frames = 0
    try:
        for sampled_frame in iter_sampled_video_frames(video_path, context.sample_fps):
            annotated_frame = sampled_frame.frame.copy()
            overlay = context.overlays_by_frame.get(sampled_frame.frame_index)
            _draw_overlay(
                cv2=cv2,
                frame=annotated_frame,
                frame_index=sampled_frame.frame_index,
                timestamp_s=sampled_frame.timestamp_s,
                overlay=overlay,
            )

            if encoder_process is None:
                frame_height, frame_width = annotated_frame.shape[:2]
                encoder_process = _start_video_encoder(
                    output_path=context.output_path,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    sample_fps=context.sample_fps,
                    audio_path=context.audio_path,
                )
            _write_video_frame(encoder_process, annotated_frame)
            rendered_frames += 1
    except Exception:
        if encoder_process is not None:
            _abort_video_encoder(encoder_process)
        context.output_path.unlink(missing_ok=True)
        raise

    if rendered_frames == 0:
        raise RuntimeError("no sampled frames were rendered")
    if encoder_process is None:
        raise RuntimeError("ffmpeg video encoder failed to start")
    try:
        _finish_video_encoder(encoder_process)
    except Exception:
        context.output_path.unlink(missing_ok=True)
        raise

    return context.output_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    output_path = render_validation_video(
        video_path=Path(args.video),
        run_dir=Path(args.run_dir),
        output_path=Path(args.output) if args.output else None,
    )
    print(json.dumps({"output": str(output_path)}, indent=2))
    return 0


def _load_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_bbox(payload: Dict[str, object]) -> BoundingBox:
    return BoundingBox(
        x=int(payload["x"]),
        y=int(payload["y"]),
        width=int(payload["width"]),
        height=int(payload["height"]),
    )


def _draw_overlay(cv2, frame, frame_index: int, timestamp_s: float, overlay: Optional[FrameOverlay]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.55, min(0.9, frame.shape[0] / 1200))
    text_thickness = max(1, int(round(frame.shape[0] / 720)))
    line_height = max(24, int(30 * font_scale))
    margin = 12

    tracked_faces = 0
    if overlay is None:
        active_text = "ACTIVE SPEAKER: unavailable"
    else:
        tracked_faces = len(overlay.candidates)
        if overlay.active_track_id:
            active_text = (
                f"ACTIVE SPEAKER: {overlay.active_track_id} score={overlay.active_score:.2f}"
            )
        else:
            active_text = "ACTIVE SPEAKER: none"

        for candidate in overlay.candidates:
            is_active = candidate.track_id == overlay.active_track_id
            color = (0, 255, 0) if is_active else (0, 165, 255)
            thickness = 5 if is_active else 2
            top_left = (candidate.bbox.x, candidate.bbox.y)
            bottom_right = (
                candidate.bbox.x + candidate.bbox.width,
                candidate.bbox.y + candidate.bbox.height,
            )
            cv2.rectangle(frame, top_left, bottom_right, color, thickness)
            role_label = "SPEAKING" if is_active else "TRACK"
            label = f"{role_label} {candidate.track_id} {candidate.fused_score:.2f}"
            _draw_label(
                cv2=cv2,
                frame=frame,
                anchor_x=candidate.bbox.x,
                anchor_y=candidate.bbox.y,
                label=label,
                color=color,
                font=font,
                font_scale=font_scale,
                text_thickness=text_thickness,
            )

    header_lines = [
        f"frame={frame_index} t={timestamp_s:.2f}s sampled",
        active_text,
        f"tracked_faces={tracked_faces}",
    ]
    header_height = margin * 2 + line_height * len(header_lines)
    cv2.rectangle(frame, (0, 0), (min(frame.shape[1] - 1, 680), header_height), (0, 0, 0), -1)
    for line_number, text in enumerate(header_lines):
        color = (255, 255, 255)
        if text.startswith("ACTIVE SPEAKER:") and "none" not in text and "unavailable" not in text:
            color = (0, 255, 0)
        cv2.putText(
            frame,
            text,
            (margin, margin + (line_number + 1) * line_height - 6),
            font,
            font_scale,
            color,
            text_thickness,
            cv2.LINE_AA,
        )


def _draw_label(
    cv2,
    frame,
    anchor_x: int,
    anchor_y: int,
    label: str,
    color,
    font,
    font_scale: float,
    text_thickness: int,
) -> None:
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
    text_x = max(0, anchor_x)
    text_y = anchor_y - 10
    if text_y - text_height - baseline < 0:
        text_y = anchor_y + text_height + baseline + 10

    background_top_left = (text_x, max(0, text_y - text_height - baseline - 4))
    background_bottom_right = (
        min(frame.shape[1] - 1, text_x + text_width + 8),
        min(frame.shape[0] - 1, text_y + 4),
    )
    cv2.rectangle(frame, background_top_left, background_bottom_right, color, -1)
    cv2.putText(
        frame,
        label,
        (text_x + 4, text_y),
        font,
        font_scale,
        (0, 0, 0),
        text_thickness,
        cv2.LINE_AA,
    )


def _build_render_command(
    output_path: Path,
    frame_width: int,
    frame_height: int,
    sample_fps: float,
    audio_path: Optional[Path],
) -> List[str]:
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{frame_width}x{frame_height}",
        "-framerate",
        _format_ffmpeg_rate(sample_fps),
        "-i",
        "-",
    ]
    if audio_path is not None:
        command.extend(["-i", str(audio_path)])
    command.extend(
        [
            "-map",
            "0:v:0",
        ]
    )
    if audio_path is not None:
        command.extend(
            [
                "-map",
                "1:a:0",
            ]
        )
    command.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if audio_path is not None:
        command.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
            ]
        )
    command.extend(
        [
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
    return command


def _start_video_encoder(
    output_path: Path,
    frame_width: int,
    frame_height: int,
    sample_fps: float,
    audio_path: Optional[Path],
):
    command = _build_render_command(
        output_path=output_path,
        frame_width=frame_width,
        frame_height=frame_height,
        sample_fps=sample_fps,
        audio_path=audio_path,
    )
    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _write_video_frame(process, frame) -> None:
    if process.stdin is None:
        raise RuntimeError("ffmpeg video encoder stdin unavailable")
    try:
        process.stdin.write(frame.tobytes())
    except BrokenPipeError as error:
        process.wait()
        raise RuntimeError(
            "ffmpeg video encode failed: "
            + (_read_process_stderr(process) or "broken pipe while writing frames")
        ) from error


def _finish_video_encoder(process) -> None:
    if process.stdin is not None and not process.stdin.closed:
        process.stdin.close()
    returncode = process.wait()
    if returncode != 0:
        raise RuntimeError(
            "ffmpeg video encode failed: "
            + (_read_process_stderr(process) or f"exit code {returncode}")
        )


def _abort_video_encoder(process) -> None:
    if process.stdin is not None and not process.stdin.closed:
        process.stdin.close()
    if process.poll() is None:
        process.kill()
    process.wait()
    _read_process_stderr(process)


def _read_process_stderr(process) -> str:
    if process.stderr is None:
        return ""
    return process.stderr.read().decode("utf-8", errors="replace").strip()


def _format_ffmpeg_rate(sample_fps: float) -> str:
    return format(sample_fps, ".12g")


if __name__ == "__main__":
    raise SystemExit(main())
