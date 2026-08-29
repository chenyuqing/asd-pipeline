from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
import json

from .exceptions import ASDArtifactParseError, ASDInputError
from .models import ActiveSpeakerResult, BoundingBox, CandidateScore, FrameScore, Prediction
from .opencv_runtime import _require_cv2, iter_sampled_video_frames
from .visualize import (
    _abort_video_encoder,
    _draw_label,
    _finish_video_encoder,
    _start_video_encoder,
    _write_video_frame,
)

DEFAULT_FOCUS_HOLD_S = 0.8
DEFAULT_SWITCH_STREAK_FRAMES = 3
DEFAULT_SWITCH_MARGIN = 0.15
DEFAULT_SWITCH_MIN_SCORE = 0.2
LRASD_VIDEO_FPS = 25.0


@dataclass(frozen=True)
class FocusPrediction:
    """单帧画面焦点结果，区分模型 active 和停顿 hold。"""

    frame_index: int
    timestamp_s: float
    focus_track_id: Optional[str]
    source: Optional[str]
    score: float
    bbox: Optional[BoundingBox]
    held_for_frames: int
    switch_candidate_track_id: Optional[str]
    switch_candidate_streak: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "focus_track_id": self.focus_track_id,
            "source": self.source,
            "score": self.score,
            "bbox": self.bbox.to_dict() if self.bbox is not None else None,
            "held_for_frames": self.held_for_frames,
            "switch_candidate_track_id": self.switch_candidate_track_id,
            "switch_candidate_streak": self.switch_candidate_streak,
        }


@dataclass(frozen=True)
class FocusResult:
    """focus 后处理的完整输出和统计信息。"""

    hold_s: float
    hold_frames: int
    active_frames: int
    focused_frames: int
    predictions: List[FocusPrediction]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hold_s": self.hold_s,
            "hold_frames": self.hold_frames,
            "active_frames": self.active_frames,
            "focused_frames": self.focused_frames,
            "predictions": [prediction.to_dict() for prediction in self.predictions],
        }


def build_focus_predictions(
    result: ActiveSpeakerResult,
    hold_s: float = DEFAULT_FOCUS_HOLD_S,
    fps: float = LRASD_VIDEO_FPS,
) -> FocusResult:
    """根据原始 ASD 结果生成带短暂停顿保持的 tracked 说话人序列。"""

    if hold_s < 0:
        raise ASDInputError("focus_hold_s must be greater than or equal to 0")
    if fps <= 0:
        raise ASDInputError("focus fps must be greater than 0")

    hold_frames = int(round(hold_s * fps))
    frame_scores_by_index = {
        frame_score.frame_index: frame_score for frame_score in result.frame_scores
    }
    focus_predictions: List[FocusPrediction] = []
    last_focus_track_id: Optional[str] = None
    last_focus_bbox: Optional[BoundingBox] = None
    frames_since_focus_active = 0
    switch_candidate_track_id: Optional[str] = None
    switch_candidate_streak = 0

    for prediction in result.predictions:
        had_focus_track = last_focus_track_id is not None
        frame_score = frame_scores_by_index.get(prediction.frame_index)
        lead_candidate = _pick_lead_candidate(frame_score)

        # 当前帧仍然明确支持上一位说话人，则直接保持 active，并清空挑战者状态。
        if last_focus_track_id is not None:
            current_focus_candidate = _find_candidate(frame_score, last_focus_track_id)
            if prediction.active_track_id == last_focus_track_id and current_focus_candidate is not None:
                last_focus_bbox = current_focus_candidate.bbox
                frames_since_focus_active = 0
                switch_candidate_track_id = None
                switch_candidate_streak = 0
                focus_predictions.append(
                    FocusPrediction(
                        frame_index=prediction.frame_index,
                        timestamp_s=prediction.timestamp_s,
                        focus_track_id=last_focus_track_id,
                        source="active",
                        score=current_focus_candidate.fused_score,
                        bbox=last_focus_bbox,
                        held_for_frames=0,
                        switch_candidate_track_id=None,
                        switch_candidate_streak=0,
                    )
                )
                continue

            # 上一位不是当前 active，但仍在候选里或仍在 hold 窗口内，先尝试保持。
            promoted_track_id, promoted_score = _evaluate_switch_candidate(
                current_focus_track_id=last_focus_track_id,
                current_focus_candidate=current_focus_candidate,
                lead_candidate=lead_candidate,
                switch_candidate_track_id=switch_candidate_track_id,
                switch_candidate_streak=switch_candidate_streak,
            )
            switch_candidate_track_id = promoted_track_id
            switch_candidate_streak = promoted_score

            if (
                switch_candidate_track_id is not None
                and switch_candidate_streak >= DEFAULT_SWITCH_STREAK_FRAMES
                and lead_candidate is not None
            ):
                last_focus_track_id = lead_candidate.track_id
                last_focus_bbox = lead_candidate.bbox
                frames_since_focus_active = 0
                switch_candidate_track_id = None
                switch_candidate_streak = 0
                focus_predictions.append(
                    FocusPrediction(
                        frame_index=prediction.frame_index,
                        timestamp_s=prediction.timestamp_s,
                        focus_track_id=last_focus_track_id,
                        source="active",
                        score=lead_candidate.fused_score,
                        bbox=last_focus_bbox,
                        held_for_frames=0,
                        switch_candidate_track_id=None,
                        switch_candidate_streak=0,
                    )
                )
                continue

            frames_since_focus_active += 1
            can_hold = (
                last_focus_bbox is not None
                and frames_since_focus_active <= hold_frames
            )
            if prediction.active_track_id is not None and lead_candidate is None:
                last_focus_track_id = prediction.active_track_id
                last_focus_bbox = None
                frames_since_focus_active = 0
                switch_candidate_track_id = None
                switch_candidate_streak = 0
                focus_predictions.append(
                    FocusPrediction(
                        frame_index=prediction.frame_index,
                        timestamp_s=prediction.timestamp_s,
                        focus_track_id=prediction.active_track_id,
                        source="active",
                        score=prediction.score,
                        bbox=None,
                        held_for_frames=0,
                        switch_candidate_track_id=None,
                        switch_candidate_streak=0,
                    )
                )
                continue
            if can_hold:
                if current_focus_candidate is not None:
                    last_focus_bbox = current_focus_candidate.bbox
                focus_predictions.append(
                    FocusPrediction(
                        frame_index=prediction.frame_index,
                        timestamp_s=prediction.timestamp_s,
                        focus_track_id=last_focus_track_id,
                        source="hold",
                        score=current_focus_candidate.fused_score if current_focus_candidate is not None else 0.0,
                        bbox=last_focus_bbox,
                        held_for_frames=frames_since_focus_active,
                        switch_candidate_track_id=switch_candidate_track_id,
                        switch_candidate_streak=switch_candidate_streak,
                    )
                )
                continue

        # 没有上一位可保持时，按原始结果启动一个新的 tracked speaker。
        if prediction.active_track_id is not None and not had_focus_track:
            candidate = _find_candidate(frame_score, prediction.active_track_id)
            bbox = candidate.bbox if candidate is not None else None
            if candidate is not None:
                last_focus_track_id = prediction.active_track_id
                last_focus_bbox = bbox
                frames_since_focus_active = 0
                switch_candidate_track_id = None
                switch_candidate_streak = 0
                focus_predictions.append(
                    FocusPrediction(
                        frame_index=prediction.frame_index,
                        timestamp_s=prediction.timestamp_s,
                        focus_track_id=prediction.active_track_id,
                        source="active",
                        score=candidate.fused_score,
                        bbox=bbox,
                        held_for_frames=0,
                        switch_candidate_track_id=None,
                        switch_candidate_streak=0,
                    )
                )
                continue
        elif prediction.active_track_id is not None and had_focus_track and lead_candidate is None:
            last_focus_track_id = prediction.active_track_id
            last_focus_bbox = None
            frames_since_focus_active = 0
            switch_candidate_track_id = None
            switch_candidate_streak = 0
            focus_predictions.append(
                FocusPrediction(
                    frame_index=prediction.frame_index,
                    timestamp_s=prediction.timestamp_s,
                    focus_track_id=prediction.active_track_id,
                    source="active",
                    score=prediction.score,
                    bbox=None,
                    held_for_frames=0,
                    switch_candidate_track_id=None,
                    switch_candidate_streak=0,
                )
            )
            continue

        last_focus_track_id = None
        last_focus_bbox = None
        frames_since_focus_active = 0
        switch_candidate_track_id = None
        switch_candidate_streak = 0
        focus_predictions.append(_empty_focus_prediction(prediction))

    active_frames = sum(1 for item in focus_predictions if item.source == "active")
    focused_frames = sum(1 for item in focus_predictions if item.focus_track_id is not None)
    return FocusResult(
        hold_s=hold_s,
        hold_frames=hold_frames,
        active_frames=active_frames,
        focused_frames=focused_frames,
        predictions=focus_predictions,
    )


def write_focus_predictions(output_dir: Path, focus_result: FocusResult) -> Path:
    """把 focus 结果写到 `focus_predictions.json`。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "focus_predictions.json"
    output_path.write_text(
        json.dumps(focus_result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def render_focus_overlay(
    output_dir: Path,
    focus_result: FocusResult,
    output_path: Optional[Path] = None,
) -> Path:
    """基于 LR-ASD 的窗口视频渲染 focus overlay，避免误渲染原始长视频。"""

    video_path = output_dir / "pyavi" / "video.avi"
    if not video_path.exists():
        raise ASDArtifactParseError(
            "LR-ASD window video is missing; expected output_dir/pyavi/video.avi",
            output_dir=output_dir,
        )

    audio_path = _resolve_lrasd_audio_path(output_dir)
    resolved_output_path = output_path or output_dir / "focus_overlay.mp4"
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    focus_by_frame = {item.frame_index: item for item in focus_result.predictions}

    cv2 = _require_cv2()
    encoder_process = None
    rendered_frames = 0
    try:
        for sampled_frame in iter_sampled_video_frames(video_path, LRASD_VIDEO_FPS):
            annotated_frame = sampled_frame.frame.copy()
            focus = focus_by_frame.get(sampled_frame.frame_index)
            _draw_focus_overlay(
                cv2=cv2,
                frame=annotated_frame,
                frame_index=sampled_frame.frame_index,
                timestamp_s=sampled_frame.timestamp_s,
                focus=focus,
            )
            if encoder_process is None:
                frame_height, frame_width = annotated_frame.shape[:2]
                encoder_process = _start_video_encoder(
                    output_path=resolved_output_path,
                    frame_width=frame_width,
                    frame_height=frame_height,
                    sample_fps=LRASD_VIDEO_FPS,
                    audio_path=audio_path,
                )
            _write_video_frame(encoder_process, annotated_frame)
            rendered_frames += 1
    except Exception:
        if encoder_process is not None:
            _abort_video_encoder(encoder_process)
        resolved_output_path.unlink(missing_ok=True)
        raise

    if rendered_frames == 0:
        raise ASDArtifactParseError("no frames were rendered for focus overlay", output_dir=output_dir)
    if encoder_process is None:
        raise ASDArtifactParseError("ffmpeg video encoder failed to start", output_dir=output_dir)
    try:
        _finish_video_encoder(encoder_process)
    except Exception:
        resolved_output_path.unlink(missing_ok=True)
        raise
    return resolved_output_path


def _find_candidate(
    frame_score: Optional[FrameScore],
    track_id: str,
) -> Optional[CandidateScore]:
    """在当前帧候选人里查找指定 track。"""

    if frame_score is None:
        return None
    for candidate in frame_score.candidates:
        if candidate.track_id == track_id:
            return candidate
    return None


def _pick_lead_candidate(frame_score: Optional[FrameScore]) -> Optional[CandidateScore]:
    """获取当前帧第一名候选人。"""

    if frame_score is None or not frame_score.candidates:
        return None
    return frame_score.candidates[0]


def _evaluate_switch_candidate(
    current_focus_track_id: str,
    current_focus_candidate: Optional[CandidateScore],
    lead_candidate: Optional[CandidateScore],
    switch_candidate_track_id: Optional[str],
    switch_candidate_streak: int,
) -> tuple[Optional[str], int]:
    """评估当前领先者是否足够强，可以进入或继续晋升观察期。"""

    if lead_candidate is None or lead_candidate.track_id == current_focus_track_id:
        return None, 0
    if lead_candidate.fused_score < DEFAULT_SWITCH_MIN_SCORE:
        return None, 0

    if current_focus_candidate is not None:
        is_stronger = lead_candidate.fused_score >= (
            current_focus_candidate.fused_score + DEFAULT_SWITCH_MARGIN
        )
        if not is_stronger:
            return None, 0

    if switch_candidate_track_id == lead_candidate.track_id:
        return switch_candidate_track_id, switch_candidate_streak + 1
    return lead_candidate.track_id, 1


def _empty_focus_prediction(prediction: Prediction) -> FocusPrediction:
    """生成没有焦点的占位帧，保持输出逐帧对齐。"""

    return FocusPrediction(
        frame_index=prediction.frame_index,
        timestamp_s=prediction.timestamp_s,
        focus_track_id=None,
        source=None,
        score=0.0,
        bbox=None,
        held_for_frames=0,
        switch_candidate_track_id=None,
        switch_candidate_streak=0,
    )


def _resolve_lrasd_audio_path(output_dir: Path) -> Optional[Path]:
    """优先使用 LR-ASD 窗口音频，避免 overlay 变成无声或错位。"""

    for candidate in (output_dir / "pyavi" / "audio.wav", output_dir / "audio.wav"):
        if candidate.exists():
            return candidate
    return None


def _draw_focus_overlay(cv2, frame, frame_index: int, timestamp_s: float, focus: Optional[FocusPrediction]) -> None:
    """在视频帧上绘制 active/hold 语义的单一焦点框。"""

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.55, min(0.9, frame.shape[0] / 1200))
    text_thickness = max(1, int(round(frame.shape[0] / 720)))
    line_height = max(24, int(30 * font_scale))
    margin = 12

    status_text = "FOCUS: none"
    status_color = (255, 255, 255)
    challenge_text = ""
    if focus is not None and focus.focus_track_id is not None and focus.bbox is not None:
        is_active = focus.source == "active"
        color = (0, 255, 0) if is_active else (0, 191, 255)
        status_color = color
        status_text = (
            f"FOCUS: {focus.focus_track_id} {focus.source} "
            f"score={focus.score:.2f} hold={focus.held_for_frames}"
        )
        if focus.switch_candidate_track_id is not None:
            challenge_text = (
                f"CHALLENGER: {focus.switch_candidate_track_id} "
                f"streak={focus.switch_candidate_streak}/{DEFAULT_SWITCH_STREAK_FRAMES}"
            )
        bbox = focus.bbox
        top_left = (bbox.x, bbox.y)
        bottom_right = (bbox.x + bbox.width, bbox.y + bbox.height)
        cv2.rectangle(frame, top_left, bottom_right, color, 5)
        label = f"{focus.source.upper()} {focus.focus_track_id}"
        _draw_label(
            cv2=cv2,
            frame=frame,
            anchor_x=bbox.x,
            anchor_y=bbox.y,
            label=label,
            color=color,
            font=font,
            font_scale=font_scale,
            text_thickness=text_thickness,
        )

    header_lines = [
        f"frame={frame_index} t={timestamp_s:.2f}s",
        status_text,
    ]
    if challenge_text:
        header_lines.append(challenge_text)
    header_height = margin * 2 + line_height * len(header_lines)
    cv2.rectangle(frame, (0, 0), (min(frame.shape[1] - 1, 760), header_height), (0, 0, 0), -1)
    for line_number, text in enumerate(header_lines):
        color = status_color if text.startswith("FOCUS:") else (255, 255, 255)
        if text.startswith("CHALLENGER:"):
            color = (0, 191, 255)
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
