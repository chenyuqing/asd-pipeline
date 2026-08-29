from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

from .exceptions import ASDInputError
from .opencv_runtime import _require_cv2
from .speaker_crop import (
    adaptive_stabilization_params,
    apply_deadzone,
    build_crop_window,
    calculate_vertical_crop_size,
    choose_target_center,
    index_focus_frames,
    limit_center_delta,
    load_focus_frames,
    median_center,
    should_hard_switch_track,
    smooth_center,
)


def build_parser() -> argparse.ArgumentParser:
    """构建 `asd-speaker-crop` 命令行参数。"""

    default_port = os.environ.get("ASD_API_PORT", "18080").strip() or "18080"
    default_api_base = f"http://127.0.0.1:{default_port}"

    parser = argparse.ArgumentParser(
        prog="asd-speaker-crop",
        description="Call ASD API and render a vertical 9:16 crop centered on the active speaker.",
    )
    parser.add_argument("--video", required=True, help="Path to the source video file.")
    parser.add_argument(
        "--output-dir",
        default="outputs/speaker-crop/latest",
        help="Directory to store ASD artifacts and cropped video outputs.",
    )
    parser.add_argument(
        "--api-base",
        default=default_api_base,
        help=f"ASD API base url, for example: {default_api_base}",
    )
    parser.add_argument("--start-s", type=float, default=0.0, help="Optional start offset in seconds.")
    parser.add_argument("--duration-s", type=float, default=0.0, help="Optional processing duration in seconds.")
    parser.add_argument(
        "--focus-hold-s",
        type=float,
        default=0.8,
        help="Hold duration used by /run-tracked, in seconds.",
    )
    parser.add_argument("--out-width", type=int, default=1080, help="Output vertical video width.")
    parser.add_argument("--out-height", type=int, default=1920, help="Output vertical video height.")
    parser.add_argument(
        "--smooth-alpha",
        type=float,
        default=0.16,
        help="Center smoothing factor in [0,1]. Higher means faster movement.",
    )
    parser.add_argument(
        "--stabilize-deadzone-ratio",
        type=float,
        default=0.05,
        help="Deadzone ratio relative to crop size. Small motion inside deadzone will be ignored.",
    )
    parser.add_argument(
        "--stabilize-max-speed",
        type=float,
        default=260.0,
        help="Maximum center moving speed in pixels per second.",
    )
    parser.add_argument(
        "--stabilize-median-window",
        type=int,
        default=5,
        help="Median filter window size for target centers within the same speaker track.",
    )
    parser.add_argument(
        "--switch-min-bbox-streak",
        type=int,
        default=3,
        help="Require this many consecutive bbox-valid frames before allowing a hard speaker switch.",
    )
    parser.add_argument(
        "--switch-recover-hold-frames",
        type=int,
        default=8,
        help="After bbox is missing, block hard switch for this many frames to avoid bounce-back jumps.",
    )
    parser.add_argument("--face-det-scale", type=float, default=None, help="Optional detector scale override.")
    parser.add_argument("--face-det-stride", type=int, default=None, help="Optional detector stride override.")
    parser.add_argument("--detector-backend", default=None, help="Optional detector backend override.")
    parser.add_argument(
        "--presmoother-min-segment-frames",
        type=int,
        default=15,
        help="Pre-render: merge speaker segments shorter than this into neighbors (0 = off).",
    )
    parser.add_argument(
        "--presmoother-sg-window",
        type=int,
        default=31,
        help="Pre-render: Savitzky-Golay window length for bbox center smoothing (odd, >= 3; 0 = off).",
    )
    parser.add_argument(
        "--presmoother-sg-poly",
        type=int,
        default=2,
        help="Pre-render: Savitzky-Golay polynomial order.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only call ASD API and export crop trajectory json, do not render video.",
    )
    return parser


# ── pre-render focus smoother ─────────────────────────────────────────────────

def prerender_smooth_focus_frames(
    frames: List["FocusFrame"],
    *,
    min_segment_frames: int = 15,
    sg_window: int = 31,
    sg_poly: int = 2,
) -> List["FocusFrame"]:
    """离线两阶段软化，在渲染前消除焦点轨迹的抖动。

    阶段 1 — 短段合并：把持续 < min_segment_frames 的 speaker segment 归并进
    相邻的更长段，消除 ASD 评分噪声引起的"眨眼"式切人。

    阶段 2 — Savitzky-Golay 平滑：对每个段内的 bbox 中心做离线 SG 滤波（保形、
    无时延），消除同一人脸轨迹内的位置抖动。

    两步都只修改 focus_track_id 和 bbox，不改变 frame_index / source / score。
    """
    from .speaker_crop import FocusFrame
    from .models import BoundingBox

    if not frames:
        return frames

    if min_segment_frames > 0:
        frames = _merge_short_segments(frames, min_segment_frames, FocusFrame)

    if sg_window >= 3:
        frames = _sg_smooth_bbox_centers(frames, sg_window, sg_poly, FocusFrame, BoundingBox)

    return frames


def _merge_short_segments(
    frames: List[Any],
    min_frames: int,
    FocusFrame: type,
) -> List[Any]:
    """把时长 < min_frames 的连续段合并进最近的更长相邻段。"""

    segments: List[Tuple[Optional[str], List[Any]]] = []
    for f in frames:
        tid = f.focus_track_id
        if segments and segments[-1][0] == tid:
            segments[-1][1].append(f)
        else:
            segments.append((tid, [f]))

    changed = True
    while changed:
        changed = False
        new_segs: List[Tuple[Optional[str], List[Any]]] = []
        i = 0
        while i < len(segments):
            tid, seg_frames = segments[i]
            if len(seg_frames) < min_frames and len(segments) > 1:
                left_len = len(segments[i - 1][1]) if i > 0 else -1
                right_len = len(segments[i + 1][1]) if i < len(segments) - 1 else -1
                if left_len >= right_len and i > 0:
                    donor_tid = segments[i - 1][0]
                    donor_bbox = next(
                        (f.bbox for f in reversed(segments[i - 1][1]) if f.bbox is not None), None
                    )
                    replaced = [
                        FocusFrame(
                            frame_index=f.frame_index,
                            focus_track_id=donor_tid,
                            source=f.source,
                            bbox=donor_bbox if f.bbox is None else f.bbox,
                        )
                        for f in seg_frames
                    ]
                    new_segs[-1] = (donor_tid, new_segs[-1][1] + replaced)
                    changed = True
                elif i < len(segments) - 1:
                    donor_tid = segments[i + 1][0]
                    donor_bbox = next(
                        (f.bbox for f in segments[i + 1][1] if f.bbox is not None), None
                    )
                    replaced = [
                        FocusFrame(
                            frame_index=f.frame_index,
                            focus_track_id=donor_tid,
                            source=f.source,
                            bbox=donor_bbox if f.bbox is None else f.bbox,
                        )
                        for f in seg_frames
                    ]
                    merged_frames = replaced + segments[i + 1][1]
                    new_segs.append((donor_tid, merged_frames))
                    i += 2
                    changed = True
                    continue
                else:
                    new_segs.append((tid, seg_frames))
            else:
                new_segs.append((tid, seg_frames))
            i += 1
        segments = new_segs

    result = [f for _, seg_frames in segments for f in seg_frames]
    result.sort(key=lambda f: f.frame_index)
    return result


def _sg_smooth_bbox_centers(
    frames: List[Any],
    window: int,
    poly: int,
    FocusFrame: type,
    BoundingBox: type,
) -> List[Any]:
    """对每个连续 track segment 内的 bbox 中心做 Savitzky-Golay 平滑。"""

    try:
        from scipy.signal import savgol_filter
        def smooth_1d(arr: List[float], win: int, poly: int) -> List[float]:
            w = min(win, len(arr))
            if w < 3:
                return arr
            if w % 2 == 0:
                w -= 1
            if w <= poly:
                return arr
            return list(savgol_filter(arr, w, poly))
    except ImportError:
        def smooth_1d(arr: List[float], win: int, poly: int) -> List[float]:
            half = win // 2
            out = []
            for i in range(len(arr)):
                lo, hi = max(0, i - half), min(len(arr), i + half + 1)
                out.append(sum(arr[lo:hi]) / (hi - lo))
            return out

    segments: List[Tuple[Optional[str], List[Any]]] = []
    for f in frames:
        tid = f.focus_track_id
        if segments and segments[-1][0] == tid:
            segments[-1][1].append(f)
        else:
            segments.append((tid, [f]))

    result_frames = []
    for tid, seg_frames in segments:
        valid_idx = [i for i, f in enumerate(seg_frames) if f.bbox is not None]
        if len(valid_idx) < 3:
            result_frames.extend(seg_frames)
            continue

        cx_raw = [seg_frames[i].bbox.x + seg_frames[i].bbox.width / 2.0 for i in valid_idx]
        cy_raw = [seg_frames[i].bbox.y + seg_frames[i].bbox.height / 2.0 for i in valid_idx]
        cw_raw = [float(seg_frames[i].bbox.width) for i in valid_idx]
        ch_raw = [float(seg_frames[i].bbox.height) for i in valid_idx]

        cx_sm = smooth_1d(cx_raw, window, poly)
        cy_sm = smooth_1d(cy_raw, window, poly)
        cw_sm = smooth_1d(cw_raw, window, poly)
        ch_sm = smooth_1d(ch_raw, window, poly)

        smooth_map = {
            valid_idx[j]: (cx_sm[j], cy_sm[j], cw_sm[j], ch_sm[j])
            for j in range(len(valid_idx))
        }
        for i, f in enumerate(seg_frames):
            if i in smooth_map:
                cx, cy, bw, bh = smooth_map[i]
                bw_i = max(1, int(round(bw)))
                bh_i = max(1, int(round(bh)))
                new_bbox = BoundingBox(
                    x=int(round(cx - bw_i / 2.0)),
                    y=int(round(cy - bh_i / 2.0)),
                    width=bw_i,
                    height=bh_i,
                )
                result_frames.append(FocusFrame(
                    frame_index=f.frame_index,
                    focus_track_id=f.focus_track_id,
                    source=f.source,
                    bbox=new_bbox,
                ))
            else:
                result_frames.append(f)

    result_frames.sort(key=lambda f: f.frame_index)
    return result_frames


# ── main ──────────────────────────────────────────────────────────────────────

def main(argv: Optional[list] = None) -> int:
    """命令入口：调用 ASD API 并生成竖屏跟随视频。"""

    parser = build_parser()
    args = parser.parse_args(argv)

    source_video = Path(args.video).expanduser().resolve()
    if not source_video.is_file():
        raise ASDInputError(f"video file not found: {source_video}")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    asd_output_dir = output_dir / "asd_run"
    asd_output_dir.mkdir(parents=True, exist_ok=True)

    api_response = _call_run_tracked_api(
        api_base=str(args.api_base),
        video_path=source_video,
        asd_output_dir=asd_output_dir,
        start_s=float(args.start_s or 0.0),
        duration_s=float(args.duration_s or 0.0),
        focus_hold_s=float(args.focus_hold_s),
        face_det_scale=args.face_det_scale,
        face_det_stride=args.face_det_stride,
        detector_backend=args.detector_backend,
    )
    focus_path = _resolve_focus_predictions_path(api_response, asd_output_dir)
    focus_frames = load_focus_frames(focus_path)
    focus_frames = prerender_smooth_focus_frames(
        focus_frames,
        min_segment_frames=int(args.presmoother_min_segment_frames),
        sg_window=int(args.presmoother_sg_window),
        sg_poly=int(args.presmoother_sg_poly),
    )
    focus_by_index = index_focus_frames(focus_frames)

    processing_video = _resolve_processing_video_path(api_response, source_video)
    debug_output_path = output_dir / "speaker_crop_debug.json"
    silent_output_path = output_dir / "speaker_crop_silent.mp4"
    final_output_path = output_dir / "speaker_crop.mp4"

    rendered_duration_s = _render_vertical_speaker_crop(
        processing_video=processing_video,
        focus_by_index=focus_by_index,
        output_path=silent_output_path,
        debug_path=debug_output_path,
        out_width=int(args.out_width),
        out_height=int(args.out_height),
        smooth_alpha=float(args.smooth_alpha),
        stabilize_deadzone_ratio=float(args.stabilize_deadzone_ratio),
        stabilize_max_speed=float(args.stabilize_max_speed),
        stabilize_median_window=int(args.stabilize_median_window),
        switch_min_bbox_streak=int(args.switch_min_bbox_streak),
        switch_recover_hold_frames=int(args.switch_recover_hold_frames),
        dry_run=bool(args.dry_run),
    )
    if not args.dry_run:
        _mux_audio_with_fallback(
            silent_video_path=silent_output_path,
            source_video_path=source_video,
            final_output_path=final_output_path,
            start_s=float(args.start_s or 0.0),
            duration_s=float(args.duration_s or 0.0),
            rendered_duration_s=rendered_duration_s,
        )

    summary = {
        "processing_video": str(processing_video),
        "focus_predictions_path": str(focus_path),
        "speaker_crop_silent_path": str(silent_output_path) if not args.dry_run else None,
        "speaker_crop_path": str(final_output_path) if not args.dry_run else None,
        "debug_path": str(debug_output_path),
        "dry_run": bool(args.dry_run),
        "rendered_duration_s": round(rendered_duration_s, 3),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _call_run_tracked_api(
    api_base: str,
    video_path: Path,
    asd_output_dir: Path,
    start_s: float,
    duration_s: float,
    focus_hold_s: float,
    face_det_scale: Optional[float],
    face_det_stride: Optional[int],
    detector_backend: Optional[str],
) -> Dict[str, Any]:
    """调用 `/run-tracked`，拿到焦点结果路径。"""

    url = f"{api_base.rstrip('/')}/run-tracked"
    payload: Dict[str, Any] = {
        "video_path": str(video_path),
        "output_dir": str(asd_output_dir),
        "start_s": start_s,
        "duration_s": duration_s,
        "focus_hold_s": focus_hold_s,
    }
    if face_det_scale is not None:
        payload["face_det_scale"] = face_det_scale
    if face_det_stride is not None:
        payload["face_det_stride"] = face_det_stride
    if detector_backend:
        payload["detector_backend"] = detector_backend

    request = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"/run-tracked failed with status {error.code}: {body}") from error
    except urllib.error.URLError as error:
        raise RuntimeError(f"failed to connect ASD API at {url}: {error}") from error

    try:
        return json.loads(response_body)
    except json.JSONDecodeError as error:
        raise RuntimeError("invalid JSON response from /run-tracked") from error


def _resolve_focus_predictions_path(api_payload: Dict[str, Any], asd_output_dir: Path) -> Path:
    """从 API 响应解析 `focus_predictions.json` 的路径。"""

    focus_payload = api_payload.get("focus")
    if not isinstance(focus_payload, dict):
        raise RuntimeError("missing 'focus' payload in /run-tracked response")
    focus_path_text = focus_payload.get("focus_predictions_path")
    if not isinstance(focus_path_text, str) or not focus_path_text.strip():
        fallback = asd_output_dir / "focus_predictions.json"
        if fallback.is_file():
            return fallback
        raise RuntimeError("missing focus_predictions_path in /run-tracked response")

    focus_path = Path(focus_path_text).expanduser().resolve()
    if not focus_path.is_file():
        raise RuntimeError(f"focus predictions file does not exist: {focus_path}")
    return focus_path


def _resolve_processing_video_path(api_payload: Dict[str, Any], source_video: Path) -> Path:
    """优先使用 ASD 窗口视频（保证 frame_index 对齐），否则回退原视频。"""

    result_payload = api_payload.get("result")
    if isinstance(result_payload, dict):
        artifacts_payload = result_payload.get("artifacts")
        if isinstance(artifacts_payload, dict):
            pyavi_dir = artifacts_payload.get("pyavi_dir")
            if isinstance(pyavi_dir, str) and pyavi_dir.strip():
                candidate = Path(pyavi_dir).expanduser().resolve() / "video.avi"
                if candidate.is_file():
                    return candidate
    return source_video


def _render_vertical_speaker_crop(
    processing_video: Path,
    focus_by_index: Dict[int, Any],
    output_path: Path,
    debug_path: Path,
    out_width: int,
    out_height: int,
    smooth_alpha: float,
    stabilize_deadzone_ratio: float,
    stabilize_max_speed: float,
    stabilize_median_window: int,
    switch_min_bbox_streak: int,
    switch_recover_hold_frames: int,
    dry_run: bool,
) -> float:
    """逐帧裁剪并导出静音竖屏视频。"""

    cv2 = _require_cv2()
    capture = cv2.VideoCapture(str(processing_video))
    if not capture.isOpened():
        raise RuntimeError(f"failed to open processing video: {processing_video}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        capture.release()
        raise RuntimeError(f"processing video has no frames: {processing_video}")

    frame_height, frame_width = first_frame.shape[:2]
    crop_width, crop_height = calculate_vertical_crop_size(
        frame_width=frame_width,
        frame_height=frame_height,
        out_width=out_width,
        out_height=out_height,
    )
    # 以裁剪窗口尺寸推导稳定阈值，避免分辨率变化导致参数失真。
    deadzone_ratio = max(0.0, float(stabilize_deadzone_ratio))
    deadzone_x_px = crop_width * deadzone_ratio
    deadzone_y_px = crop_height * deadzone_ratio
    max_delta_per_frame = max(0.0, float(stabilize_max_speed)) / max(1.0, fps)
    median_window = max(1, int(stabilize_median_window))
    min_bbox_streak = max(1, int(switch_min_bbox_streak))
    recover_hold_frames = max(0, int(switch_recover_hold_frames))

    writer = None
    if not dry_run:
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (out_width, out_height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError(f"failed to open video writer: {output_path}")

    last_center: Optional[Tuple[float, float]] = None
    committed_focus_track_id: Optional[str] = None
    center_history = deque(maxlen=median_window)
    bbox_valid_streak = 0
    recover_hold_remaining = 0
    frame_index = 0
    debug_items = []
    current_frame = first_frame

    while current_frame is not None:
        focus_frame = focus_by_index.get(frame_index)
        focus_track_id = focus_frame.focus_track_id if focus_frame is not None else None
        focus_bbox = focus_frame.bbox if focus_frame is not None else None
        bbox_valid = focus_bbox is not None
        if bbox_valid:
            bbox_valid_streak += 1
            if recover_hold_remaining > 0:
                recover_hold_remaining -= 1
        else:
            bbox_valid_streak = 0
            recover_hold_remaining = recover_hold_frames

        # 初始化承诺 speaker：避免第一段就依赖硬切逻辑。
        if committed_focus_track_id is None and focus_track_id and bbox_valid:
            committed_focus_track_id = focus_track_id

        track_change_detected = should_hard_switch_track(committed_focus_track_id, focus_track_id)
        hard_switch_allowed = (
            track_change_detected
            and bbox_valid
            and bbox_valid_streak >= min_bbox_streak
            and recover_hold_remaining == 0
        )
        hard_switch = bool(hard_switch_allowed)
        target_center = choose_target_center(
            bbox=focus_bbox,
            last_center=last_center,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        if hard_switch:
            # 说话人切换时清空历史，防止上一人的轨迹污染当前目标。
            center_history.clear()
            committed_focus_track_id = focus_track_id
        # 无框帧不更新历史，避免把“空检测”混入中值轨迹，造成恢复时跳动。
        if bbox_valid:
            center_history.append(target_center)
        filtered_center = median_center(list(center_history)) or target_center
        adaptive_alpha, adaptive_deadzone_x, adaptive_deadzone_y, adaptive_max_delta = adaptive_stabilization_params(
            base_alpha=smooth_alpha,
            base_deadzone_x_px=deadzone_x_px,
            base_deadzone_y_px=deadzone_y_px,
            base_max_delta_px=max_delta_per_frame,
            focus_bbox=focus_bbox,
            crop_width=crop_width,
            crop_height=crop_height,
        )
        if hard_switch:
            # 换人时直接切到新人中心，避免切人阶段拖影和慢吞吞过渡。
            stabilized_target = filtered_center
            smoothed_center = filtered_center
            limited_center = filtered_center
        else:
            stabilized_target = apply_deadzone(
                previous_center=last_center,
                target_center=filtered_center,
                deadzone_x_px=adaptive_deadzone_x,
                deadzone_y_px=adaptive_deadzone_y,
            )
            smoothed_center = smooth_center(last_center, stabilized_target, adaptive_alpha)
            limited_center = limit_center_delta(
                previous_center=last_center,
                target_center=smoothed_center,
                max_delta_px=adaptive_max_delta,
            )
        crop_window = build_crop_window(
            frame_width=frame_width,
            frame_height=frame_height,
            center_x=limited_center[0],
            center_y=limited_center[1],
            crop_width=crop_width,
            crop_height=crop_height,
        )
        last_center = limited_center
        if committed_focus_track_id is None and focus_track_id:
            committed_focus_track_id = focus_track_id

        crop_frame = current_frame[
            crop_window.y : crop_window.y + crop_window.height,
            crop_window.x : crop_window.x + crop_window.width,
        ]
        if writer is not None:
            resized_frame = cv2.resize(crop_frame, (out_width, out_height), interpolation=cv2.INTER_LINEAR)
            writer.write(resized_frame)

        debug_items.append(
            {
                "frame_index": frame_index,
                "focus_track_id": focus_frame.focus_track_id if focus_frame is not None else None,
                "focus_source": focus_frame.source if focus_frame is not None else None,
                "committed_focus_track_id": committed_focus_track_id,
                "track_change_detected": track_change_detected,
                "hard_switch": hard_switch,
                "hard_switch_allowed": hard_switch_allowed,
                "bbox_valid": bbox_valid,
                "bbox_valid_streak": bbox_valid_streak,
                "recover_hold_remaining": recover_hold_remaining,
                "target_center": [round(target_center[0], 3), round(target_center[1], 3)],
                "filtered_center": [round(filtered_center[0], 3), round(filtered_center[1], 3)],
                "stabilized_target": [round(stabilized_target[0], 3), round(stabilized_target[1], 3)],
                "smoothed_center": [round(smoothed_center[0], 3), round(smoothed_center[1], 3)],
                "limited_center": [round(limited_center[0], 3), round(limited_center[1], 3)],
                "adaptive_params": {
                    "alpha": round(adaptive_alpha, 4),
                    "deadzone_x_px": round(adaptive_deadzone_x, 3),
                    "deadzone_y_px": round(adaptive_deadzone_y, 3),
                    "max_delta_px": round(adaptive_max_delta, 3),
                },
                "crop_window": crop_window.to_dict(),
            }
        )

        ok, next_frame = capture.read()
        frame_index += 1
        current_frame = next_frame if ok else None

    capture.release()
    if writer is not None:
        writer.release()

    debug_path.write_text(
        json.dumps(
            {
                "processing_video": str(processing_video),
                "fps": fps,
                "frame_size": {"width": frame_width, "height": frame_height},
                "crop_size": {"width": crop_width, "height": crop_height},
                "output_size": {"width": out_width, "height": out_height},
                "stabilization": {
                    "smooth_alpha": smooth_alpha,
                    "deadzone_ratio": deadzone_ratio,
                    "deadzone_x_px": round(deadzone_x_px, 3),
                    "deadzone_y_px": round(deadzone_y_px, 3),
                    "max_speed_px_per_s": float(stabilize_max_speed),
                    "max_delta_per_frame_px": round(max_delta_per_frame, 3),
                    "median_window": median_window,
                    "switch_min_bbox_streak": min_bbox_streak,
                    "switch_recover_hold_frames": recover_hold_frames,
                },
                "frames": debug_items,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if frame_index <= 0:
        return 0.0
    return float(frame_index) / fps


def _mux_audio_with_fallback(
    silent_video_path: Path,
    source_video_path: Path,
    final_output_path: Path,
    start_s: float,
    duration_s: float,
    rendered_duration_s: float,
) -> None:
    """把原视频音轨合并回竖屏视频；如果失败则回退为静音版本。"""

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        shutil.copy2(silent_video_path, final_output_path)
        return

    merge_duration = duration_s if duration_s > 0 else rendered_duration_s
    cmd = [ffmpeg_bin, "-y", "-i", str(silent_video_path)]
    if start_s > 0:
        cmd.extend(["-ss", f"{start_s:.3f}"])
    if merge_duration > 0:
        cmd.extend(["-t", f"{merge_duration:.3f}"])
    cmd.extend(["-i", str(source_video_path)])
    cmd.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", str(final_output_path)])

    completed = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if completed.returncode != 0:
        shutil.copy2(silent_video_path, final_output_path)


if __name__ == "__main__":
    raise SystemExit(main())
    default_port = os.environ.get("ASD_API_PORT", "18080").strip() or "18080"
    default_api_base = f"http://127.0.0.1:{default_port}"

