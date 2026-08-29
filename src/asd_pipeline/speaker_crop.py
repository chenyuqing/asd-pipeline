from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import json
import math
import statistics

from .exceptions import ASDArtifactParseError
from .models import BoundingBox


@dataclass(frozen=True)
class FocusFrame:
    """单帧焦点信息。"""

    frame_index: int
    focus_track_id: Optional[str]
    source: Optional[str]
    bbox: Optional[BoundingBox]


def load_focus_frames(path: Path) -> List[FocusFrame]:
    """读取 `focus_predictions.json` 并解析为结构化帧列表。"""

    try:
        raw_payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ASDArtifactParseError(f"failed to read focus predictions: {path}") from error
    except json.JSONDecodeError as error:
        raise ASDArtifactParseError(f"invalid focus predictions json: {path}") from error

    predictions = raw_payload.get("predictions")
    if not isinstance(predictions, list):
        raise ASDArtifactParseError("focus predictions must contain a list field named 'predictions'")

    frames: List[FocusFrame] = []
    for item in predictions:
        if not isinstance(item, dict):
            continue
        frame_index = item.get("frame_index")
        if not isinstance(frame_index, int):
            continue
        bbox = _parse_bbox(item.get("bbox"))
        frames.append(
            FocusFrame(
                frame_index=frame_index,
                focus_track_id=_string_or_none(item.get("focus_track_id")),
                source=_string_or_none(item.get("source")),
                bbox=bbox,
            )
        )
    return frames


def calculate_vertical_crop_size(
    frame_width: int,
    frame_height: int,
    out_width: int,
    out_height: int,
) -> Tuple[int, int]:
    """在原视频内求一个可用的竖屏裁剪框尺寸（保持目标宽高比）。"""

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("frame size must be positive")
    if out_width <= 0 or out_height <= 0:
        raise ValueError("output size must be positive")

    target_ratio = float(out_width) / float(out_height)
    crop_height = frame_height
    crop_width = int(round(crop_height * target_ratio))

    if crop_width > frame_width:
        crop_width = frame_width
        crop_height = int(round(crop_width / target_ratio))

    crop_width = max(1, min(frame_width, crop_width))
    crop_height = max(1, min(frame_height, crop_height))
    return crop_width, crop_height


def choose_target_center(
    bbox: Optional[BoundingBox],
    last_center: Optional[Tuple[float, float]],
    frame_width: int,
    frame_height: int,
) -> Tuple[float, float]:
    """为当前帧选择目标中心：bbox 中心优先，其次沿用上一帧，再回退画面中心。"""

    if bbox is not None:
        return bbox.center()
    if last_center is not None:
        return last_center
    return (frame_width / 2.0, frame_height / 2.0)


def smooth_center(
    previous_center: Optional[Tuple[float, float]],
    target_center: Tuple[float, float],
    alpha: float,
) -> Tuple[float, float]:
    """对中心点做指数平滑，减小画面抖动。"""

    alpha = max(0.0, min(1.0, alpha))
    if previous_center is None:
        return target_center
    return (
        alpha * target_center[0] + (1.0 - alpha) * previous_center[0],
        alpha * target_center[1] + (1.0 - alpha) * previous_center[1],
    )


def apply_deadzone(
    previous_center: Optional[Tuple[float, float]],
    target_center: Tuple[float, float],
    deadzone_x_px: float,
    deadzone_y_px: float,
) -> Tuple[float, float]:
    """应用死区抑制：位移小于阈值时，保持上一帧中心不动。"""

    if previous_center is None:
        return target_center

    deadzone_x_px = max(0.0, float(deadzone_x_px))
    deadzone_y_px = max(0.0, float(deadzone_y_px))
    delta_x = target_center[0] - previous_center[0]
    delta_y = target_center[1] - previous_center[1]
    stabilized_x = previous_center[0] if abs(delta_x) <= deadzone_x_px else target_center[0]
    stabilized_y = previous_center[1] if abs(delta_y) <= deadzone_y_px else target_center[1]
    return (stabilized_x, stabilized_y)


def limit_center_delta(
    previous_center: Optional[Tuple[float, float]],
    target_center: Tuple[float, float],
    max_delta_px: float,
) -> Tuple[float, float]:
    """限制单帧最大位移，避免突发跳动导致镜头抽搐。"""

    if previous_center is None:
        return target_center
    max_delta_px = max(0.0, float(max_delta_px))
    if max_delta_px <= 0:
        return previous_center

    delta_x = target_center[0] - previous_center[0]
    delta_y = target_center[1] - previous_center[1]
    distance = math.hypot(delta_x, delta_y)
    if distance <= max_delta_px:
        return target_center

    scale = max_delta_px / distance
    return (
        previous_center[0] + delta_x * scale,
        previous_center[1] + delta_y * scale,
    )


def build_crop_window(
    frame_width: int,
    frame_height: int,
    center_x: float,
    center_y: float,
    crop_width: int,
    crop_height: int,
) -> BoundingBox:
    """根据中心点和裁剪框尺寸生成一个边界安全的裁剪窗口。"""

    half_width = crop_width / 2.0
    half_height = crop_height / 2.0

    clamped_center_x = min(max(center_x, half_width), frame_width - half_width)
    clamped_center_y = min(max(center_y, half_height), frame_height - half_height)

    left = int(round(clamped_center_x - half_width))
    top = int(round(clamped_center_y - half_height))
    left = min(max(0, left), max(0, frame_width - crop_width))
    top = min(max(0, top), max(0, frame_height - crop_height))
    return BoundingBox(x=left, y=top, width=crop_width, height=crop_height)


def index_focus_frames(frames: List[FocusFrame]) -> Dict[int, FocusFrame]:
    """把焦点帧列表转换为按 frame_index 查询的映射。"""

    return {frame.frame_index: frame for frame in frames}


def should_hard_switch_track(
    previous_track_id: Optional[str],
    current_track_id: Optional[str],
) -> bool:
    """判断是否需要“换人硬切”：仅在两帧都有 speaker 且 track_id 变化时触发。"""

    if not previous_track_id or not current_track_id:
        return False
    return previous_track_id != current_track_id


def median_center(points: Sequence[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """对一组中心点做中值滤波，抑制突发尖峰抖动。"""

    if not points:
        return None
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return (float(statistics.median(xs)), float(statistics.median(ys)))


def adaptive_stabilization_params(
    *,
    base_alpha: float,
    base_deadzone_x_px: float,
    base_deadzone_y_px: float,
    base_max_delta_px: float,
    focus_bbox: Optional[BoundingBox],
    crop_width: int,
    crop_height: int,
) -> Tuple[float, float, float, float]:
    """按人脸占比自适应稳定参数：脸越大，防抖越“稳”。"""

    if focus_bbox is None or crop_width <= 0 or crop_height <= 0:
        return (
            max(0.0, min(1.0, float(base_alpha))),
            max(0.0, float(base_deadzone_x_px)),
            max(0.0, float(base_deadzone_y_px)),
            max(0.0, float(base_max_delta_px)),
        )

    face_ratio_w = max(0.0, float(focus_bbox.width) / float(crop_width))
    face_ratio_h = max(0.0, float(focus_bbox.height) / float(crop_height))
    face_ratio = max(face_ratio_w, face_ratio_h)
    # 约定：当人脸占比超过 25% 后，逐步增强稳定强度。
    strength = min(1.0, max(0.0, (face_ratio - 0.25) / 0.75))

    # 放松近景锁定强度：仍然增强稳定，但避免“大头”镜头过于僵硬。
    alpha = max(0.05, float(base_alpha) * (1.0 - 0.4 * strength))
    deadzone_x = float(base_deadzone_x_px) * (1.0 + 1.4 * strength)
    deadzone_y = float(base_deadzone_y_px) * (1.0 + 1.2 * strength)
    max_delta = max(2.0, float(base_max_delta_px) * (1.0 - 0.35 * strength))
    return (alpha, deadzone_x, deadzone_y, max_delta)


def _parse_bbox(value: Any) -> Optional[BoundingBox]:
    """解析 bbox 字段。"""

    if not isinstance(value, dict):
        return None
    try:
        x = int(value["x"])
        y = int(value["y"])
        width = int(value["width"])
        height = int(value["height"])
    except (KeyError, TypeError, ValueError):
        return None
    if width <= 0 or height <= 0:
        return None
    return BoundingBox(x=x, y=y, width=width, height=height)


def _string_or_none(value: Any) -> Optional[str]:
    """把任意值安全转换为字符串。"""

    if isinstance(value, str) and value:
        return value
    return None
