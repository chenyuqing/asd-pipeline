from __future__ import annotations

from typing import Iterable, List

from .utils import minmax_scale


def smooth_sequence(values: Iterable[float], radius: int = 1) -> List[float]:
    values_list = [float(value) for value in values]
    if radius <= 0 or not values_list:
        return values_list
    smoothed: List[float] = []
    for index in range(len(values_list)):
        start_index = max(0, index - radius)
        end_index = min(len(values_list), index + radius + 1)
        window = values_list[start_index:end_index]
        smoothed.append(sum(window) / len(window))
    return smoothed


def normalize_visual_track_scores(values: Iterable[float]) -> List[float]:
    return minmax_scale(smooth_sequence(values, radius=1))


def relative_competition_scores(values: Iterable[float]) -> List[float]:
    values_list = [max(0.0, float(value)) for value in values]
    if not values_list:
        return []
    total = sum(values_list)
    if total <= 0:
        return [0.0 for _ in values_list]
    return [value / total for value in values_list]


def visual_context_score(
    visual_track_score: float,
    relative_competition_score: float,
) -> float:
    return 0.7 * visual_track_score + 0.3 * relative_competition_score


def apply_audio_gain(
    base_score: float,
    audio_score_normalized: float,
) -> float:
    return base_score * (0.25 + 0.75 * max(0.0, min(1.0, audio_score_normalized)))
