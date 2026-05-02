from pathlib import Path
from typing import Dict, List, Optional, Sequence
import json

from .models import Prediction


def load_annotations(path: Path) -> Dict[str, List[Dict[str, float]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    intervals = payload.get("track_intervals", {})
    if not isinstance(intervals, dict):
        raise ValueError("annotation file must contain a 'track_intervals' object")
    normalized: Dict[str, List[Dict[str, float]]] = {}
    for track_id, entries in intervals.items():
        if not isinstance(entries, list):
            raise ValueError(f"annotation intervals for {track_id} must be a list")
        normalized[track_id] = []
        for entry in entries:
            normalized[track_id].append(
                {
                    "start_s": float(entry["start_s"]),
                    "end_s": float(entry["end_s"]),
                }
            )
    return normalized


def active_track_at_timestamp(
    annotations: Dict[str, List[Dict[str, float]]],
    timestamp_s: float,
) -> Optional[str]:
    for track_id in sorted(annotations.keys()):
        for interval in annotations[track_id]:
            if interval["start_s"] <= timestamp_s < interval["end_s"]:
                return track_id
    return None


def evaluate_predictions(
    predictions: Sequence[Prediction],
    annotations: Dict[str, List[Dict[str, float]]],
) -> Dict[str, float]:
    total_frames = len(predictions)
    exact_matches = 0
    active_tp = 0
    active_fp = 0
    active_fn = 0
    speech_tp = 0
    speech_fp = 0
    speech_fn = 0
    active_truth_frames = 0
    active_truth_matches = 0

    for prediction in predictions:
        truth = active_track_at_timestamp(annotations, prediction.timestamp_s)
        predicted = prediction.active_track_id

        if predicted == truth:
            exact_matches += 1

        if truth is not None:
            active_truth_frames += 1
            if predicted == truth:
                active_truth_matches += 1

        if predicted is not None and truth is not None and predicted == truth:
            active_tp += 1
        elif predicted is not None and predicted != truth:
            active_fp += 1
        elif truth is not None and predicted != truth:
            active_fn += 1

        predicted_speech = predicted is not None
        truth_speech = truth is not None
        if predicted_speech and truth_speech:
            speech_tp += 1
        elif predicted_speech and not truth_speech:
            speech_fp += 1
        elif truth_speech and not predicted_speech:
            speech_fn += 1

    return {
        "total_frames": total_frames,
        "frame_accuracy": _safe_divide(exact_matches, total_frames),
        "active_precision": _safe_divide(active_tp, active_tp + active_fp),
        "active_recall": _safe_divide(active_tp, active_tp + active_fn),
        "active_f1": _f1(active_tp, active_fp, active_fn),
        "speech_precision": _safe_divide(speech_tp, speech_tp + speech_fp),
        "speech_recall": _safe_divide(speech_tp, speech_tp + speech_fn),
        "speech_f1": _f1(speech_tp, speech_fp, speech_fn),
        "active_frame_accuracy": _safe_divide(active_truth_matches, active_truth_frames),
    }


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def _f1(true_positive: int, false_positive: int, false_negative: int) -> float:
    precision = _safe_divide(true_positive, true_positive + false_positive)
    recall = _safe_divide(true_positive, true_positive + false_negative)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
