from __future__ import annotations

import argparse
import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple
import wave
import zipfile

import cv2  # type: ignore
import numpy as np

from asd_pipeline.audio import moving_average, rms_for_timestamps
from asd_pipeline.config import PrototypeConfig
from asd_pipeline.scoring import apply_audio_gain, normalize_visual_track_scores, relative_competition_scores, visual_context_score
from asd_pipeline.utils import minmax_scale
from asd_pipeline.visual import compute_mouth_motion


COLUMNS = [
    "clip_id",
    "frame_timestamp",
    "x1",
    "y1",
    "x2",
    "y2",
    "label",
    "entity_id",
    "label_id",
    "sample_id",
]


@dataclass(frozen=True)
class AnnotationRow:
    clip_id: str
    frame_timestamp: float
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    entity_id: str
    label_id: int
    sample_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the current ASD fusion logic on a UniTalk-ASD sample."
    )
    parser.add_argument("--sample-dir", required=True, help="Sample directory containing CSV and zip files.")
    parser.add_argument("--output-dir", required=True, help="Directory for evaluation outputs.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="If > 0, only evaluate the first N CSV rows for a faster smoke run.",
    )
    return parser.parse_args()


def load_rows(csv_path: Path, max_rows: int = 0) -> List[AnnotationRow]:
    rows: List[AnnotationRow] = []
    with csv_path.open(newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            if len(row) != len(COLUMNS):
                raise ValueError(f"unexpected CSV row width {len(row)} in {csv_path}")
            rows.append(
                AnnotationRow(
                    clip_id=row[0],
                    frame_timestamp=float(row[1]),
                    x1=float(row[2]),
                    y1=float(row[3]),
                    x2=float(row[4]),
                    y2=float(row[5]),
                    label=row[6],
                    entity_id=row[7],
                    label_id=int(row[8]),
                    sample_id=row[9],
                )
            )
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return rows


def load_wav_mono16_from_bytes(payload: bytes) -> Tuple[int, List[float]]:
    with wave.open(io.BytesIO(payload), "rb") as handle:
        channel_count = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        raw_frames = handle.readframes(frame_count)
    if channel_count != 1:
        raise ValueError(f"expected mono wav, got {channel_count} channels")
    if sample_width != 2:
        raise ValueError(f"expected 16-bit wav, got sample width {sample_width}")
    samples = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
    return sample_rate, samples.tolist()


def load_gray_image_from_zip(archive: zipfile.ZipFile, member_path: str) -> np.ndarray:
    payload = archive.read(member_path)
    image_array = np.frombuffer(payload, dtype=np.uint8)
    decoded = cv2.imdecode(image_array, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        raise RuntimeError(f"failed to decode image: {member_path}")
    return decoded


def build_image_index(archive: zipfile.ZipFile) -> Dict[str, Dict[str, str]]:
    index: Dict[str, Dict[str, str]] = {}
    for member_name in archive.namelist():
        if not member_name.lower().endswith(".jpg"):
            continue
        member_path = Path(member_name)
        entity_id = member_path.parent.name
        timestamp_key = member_path.stem
        index.setdefault(entity_id, {})[timestamp_key] = member_name
    return index


def binary_metrics(labels: Sequence[int], predictions: Sequence[int]) -> Dict[str, float]:
    if len(labels) != len(predictions):
        raise ValueError("labels and predictions must align")
    tp = sum(1 for label, pred in zip(labels, predictions) if label == 1 and pred == 1)
    tn = sum(1 for label, pred in zip(labels, predictions) if label == 0 and pred == 0)
    fp = sum(1 for label, pred in zip(labels, predictions) if label == 0 and pred == 1)
    fn = sum(1 for label, pred in zip(labels, predictions) if label == 1 and pred == 0)
    total = len(labels)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positive_rate": sum(predictions) / total if total else 0.0,
        "label_positive_rate": sum(labels) / total if total else 0.0,
    }


def best_threshold(scores: Sequence[float], labels: Sequence[int]) -> Dict[str, float]:
    unique_thresholds = sorted({round(float(score), 6) for score in scores})
    candidates = [0.0] + unique_thresholds + [1.0]
    best = {
        "threshold": 0.0,
        "accuracy": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "f1": -1.0,
        "positive_rate": 0.0,
    }
    for threshold in candidates:
        predictions = [1 if score >= threshold else 0 for score in scores]
        metrics = binary_metrics(labels, predictions)
        if metrics["f1"] > best["f1"]:
            best = {"threshold": threshold, **metrics}
    return best


def evaluate_sample(sample_dir: Path, config: PrototypeConfig, max_rows: int = 0) -> Dict[str, object]:
    csv_files = sorted(sample_dir.glob("*.csv"))
    if len(csv_files) != 1:
        raise ValueError(f"expected exactly one CSV file under {sample_dir}")
    rows = load_rows(csv_files[0], max_rows=max_rows)
    by_entity: Dict[str, List[AnnotationRow]] = {}
    for row in rows:
        by_entity.setdefault(row.entity_id, []).append(row)
    for entity_rows in by_entity.values():
        entity_rows.sort(key=lambda item: item.frame_timestamp)

    video_zip = next(sample_dir.joinpath("clips_videos").glob("*.zip"))
    audio_zip = next(sample_dir.joinpath("clips_audios").glob("*.zip"))

    labels: List[int] = []
    audio_norm_all: List[float] = []
    visual_norm_all: List[float] = []
    fused_all: List[float] = []
    records: List[Dict[str, object]] = []

    with zipfile.ZipFile(video_zip) as video_archive, zipfile.ZipFile(audio_zip) as audio_archive:
        image_index = build_image_index(video_archive)
        frame_groups: Dict[float, List[Dict[str, object]]] = {}
        for entity_id, entity_rows in sorted(by_entity.items()):
            audio_member_path = f"{entity_rows[0].clip_id}/{entity_id}.wav"
            if audio_member_path not in audio_archive.namelist():
                continue
            sample_rate, audio_samples = load_wav_mono16_from_bytes(audio_archive.read(audio_member_path))
            start_s = entity_rows[0].frame_timestamp
            local_timestamps = [row.frame_timestamp - start_s for row in entity_rows]
            audio_scores = rms_for_timestamps(
                audio_samples,
                sample_rate=sample_rate,
                timestamps_s=local_timestamps,
                window_ms=config.audio_window_ms,
            )
            audio_scores = moving_average(audio_scores, config.audio_smoothing_radius)
            audio_norm = minmax_scale(audio_scores)

            visual_scores: List[float] = []
            previous_crop: np.ndarray | None = None
            for row in entity_rows:
                timestamp_key = f"{row.frame_timestamp:.2f}"
                image_member_path = image_index.get(entity_id, {}).get(timestamp_key)
                if image_member_path is None:
                    raise KeyError(f"missing crop for {entity_id} at {timestamp_key}")
                current_crop = load_gray_image_from_zip(video_archive, image_member_path)
                if previous_crop is None:
                    visual_scores.append(0.0)
                else:
                    visual_scores.append(
                        compute_mouth_motion(
                            previous_crop,
                            current_crop,
                            resize_width=config.visual_resize_width,
                            resize_height=config.visual_resize_height,
                        )
                    )
                previous_crop = current_crop
            visual_norm = normalize_visual_track_scores(visual_scores)

            for row, audio_value, visual_value in zip(entity_rows, audio_norm, visual_norm):
                label = 1 if row.label == "SPEAKING_AUDIBLE" else 0
                record = {
                    "entity_id": entity_id,
                    "timestamp_s": row.frame_timestamp,
                    "label": label,
                    "audio_score_norm": float(audio_value),
                    "visual_score_norm": float(visual_value),
                }
                frame_groups.setdefault(row.frame_timestamp, []).append(record)

        for timestamp_s in sorted(frame_groups.keys()):
            frame_records = frame_groups[timestamp_s]
            relative_scores = relative_competition_scores(
                record["visual_score_norm"] for record in frame_records
            )
            for record, relative_score in zip(frame_records, relative_scores):
                base_score = visual_context_score(
                    visual_track_score=float(record["visual_score_norm"]),
                    relative_competition_score=relative_score,
                )
                fused = apply_audio_gain(
                    base_score=base_score,
                    audio_score_normalized=float(record["audio_score_norm"]),
                )
                predicted = int(
                    fused >= config.active_threshold and record["audio_score_norm"] >= config.min_audio_gate
                )
                labels.append(int(record["label"]))
                audio_norm_all.append(float(record["audio_score_norm"]))
                visual_norm_all.append(float(record["visual_score_norm"]))
                fused_all.append(float(fused))
                records.append(
                    {
                        "entity_id": record["entity_id"],
                        "timestamp_s": timestamp_s,
                        "label": int(record["label"]),
                        "audio_score_norm": round(float(record["audio_score_norm"]), 6),
                        "visual_score_norm": round(float(record["visual_score_norm"]), 6),
                        "relative_visual_score": round(float(relative_score), 6),
                        "fused_score": round(float(fused), 6),
                        "predicted": predicted,
                    }
                )

    fused_predictions = [
        1 if fused >= config.active_threshold and audio_value >= config.min_audio_gate else 0
        for fused, audio_value in zip(fused_all, audio_norm_all)
    ]
    current_metrics = binary_metrics(labels, fused_predictions)
    audio_best = best_threshold(audio_norm_all, labels)
    visual_best = best_threshold(visual_norm_all, labels)
    fused_best = best_threshold(fused_all, labels)

    return {
        "sample_dir": str(sample_dir),
        "config": config.to_dict(),
        "max_rows": max_rows,
        "rows_evaluated": len(labels),
        "entity_count": len(by_entity),
        "current_rule_metrics": current_metrics,
        "best_audio_only_threshold_metrics": audio_best,
        "best_visual_only_threshold_metrics": visual_best,
        "best_fused_threshold_metrics": fused_best,
        "records_preview": records[:20],
    }


def build_report(result: Dict[str, object]) -> str:
    current = result["current_rule_metrics"]
    audio_best = result["best_audio_only_threshold_metrics"]
    visual_best = result["best_visual_only_threshold_metrics"]
    fused_best = result["best_fused_threshold_metrics"]
    return "\n".join(
        [
            "# UniTalk Track-Level ASD Evaluation",
            "",
            f"- Sample dir: `{result['sample_dir']}`",
            f"- Rows evaluated: `{result['rows_evaluated']}`",
            f"- Entity count: `{result['entity_count']}`",
            "",
            "## Current Rule",
            "",
            f"- Accuracy: `{current['accuracy']:.4f}`",
            f"- Precision: `{current['precision']:.4f}`",
            f"- Recall: `{current['recall']:.4f}`",
            f"- F1: `{current['f1']:.4f}`",
            f"- Positive rate: `{current['positive_rate']:.4f}`",
            "",
            "## Oracle Threshold Diagnostics",
            "",
            f"- Audio-only best F1: `{audio_best['f1']:.4f}` at threshold `{audio_best['threshold']:.4f}`",
            f"- Visual-only best F1: `{visual_best['f1']:.4f}` at threshold `{visual_best['threshold']:.4f}`",
            f"- Fused-score best F1: `{fused_best['f1']:.4f}` at threshold `{fused_best['threshold']:.4f}`",
            "",
            "## Interpretation",
            "",
            "This evaluates the ASD decision logic on known tracks, not detector+tracker quality.",
            "If current fused-rule F1 is already weak here, the logic itself is the bottleneck.",
            "If fused-score oracle is clearly better than the current rule, the score has signal but the current threshold/gating rule is leaving accuracy on the table.",
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    sample_dir = Path(args.sample_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    result = evaluate_sample(sample_dir, PrototypeConfig(), max_rows=args.max_rows)
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (output_dir / "report.md").write_text(build_report(result), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()
