from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List
import zipfile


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
        description="Analyze a UniTalk-ASD sample directory and emit a summary report."
    )
    parser.add_argument(
        "--sample-dir",
        required=True,
        help="Directory containing one sample CSV plus clips_videos/ and clips_audios/ zips.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for generated summary files.",
    )
    return parser.parse_args()


def load_rows(csv_path: Path) -> List[AnnotationRow]:
    rows: List[AnnotationRow] = []
    with csv_path.open(newline="") as handle:
        reader = csv.reader(handle)
        for line_number, row in enumerate(reader, start=1):
            if not row:
                continue
            if len(row) != len(COLUMNS):
                raise ValueError(
                    f"unexpected column count at line {line_number}: {len(row)} != {len(COLUMNS)}"
                )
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
    if not rows:
        raise ValueError(f"no annotation rows found in {csv_path}")
    return rows


def infer_frame_step(rows: Iterable[AnnotationRow]) -> float:
    timestamps = sorted({row.frame_timestamp for row in rows})
    deltas = [round(timestamps[index + 1] - timestamps[index], 5) for index in range(len(timestamps) - 1)]
    positive_deltas = [delta for delta in deltas if delta > 0]
    if not positive_deltas:
        return 0.04
    histogram = Counter(positive_deltas)
    return histogram.most_common(1)[0][0]


def merge_intervals(rows: List[AnnotationRow], frame_step: float) -> Dict[str, List[Dict[str, float]]]:
    by_entity: Dict[str, List[AnnotationRow]] = defaultdict(list)
    for row in rows:
        if row.label != "SPEAKING_AUDIBLE":
            continue
        by_entity[row.entity_id].append(row)

    max_gap = frame_step * 1.5
    merged: Dict[str, List[Dict[str, float]]] = {}
    for entity_id, items in sorted(by_entity.items()):
        items = sorted(items, key=lambda item: item.frame_timestamp)
        intervals: List[Dict[str, float]] = []
        start_s = items[0].frame_timestamp
        previous_s = items[0].frame_timestamp
        for item in items[1:]:
            if item.frame_timestamp - previous_s <= max_gap:
                previous_s = item.frame_timestamp
                continue
            intervals.append({"start_s": round(start_s, 3), "end_s": round(previous_s, 3)})
            start_s = item.frame_timestamp
            previous_s = item.frame_timestamp
        intervals.append({"start_s": round(start_s, 3), "end_s": round(previous_s, 3)})
        merged[entity_id] = intervals
    return merged


def summarize_zip(zip_path: Path, suffix: str) -> Dict[str, object]:
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    payload_names = [name for name in names if not name.endswith("/")]
    matching_payload = [name for name in payload_names if name.lower().endswith(suffix)]
    if suffix == ".jpg":
        entity_ids = sorted({Path(name).parent.name for name in matching_payload if Path(name).parent.name})
    else:
        entity_ids = sorted({Path(name).stem for name in matching_payload})
    return {
        "zip_path": str(zip_path),
        "payload_file_count": len(matching_payload),
        "entity_count": len(entity_ids),
        "example_paths": matching_payload[:10],
    }


def build_summary(sample_dir: Path, rows: List[AnnotationRow]) -> Dict[str, object]:
    clip_ids = sorted({row.clip_id for row in rows})
    entity_ids = sorted({row.entity_id for row in rows})
    label_counts = Counter(row.label for row in rows)
    timestamps = [row.frame_timestamp for row in rows]
    x_values = [row.x1 for row in rows] + [row.x2 for row in rows]
    y_values = [row.y1 for row in rows] + [row.y2 for row in rows]
    by_entity: Dict[str, List[AnnotationRow]] = defaultdict(list)
    for row in rows:
        by_entity[row.entity_id].append(row)

    entity_summaries = []
    for entity_id, items in by_entity.items():
        entity_label_counts = Counter(item.label for item in items)
        entity_summaries.append(
            {
                "entity_id": entity_id,
                "row_count": len(items),
                "start_s": round(min(item.frame_timestamp for item in items), 3),
                "end_s": round(max(item.frame_timestamp for item in items), 3),
                "label_counts": dict(entity_label_counts),
            }
        )
    entity_summaries.sort(key=lambda item: (-item["row_count"], item["entity_id"]))

    video_zip = next(sample_dir.joinpath("clips_videos").glob("*.zip"))
    audio_zip = next(sample_dir.joinpath("clips_audios").glob("*.zip"))

    return {
        "sample_dir": str(sample_dir),
        "clip_ids": clip_ids,
        "row_count": len(rows),
        "entity_count": len(entity_ids),
        "speaking_entity_count": sum(
            1 for item in entity_summaries if item["label_counts"].get("SPEAKING_AUDIBLE", 0) > 0
        ),
        "label_counts": dict(label_counts),
        "timestamp_range_s": [round(min(timestamps), 3), round(max(timestamps), 3)],
        "bbox_coordinate_range": {
            "x": [round(min(x_values), 6), round(max(x_values), 6)],
            "y": [round(min(y_values), 6), round(max(y_values), 6)],
        },
        "video_payload": summarize_zip(video_zip, ".jpg"),
        "audio_payload": summarize_zip(audio_zip, ".wav"),
        "top_entities_by_length": entity_summaries[:20],
        "conclusion": {
            "usable_for_track_level_asd": True,
            "usable_for_current_end_to_end_detector_tracker_benchmark": False,
            "reason": (
                "This sample provides per-entity face crops, per-entity audio snippets, and "
                "frame-level speaking labels, but not a single original full-frame video with "
                "canonical face-track IDs aligned to your pipeline output."
            ),
        },
    }


def build_report(summary: Dict[str, object], intervals: Dict[str, List[Dict[str, float]]]) -> str:
    speaking_entities = [
        (entity_id, segments)
        for entity_id, segments in intervals.items()
        if segments
    ]
    preview_lines = []
    for entity_id, segments in speaking_entities[:10]:
        preview_lines.append(f"- `{entity_id}`: {segments[:4]}")
    preview = "\n".join(preview_lines) if preview_lines else "- None"
    return "\n".join(
        [
            "# UniTalk-ASD Sample Report",
            "",
            f"- Sample dir: `{summary['sample_dir']}`",
            f"- Clip IDs: `{summary['clip_ids']}`",
            f"- Rows: `{summary['row_count']}`",
            f"- Entities: `{summary['entity_count']}`",
            f"- Speaking entities: `{summary['speaking_entity_count']}`",
            f"- Labels: `{summary['label_counts']}`",
            f"- Time range: `{summary['timestamp_range_s']}` seconds",
            "",
            "## What It Is",
            "",
            "This is a track-level active-speaker annotation sample.",
            "Each row is one entity observation at one frame timestamp with a normalized bbox and a speaking label.",
            "",
            "## Why It Is Not A Drop-In Benchmark For The Current Pipeline",
            "",
            "The sample ships cropped face images and per-entity audio clips, not one canonical full-frame video aligned to your detector/tracker output.",
            "That makes it good for validating speaking classification on known tracks, but not for measuring the detector+tracker+fusion stack end-to-end without extra alignment work.",
            "",
            "## Example Speaking Intervals",
            "",
            preview,
            "",
        ]
    )


def main() -> None:
    args = parse_args()
    sample_dir = Path(args.sample_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(sample_dir.glob("*.csv"))
    if len(csv_files) != 1:
        raise ValueError(f"expected exactly one CSV under {sample_dir}, found {len(csv_files)}")
    rows = load_rows(csv_files[0])
    frame_step = infer_frame_step(rows)
    intervals = merge_intervals(rows, frame_step=frame_step)
    summary = build_summary(sample_dir, rows)

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output_dir / "entity_intervals.json").write_text(
        json.dumps({"track_intervals": intervals}, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(build_report(summary, intervals), encoding="utf-8")

    print(json.dumps({"output_dir": str(output_dir), "frame_step_s": frame_step}, indent=2))


if __name__ == "__main__":
    main()
