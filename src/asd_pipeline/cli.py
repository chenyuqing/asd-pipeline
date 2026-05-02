import argparse
import json
from pathlib import Path
from typing import Optional

from .lrasd_runtime import run_lrasd_video


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asd-pipeline",
        description="LR-ASD active-speaker-detection runner",
    )
    parser.add_argument("video", nargs="?", help="Path to the input video")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="outputs/latest",
        help="Directory for run artifacts",
    )
    parser.add_argument(
        "--annotations",
        help="Optional annotation JSON for scoring",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Optional start time in seconds for running LR-ASD on a window of the source video",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional duration in seconds for running LR-ASD on a window of the source video",
    )
    parser.add_argument(
        "--face-det-scale",
        type=float,
        default=None,
        help="Optional S3FD face detector scale override",
    )
    parser.add_argument(
        "--face-det-stride",
        type=int,
        default=None,
        help="Optional face detector stride override",
    )
    parser.add_argument(
        "--detector-backend",
        default=None,
        help="Optional detector backend override for LR-ASD preprocessing (for example: s3fd or opencv-cascade)",
    )
    return parser


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.video:
        parser.print_help()
        return 0

    artifacts = run_lrasd_video(
        video_path=Path(args.video),
        output_dir=Path(args.output_dir),
        annotations_path=Path(args.annotations) if args.annotations else None,
        start_s=float(args.start or 0.0),
        duration_s=float(args.duration or 0.0),
        face_det_scale=args.face_det_scale,
        face_det_stride=args.face_det_stride,
        detector_backend=args.detector_backend,
    )
    summary = {
        "tracks": len(artifacts.tracks),
        "frames": len(artifacts.timeline),
        "predicted_active_frames": sum(
            1 for prediction in artifacts.predictions if prediction.active_track_id is not None
        ),
        "metrics": artifacts.metrics,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
