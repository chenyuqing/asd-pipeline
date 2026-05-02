import unittest
from pathlib import Path
from unittest.mock import patch

from asd_pipeline.cli import build_parser, main
from asd_pipeline.lrasd_pipeline import LRASDPipelineResult
from asd_pipeline.models import ActiveSpeakerResult, ArtifactPaths


class CliTests(unittest.TestCase):
    def test_cli_accepts_annotations_output_dir_and_window_args(self) -> None:
        parser = build_parser()

        args = parser.parse_args([
            "input.mp4",
            "-o",
            "outputs/test-run",
            "--annotations",
            "anno.json",
            "--start",
            "199.79",
            "--duration",
            "55.0",
            "--face-det-scale",
            "0.35",
            "--face-det-stride",
            "1",
            "--detector-backend",
            "opencv-cascade",
        ])

        self.assertEqual(args.output_dir, "outputs/test-run")
        self.assertEqual(args.annotations, "anno.json")
        self.assertEqual(args.start, 199.79)
        self.assertEqual(args.duration, 55.0)
        self.assertEqual(args.face_det_scale, 0.35)
        self.assertEqual(args.face_det_stride, 1)
        self.assertEqual(args.detector_backend, "opencv-cascade")

    def test_cli_accepts_pipeline_stage_args(self) -> None:
        parser = build_parser()

        args = parser.parse_args([
            "input.mp4",
            "--from-stage",
            "track_faces",
            "--to-stage",
            "render_overlay",
            "--reuse-existing-artifacts",
            "--force-rerun-stage",
            "score_asd",
            "--force-rerun-stage",
            "render_overlay",
        ])

        self.assertEqual(args.from_stage, "track_faces")
        self.assertEqual(args.to_stage, "render_overlay")
        self.assertTrue(args.reuse_existing_artifacts)
        self.assertEqual(args.force_rerun_stage, ["score_asd", "render_overlay"])

    @patch("asd_pipeline.cli.run_active_speaker_detection")
    @patch("builtins.print")
    def test_cli_uses_public_api_and_prints_summary(self, mock_print, mock_run) -> None:
        mock_run.return_value = ActiveSpeakerResult(
            backend="lrasd",
            config={"sample_fps": 8.0},
            runtime={"asd_backend_resolved": "lrasd"},
            timeline=[],
            tracks=[],
            frame_scores=[],
            predictions=[],
            metrics=None,
            artifacts=None,
        )

        exit_code = main(["input.mp4", "-o", "outputs/test-run"])

        self.assertEqual(exit_code, 0)
        mock_run.assert_called_once()
        printed_summary = mock_print.call_args[0][0]
        self.assertIn('"backend": "lrasd"', printed_summary)

    @patch("asd_pipeline.cli.run_active_speaker_detection_pipeline")
    @patch("builtins.print")
    def test_cli_uses_pipeline_api_when_stage_args_are_present(self, mock_print, mock_pipeline) -> None:
        mock_pipeline.return_value = LRASDPipelineResult(
            completed_stages=["track_faces", "crop_tracks"],
            skipped_stages=["detect_faces"],
            result=None,
            artifacts=ArtifactPaths(output_dir=Path("/tmp/outputs")),
        )

        exit_code = main([
            "input.mp4",
            "--from-stage",
            "track_faces",
            "--to-stage",
            "crop_tracks",
            "--reuse-existing-artifacts",
        ])

        self.assertEqual(exit_code, 0)
        mock_pipeline.assert_called_once()
        printed_summary = mock_print.call_args[0][0]
        self.assertIn('"completed_stages"', printed_summary)


if __name__ == "__main__":
    unittest.main()
