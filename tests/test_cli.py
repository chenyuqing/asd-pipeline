import unittest
from unittest.mock import patch

from asd_pipeline.cli import build_parser, main
from asd_pipeline.models import ActiveSpeakerResult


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


if __name__ == "__main__":
    unittest.main()
