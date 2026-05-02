import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from asd_pipeline.api import run_active_speaker_detection
from asd_pipeline.exceptions import ASDInputError
from asd_pipeline.models import ActiveSpeakerResult


class PublicApiTests(unittest.TestCase):
    def test_run_active_speaker_detection_validates_missing_video(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ASDInputError):
                run_active_speaker_detection(
                    Path(temp_dir) / "missing.mp4",
                    output_dir=Path(temp_dir) / "outputs",
                )

    def test_run_active_speaker_detection_validates_negative_window(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "clip.mp4"
            video_path.write_bytes(b"video")

            with self.assertRaises(ASDInputError):
                run_active_speaker_detection(
                    video_path,
                    output_dir=Path(temp_dir) / "outputs",
                    start_s=-1.0,
                )

            with self.assertRaises(ASDInputError):
                run_active_speaker_detection(
                    video_path,
                    output_dir=Path(temp_dir) / "outputs",
                    duration_s=-1.0,
                )

    def test_run_active_speaker_detection_validates_missing_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "clip.mp4"
            video_path.write_bytes(b"video")

            with self.assertRaises(ASDInputError):
                run_active_speaker_detection(
                    video_path,
                    output_dir=Path(temp_dir) / "outputs",
                    annotations_path=Path(temp_dir) / "missing.json",
                )

    @patch("asd_pipeline.api.run_lrasd_backend")
    def test_run_active_speaker_detection_returns_public_result(self, mock_backend) -> None:
        expected = ActiveSpeakerResult(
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
        mock_backend.return_value = expected

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "clip.mp4"
            video_path.write_bytes(b"video")
            result = run_active_speaker_detection(
                video_path,
                output_dir=Path(temp_dir) / "outputs",
            )

        self.assertIs(result, expected)
        self.assertEqual(result.backend, "lrasd")


if __name__ == "__main__":
    unittest.main()
