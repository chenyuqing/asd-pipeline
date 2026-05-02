import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from asd_pipeline.exceptions import ASDArtifactParseError, ASDBackendExecutionError, ASDDependencyError
from asd_pipeline.lrasd_runtime import _bbox_from_lrasd, _smooth_scores


class LRASDRuntimeTests(unittest.TestCase):
    def test_bbox_from_lrasd_converts_xyxy_to_xywh(self) -> None:
        bbox = _bbox_from_lrasd([10.2, 20.4, 35.8, 61.1])

        self.assertEqual(bbox.x, 10)
        self.assertEqual(bbox.y, 20)
        self.assertEqual(bbox.width, 26)
        self.assertEqual(bbox.height, 41)

    def test_smooth_scores_uses_local_window(self) -> None:
        smoothed = _smooth_scores([0.0, 1.0, 2.0, 3.0, 4.0])

        self.assertEqual(smoothed[0], 1.0)
        self.assertEqual(smoothed[2], 2.0)
        self.assertEqual(smoothed[-1], 3.0)

    def test_convert_outputs_raises_typed_error_when_required_artifacts_are_missing(self) -> None:
        from asd_pipeline.lrasd_runtime import _convert_lrasd_outputs

        with TemporaryDirectory() as temp_dir:
            with self.assertRaises(ASDArtifactParseError):
                _convert_lrasd_outputs(Path(temp_dir))

    @patch("asd_pipeline.lrasd_runtime.subprocess.run")
    def test_run_lrasd_demo_raises_typed_backend_error(self, mock_run) -> None:
        from asd_pipeline.lrasd_runtime import _run_lrasd_demo

        mock_run.return_value.returncode = 2
        mock_run.return_value.stdout = "demo stdout"
        mock_run.return_value.stderr = "demo stderr"

        with TemporaryDirectory() as temp_dir:
            with self.assertRaises(ASDBackendExecutionError) as context:
                _run_lrasd_demo(
                    video_name="demo",
                    video_folder=Path(temp_dir),
                    output_dir=Path(temp_dir) / "outputs",
                )

        self.assertEqual(context.exception.returncode, 2)
        self.assertEqual(context.exception.stderr, "demo stderr")

    @patch("asd_pipeline.lrasd_runtime.subprocess.run", side_effect=FileNotFoundError("ffmpeg"))
    def test_ensure_playable_mp4_raises_dependency_error_when_ffmpeg_is_missing(self, _mock_run) -> None:
        from asd_pipeline.lrasd_runtime import _ensure_playable_mp4

        with TemporaryDirectory() as temp_dir:
            avi_dir = Path(temp_dir) / "pyavi"
            avi_dir.mkdir(parents=True)
            (avi_dir / "video_out.avi").write_bytes(b"avi")
            with self.assertRaises(ASDDependencyError):
                _ensure_playable_mp4(Path(temp_dir))


if __name__ == "__main__":
    unittest.main()
