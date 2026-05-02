import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from asd_pipeline.exceptions import ASDArtifactParseError, ASDBackendExecutionError, ASDDependencyError
from asd_pipeline.lrasd_pipeline import LRASDPipelineResult
from asd_pipeline.lrasd_runtime import _bbox_from_lrasd, _smooth_scores
from asd_pipeline.models import ArtifactPaths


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

    @patch("asd_pipeline.lrasd_runtime.subprocess.run", side_effect=FileNotFoundError("ffmpeg"))
    def test_ensure_playable_mp4_raises_dependency_error_when_ffmpeg_is_missing(self, _mock_run) -> None:
        from asd_pipeline.lrasd_runtime import _ensure_playable_mp4

        with TemporaryDirectory() as temp_dir:
            avi_dir = Path(temp_dir) / "pyavi"
            avi_dir.mkdir(parents=True)
            (avi_dir / "video_out.avi").write_bytes(b"avi")
            with self.assertRaises(ASDDependencyError):
                _ensure_playable_mp4(Path(temp_dir))

    @patch("asd_pipeline.lrasd_runtime.run_lrasd_pipeline")
    def test_run_lrasd_pipeline_backend_maps_pipeline_backend_errors(self, mock_run_pipeline) -> None:
        from asd_pipeline.lrasd_runtime import run_lrasd_pipeline_backend

        mock_run_pipeline.side_effect = ASDBackendExecutionError(
            "stage failed",
            backend="lrasd",
            output_dir=Path("/tmp/outputs"),
            command=["python"],
            returncode=2,
            stderr="stage failed",
        )
        with TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "clip.mp4"
            video_path.write_bytes(b"video")
            with self.assertRaises(ASDBackendExecutionError):
                run_lrasd_pipeline_backend(
                    video_path=video_path,
                    output_dir=Path(temp_dir) / "outputs",
                    from_stage="extract_video",
                    to_stage="extract_video",
                )

    @patch("asd_pipeline.lrasd_runtime.run_lrasd_pipeline")
    @patch("asd_pipeline.lrasd_runtime._build_public_result")
    def test_run_lrasd_pipeline_backend_builds_structured_result_after_score_stage(self, mock_build_result, mock_run_pipeline) -> None:
        from asd_pipeline.lrasd_runtime import run_lrasd_pipeline_backend
        from asd_pipeline.models import ActiveSpeakerResult

        mock_run_pipeline.return_value = LRASDPipelineResult(
            completed_stages=["score_asd"],
            skipped_stages=[],
            result=None,
            artifacts=ArtifactPaths(output_dir=Path("/tmp/outputs")),
        )
        mock_build_result.return_value = ActiveSpeakerResult(
            backend="lrasd",
            config={"sample_fps": 8.0},
            runtime={"asd_backend_resolved": "lrasd"},
            timeline=[],
            tracks=[],
            frame_scores=[],
            predictions=[],
            metrics=None,
            artifacts=ArtifactPaths(output_dir=Path("/tmp/outputs")),
        )
        with TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "clip.mp4"
            video_path.write_bytes(b"video")
            result = run_lrasd_pipeline_backend(
                video_path=video_path,
                output_dir=Path(temp_dir) / "outputs",
                to_stage="score_asd",
            )

        self.assertIsNotNone(result.result)
        mock_build_result.assert_called_once()


if __name__ == "__main__":
    unittest.main()
