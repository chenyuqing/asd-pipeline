import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from asd_pipeline.lrasd_pipeline import (
    LRASDStage,
    build_pipeline_context,
    is_stage_complete,
    run_lrasd_pipeline,
    select_stages,
)


class LRASDPipelineTests(unittest.TestCase):
    def test_select_stages_returns_expected_window(self) -> None:
        stages = select_stages(from_stage="detect_faces", to_stage="score_asd")

        self.assertEqual(
            stages,
            [
                LRASDStage.DETECT_FACES,
                LRASDStage.TRACK_FACES,
                LRASDStage.CROP_TRACKS,
                LRASDStage.SCORE_ASD,
            ],
        )

    @patch("asd_pipeline.lrasd_pipeline.stage_input_video")
    @patch("asd_pipeline.lrasd_pipeline.run_stage_subprocess")
    def test_run_lrasd_pipeline_skips_existing_stage_outputs(self, mock_run_stage, mock_stage_input) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            video_path = temp_path / "clip.mp4"
            output_dir = temp_path / "outputs"
            pyavi_dir = output_dir / "pyavi"
            video_path.write_bytes(b"video")
            pyavi_dir.mkdir(parents=True)
            (pyavi_dir / "video.avi").write_bytes(b"avi")
            mock_stage_input.return_value = temp_path / "staged.mp4"
            mock_stage_input.return_value.write_bytes(b"video")

            result = run_lrasd_pipeline(
                video_path=video_path,
                output_dir=output_dir,
                from_stage="extract_video",
                to_stage="extract_audio",
                reuse_existing_artifacts=True,
            )

        self.assertEqual(result.skipped_stages, ["extract_video"])
        self.assertEqual(result.completed_stages, ["extract_audio"])
        self.assertEqual(mock_run_stage.call_count, 1)

    @patch("asd_pipeline.lrasd_pipeline.stage_input_video")
    @patch("asd_pipeline.lrasd_pipeline.run_stage_subprocess")
    def test_run_lrasd_pipeline_force_reruns_stage(self, mock_run_stage, mock_stage_input) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            video_path = temp_path / "clip.mp4"
            output_dir = temp_path / "outputs"
            pyavi_dir = output_dir / "pyavi"
            video_path.write_bytes(b"video")
            pyavi_dir.mkdir(parents=True)
            (pyavi_dir / "video.avi").write_bytes(b"avi")
            mock_stage_input.return_value = temp_path / "staged.mp4"
            mock_stage_input.return_value.write_bytes(b"video")

            result = run_lrasd_pipeline(
                video_path=video_path,
                output_dir=output_dir,
                from_stage="extract_video",
                to_stage="extract_video",
                reuse_existing_artifacts=True,
                force_rerun_stages=["extract_video"],
            )

        self.assertEqual(result.skipped_stages, [])
        self.assertEqual(result.completed_stages, ["extract_video"])
        mock_run_stage.assert_called_once()

    @patch("asd_pipeline.lrasd_pipeline.stage_input_video")
    @patch("asd_pipeline.lrasd_pipeline.run_stage_subprocess")
    def test_run_lrasd_pipeline_allows_partial_run_without_structured_result(self, _mock_run_stage, mock_stage_input) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            video_path = temp_path / "clip.mp4"
            output_dir = temp_path / "outputs"
            video_path.write_bytes(b"video")
            mock_stage_input.return_value = temp_path / "staged.mp4"
            mock_stage_input.return_value.write_bytes(b"video")

            result = run_lrasd_pipeline(
                video_path=video_path,
                output_dir=output_dir,
                to_stage="detect_faces",
                reuse_existing_artifacts=False,
            )

        self.assertIsNone(result.result)

    def test_track_faces_completion_depends_on_raw_tracks_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            video_path = temp_path / "clip.mp4"
            output_dir = temp_path / "outputs"
            video_path.write_bytes(b"video")
            context = build_pipeline_context(
                video_path=video_path,
                output_dir=output_dir,
                start_s=0.0,
                duration_s=0.0,
                face_det_scale=None,
                face_det_stride=None,
                detector_backend=None,
                annotations_path=None,
            )
            context.pywork_dir.mkdir(parents=True)
            self.assertFalse(is_stage_complete(context, LRASDStage.TRACK_FACES))
            (context.pywork_dir / "raw_tracks.pckl").write_bytes(b"tracks")
            self.assertTrue(is_stage_complete(context, LRASDStage.TRACK_FACES))


if __name__ == "__main__":
    unittest.main()
