import unittest
from pathlib import Path
from unittest.mock import patch

from asd_pipeline.exceptions import ASDInputError
from asd_pipeline.focus import FocusPrediction, FocusResult
from asd_pipeline.lrasd_pipeline import LRASDPipelineResult
from asd_pipeline.models import ActiveSpeakerResult, ArtifactPaths
try:
    from fastapi.testclient import TestClient
    from asd_pipeline.web_api import create_app
    FASTAPI_AVAILABLE = True
except (ModuleNotFoundError, RuntimeError):
    FASTAPI_AVAILABLE = False


@unittest.skipUnless(FASTAPI_AVAILABLE, "fastapi extra is not installed")
class WebApiTests(unittest.TestCase):
    """覆盖 HTTP API 服务层的参数映射与异常映射。"""

    def setUp(self) -> None:
        self.client = TestClient(create_app())

    def test_health_returns_ok(self) -> None:
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "service": "asd-pipeline",
                "version": "0.2.0",
            },
        )

    @patch("asd_pipeline.web_api.run_active_speaker_detection")
    def test_run_maps_request_to_public_api(self, mock_run) -> None:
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

        response = self.client.post(
            "/run",
            json={
                "video_path": "/tmp/input.mp4",
                "output_dir": "/tmp/output",
                "start_s": 1.5,
                "duration_s": 12.0,
                "face_det_scale": 0.33,
                "face_det_stride": 2,
                "detector_backend": "s3fd",
                "annotations_path": "/tmp/annotations.json",
            },
        )

        self.assertEqual(response.status_code, 200)
        mock_run.assert_called_once_with(
            video_path="/tmp/input.mp4",
            output_dir="/tmp/output",
            start_s=1.5,
            duration_s=12.0,
            face_det_scale=0.33,
            face_det_stride=2,
            detector_backend="s3fd",
            annotations_path="/tmp/annotations.json",
        )

    @patch("asd_pipeline.web_api.render_focus_overlay")
    @patch("asd_pipeline.web_api.write_focus_predictions")
    @patch("asd_pipeline.web_api.build_focus_predictions")
    @patch("asd_pipeline.web_api.run_active_speaker_detection")
    def test_run_tracked_maps_request_and_returns_focus_paths(
        self,
        mock_run,
        mock_build_focus,
        mock_write_focus,
        mock_render_focus,
    ) -> None:
        result = ActiveSpeakerResult(
            backend="lrasd",
            config={"sample_fps": 25.0},
            runtime={"asd_backend_resolved": "lrasd"},
            timeline=[],
            tracks=[],
            frame_scores=[],
            predictions=[],
            metrics=None,
            artifacts=ArtifactPaths(output_dir=Path("/tmp/output")),
        )
        focus_result = FocusResult(
            hold_s=1.0,
            hold_frames=25,
            active_frames=10,
            focused_frames=14,
            predictions=[
                FocusPrediction(
                    frame_index=0,
                    timestamp_s=0.0,
                    focus_track_id=None,
                    source=None,
                    score=0.0,
                    bbox=None,
                    held_for_frames=0,
                    switch_candidate_track_id=None,
                    switch_candidate_streak=0,
                )
            ],
        )
        mock_run.return_value = result
        mock_build_focus.return_value = focus_result
        mock_write_focus.return_value = Path("/tmp/output/focus_predictions.json")
        mock_render_focus.return_value = Path("/tmp/output/focus_overlay.mp4")

        response = self.client.post(
            "/run-tracked",
            json={
                "video_path": "/tmp/input.mp4",
                "output_dir": "/tmp/output",
                "start_s": 120.0,
                "duration_s": 60.0,
                "focus_hold_s": 1.0,
            },
        )

        self.assertEqual(response.status_code, 200)
        mock_run.assert_called_once_with(
            video_path="/tmp/input.mp4",
            output_dir="/tmp/output",
            start_s=120.0,
            duration_s=60.0,
            face_det_scale=None,
            face_det_stride=None,
            detector_backend=None,
            annotations_path=None,
        )
        mock_build_focus.assert_called_once_with(result=result, hold_s=1.0)
        mock_write_focus.assert_called_once_with(
            output_dir=Path("/tmp/output"),
            focus_result=focus_result,
        )
        mock_render_focus.assert_called_once_with(
            output_dir=Path("/tmp/output"),
            focus_result=focus_result,
        )
        self.assertEqual(
            response.json()["focus"],
            {
                "hold_s": 1.0,
                "active_frames": 10,
                "focused_frames": 14,
                "focus_predictions_path": "/tmp/output/focus_predictions.json",
                "focus_overlay_path": "/tmp/output/focus_overlay.mp4",
            },
        )

    @patch("asd_pipeline.web_api.render_focus_overlay")
    @patch("asd_pipeline.web_api.write_focus_predictions")
    @patch("asd_pipeline.web_api.build_focus_predictions")
    @patch("asd_pipeline.web_api.run_active_speaker_detection")
    def test_run_tracked_defaults_focus_hold_s(
        self,
        mock_run,
        mock_build_focus,
        mock_write_focus,
        mock_render_focus,
    ) -> None:
        result = ActiveSpeakerResult(
            backend="lrasd",
            config={},
            runtime={},
            timeline=[],
            tracks=[],
            frame_scores=[],
            predictions=[],
            metrics=None,
            artifacts=ArtifactPaths(output_dir=Path("/tmp/output")),
        )
        focus_result = FocusResult(
            hold_s=0.8,
            hold_frames=20,
            active_frames=0,
            focused_frames=0,
            predictions=[],
        )
        mock_run.return_value = result
        mock_build_focus.return_value = focus_result
        mock_write_focus.return_value = Path("/tmp/output/focus_predictions.json")
        mock_render_focus.return_value = Path("/tmp/output/focus_overlay.mp4")

        response = self.client.post(
            "/run-tracked",
            json={
                "video_path": "/tmp/input.mp4",
                "output_dir": "/tmp/output",
            },
        )

        self.assertEqual(response.status_code, 200)
        mock_build_focus.assert_called_once_with(result=result, hold_s=0.8)

    @patch("asd_pipeline.web_api.run_active_speaker_detection_pipeline")
    def test_run_pipeline_maps_request_to_public_api(self, mock_run_pipeline) -> None:
        mock_run_pipeline.return_value = LRASDPipelineResult(
            completed_stages=["extract_video"],
            skipped_stages=["extract_audio"],
            result=None,
            artifacts=ArtifactPaths(output_dir=Path("/tmp/output")),
        )

        response = self.client.post(
            "/run-pipeline",
            json={
                "video_path": "/tmp/input.mp4",
                "output_dir": "/tmp/output",
                "from_stage": "extract_video",
                "to_stage": "extract_audio",
                "reuse_existing_artifacts": True,
                "force_rerun_stages": ["extract_audio"],
            },
        )

        self.assertEqual(response.status_code, 200)
        mock_run_pipeline.assert_called_once_with(
            video_path="/tmp/input.mp4",
            output_dir="/tmp/output",
            start_s=0.0,
            duration_s=0.0,
            face_det_scale=None,
            face_det_stride=None,
            detector_backend=None,
            annotations_path=None,
            from_stage="extract_video",
            to_stage="extract_audio",
            reuse_existing_artifacts=True,
            force_rerun_stages=["extract_audio"],
        )

    @patch("asd_pipeline.web_api.run_active_speaker_detection")
    def test_run_maps_input_error_to_400(self, mock_run) -> None:
        mock_run.side_effect = ASDInputError("bad input")

        response = self.client.post(
            "/run",
            json={
                "video_path": "/tmp/input.mp4",
                "output_dir": "/tmp/output",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["type"], "ASDInputError")


if __name__ == "__main__":
    unittest.main()
