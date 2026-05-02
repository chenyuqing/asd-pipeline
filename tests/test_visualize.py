import json
from pathlib import Path
import tempfile
import unittest

from asd_pipeline.visualize import _build_render_command, default_output_path, load_render_context


class VisualizeTests(unittest.TestCase):
    def test_load_render_context_reads_candidates_and_audio(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            self._write_json(run_dir / "config.json", {"config": {"sample_fps": 6.0}})
            self._write_json(
                run_dir / "frame_scores.json",
                {
                    "frames": [
                        {
                            "frame_index": 3,
                            "timestamp_s": 0.5,
                            "winning_track_id": "track_0002",
                            "winning_score": 0.81,
                            "candidates": [
                                {
                                    "track_id": "track_0002",
                                    "bbox": {"x": 10, "y": 20, "width": 30, "height": 40},
                                    "fused_score": 0.81,
                                },
                                {
                                    "track_id": "track_0001",
                                    "bbox": {"x": 50, "y": 60, "width": 20, "height": 25},
                                    "fused_score": 0.22,
                                },
                            ],
                        }
                    ]
                },
            )
            self._write_json(
                run_dir / "predictions.json",
                {
                    "predictions": [
                        {
                            "frame_index": 3,
                            "timestamp_s": 0.5,
                            "active_track_id": "track_0002",
                            "score": 0.81,
                        }
                    ]
                },
            )
            (run_dir / "audio.wav").write_bytes(b"RIFF")

            context = load_render_context(run_dir)

            self.assertEqual(context.sample_fps, 6.0)
            self.assertEqual(context.audio_path, run_dir / "audio.wav")
            self.assertEqual(context.output_path, run_dir / "validation_overlay.mp4")
            self.assertEqual(context.overlays_by_frame[3].active_track_id, "track_0002")
            self.assertAlmostEqual(context.overlays_by_frame[3].active_score, 0.81)
            self.assertEqual(len(context.overlays_by_frame[3].candidates), 2)
            self.assertEqual(context.overlays_by_frame[3].candidates[0].bbox.width, 30)

    def test_load_render_context_includes_prediction_only_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            self._write_json(run_dir / "config.json", {"config": {"sample_fps": 8.0}})
            self._write_json(run_dir / "frame_scores.json", {"frames": []})
            self._write_json(
                run_dir / "predictions.json",
                {
                    "predictions": [
                        {
                            "frame_index": 9,
                            "timestamp_s": 1.125,
                            "active_track_id": None,
                            "score": 0.0,
                        }
                    ]
                },
            )

            context = load_render_context(run_dir, output_path=run_dir / "custom.mp4")

            self.assertEqual(context.output_path, run_dir / "custom.mp4")
            self.assertIn(9, context.overlays_by_frame)
            self.assertEqual(context.overlays_by_frame[9].candidates, [])
            self.assertIsNone(context.overlays_by_frame[9].active_track_id)
            self.assertIsNone(context.audio_path)

    def test_default_output_path_stays_under_run_dir(self) -> None:
        run_dir = Path("/tmp/example-run")
        self.assertEqual(default_output_path(run_dir), run_dir / "validation_overlay.mp4")

    def test_build_render_command_prefers_h264_yuv420p_with_audio(self) -> None:
        output_path = Path("/tmp/validation_overlay_compat.mp4")
        audio_path = Path("/tmp/audio.wav")

        command = _build_render_command(
            output_path=output_path,
            frame_width=1920,
            frame_height=1080,
            sample_fps=8.0,
            audio_path=audio_path,
        )

        self.assertEqual(command[0], "ffmpeg")
        self.assertIn("rawvideo", command)
        self.assertIn("bgr24", command)
        self.assertIn("1920x1080", command)
        self.assertIn("libx264", command)
        self.assertIn("yuv420p", command)
        self.assertIn("+faststart", command)
        self.assertIn(str(audio_path), command)
        self.assertIn("-shortest", command)
        self.assertEqual(command[-1], str(output_path))

    def test_build_render_command_skips_audio_flags_without_audio(self) -> None:
        command = _build_render_command(
            output_path=Path("/tmp/validation_overlay_compat.mp4"),
            frame_width=1280,
            frame_height=720,
            sample_fps=7.5,
            audio_path=None,
        )

        self.assertIn("libx264", command)
        self.assertIn("yuv420p", command)
        self.assertNotIn("-c:a", command)
        self.assertNotIn("-shortest", command)
        self.assertEqual(command.count("-map"), 1)

    def _write_json(self, path: Path, payload: dict) -> None:
        path.write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
