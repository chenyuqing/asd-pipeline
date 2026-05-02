import unittest

from asd_pipeline.config import PrototypeConfig
from asd_pipeline.models import BoundingBox, DetectedFace, FrameSample
from asd_pipeline.pipeline import run_samples_prototype


def _base_face() -> list:
    return [[20 for _ in range(8)] for _ in range(8)]


def _moving_face(level: int) -> list:
    face = _base_face()
    for y in range(5, 7):
        for x in range(2, 6):
            face[y][x] = level
    return face


class PipelineTests(unittest.TestCase):
    def test_run_samples_prototype_picks_the_track_with_visual_and_audio_agreement(self) -> None:
        frames = [
            FrameSample(
                frame_index=0,
                timestamp_s=0.0,
                detections=[
                    DetectedFace(BoundingBox(0, 0, 10, 10), _moving_face(20)),
                    DetectedFace(BoundingBox(20, 0, 10, 10), _base_face()),
                ],
            ),
            FrameSample(
                frame_index=1,
                timestamp_s=0.125,
                detections=[
                    DetectedFace(BoundingBox(1, 0, 10, 10), _moving_face(200)),
                    DetectedFace(BoundingBox(21, 0, 10, 10), _base_face()),
                ],
            ),
            FrameSample(
                frame_index=2,
                timestamp_s=0.25,
                detections=[
                    DetectedFace(BoundingBox(2, 0, 10, 10), _moving_face(40)),
                    DetectedFace(BoundingBox(22, 0, 10, 10), _base_face()),
                ],
            ),
            FrameSample(
                frame_index=3,
                timestamp_s=0.375,
                detections=[
                    DetectedFace(BoundingBox(3, 0, 10, 10), _moving_face(20)),
                    DetectedFace(BoundingBox(23, 0, 10, 10), _base_face()),
                ],
            ),
        ]
        audio_scores = [0.0, 1.0, 1.0, 0.0]
        config = PrototypeConfig(
            tracker_min_track_length=2,
            audio_smoothing_radius=0,
            active_threshold=0.5,
            min_audio_gate=0.2,
        )

        artifacts = run_samples_prototype(frames, audio_scores, config=config)

        self.assertEqual([track.track_id for track in artifacts.tracks], ["track_0001", "track_0002"])
        self.assertEqual(
            [prediction.active_track_id for prediction in artifacts.predictions],
            [None, "track_0001", "track_0001", None],
        )
        self.assertGreater(artifacts.frame_scores[1].candidates[0].fused_score, 0.5)


if __name__ == "__main__":
    unittest.main()
