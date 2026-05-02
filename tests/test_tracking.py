import unittest

from asd_pipeline.config import PrototypeConfig
from asd_pipeline.models import BoundingBox, DetectedFace, FrameSample
from asd_pipeline.tracking import build_tracks


def _face() -> list:
    return [[0 for _ in range(8)] for _ in range(8)]


class TrackingTests(unittest.TestCase):
    def test_build_tracks_keeps_ids_stable_across_frames(self) -> None:
        frames = [
            FrameSample(
                frame_index=0,
                timestamp_s=0.0,
                detections=[
                    DetectedFace(BoundingBox(0, 0, 10, 10), _face()),
                    DetectedFace(BoundingBox(30, 0, 10, 10), _face()),
                ],
            ),
            FrameSample(
                frame_index=1,
                timestamp_s=0.125,
                detections=[
                    DetectedFace(BoundingBox(1, 0, 10, 10), _face()),
                    DetectedFace(BoundingBox(31, 0, 10, 10), _face()),
                ],
            ),
            FrameSample(
                frame_index=2,
                timestamp_s=0.25,
                detections=[
                    DetectedFace(BoundingBox(2, 0, 10, 10), _face()),
                    DetectedFace(BoundingBox(32, 0, 10, 10), _face()),
                ],
            ),
        ]

        result = build_tracks(frames, PrototypeConfig(tracker_min_track_length=2))

        self.assertEqual(len(result.tracks), 2)
        self.assertEqual([track.track_id for track in result.tracks], ["track_0001", "track_0002"])
        self.assertEqual([track.length for track in result.tracks], [3, 3])

    def test_build_tracks_handles_consistent_motion_without_iou_overlap(self) -> None:
        frames = [
            FrameSample(
                frame_index=0,
                timestamp_s=0.0,
                detections=[DetectedFace(BoundingBox(0, 0, 10, 10), _face())],
            ),
            FrameSample(
                frame_index=1,
                timestamp_s=0.125,
                detections=[DetectedFace(BoundingBox(10, 0, 10, 10), _face())],
            ),
        ]

        result = build_tracks(frames, PrototypeConfig(tracker_min_track_length=2))

        self.assertEqual(len(result.tracks), 1)
        self.assertEqual(result.tracks[0].track_id, "track_0001")
        self.assertEqual(result.tracks[0].length, 2)


if __name__ == "__main__":
    unittest.main()
