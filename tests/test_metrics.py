import unittest

from asd_pipeline.metrics import evaluate_predictions
from asd_pipeline.models import Prediction


class MetricsTests(unittest.TestCase):
    def test_evaluate_predictions_reports_perfect_match(self) -> None:
        predictions = [
            Prediction(frame_index=0, timestamp_s=0.0, active_track_id=None, score=0.0),
            Prediction(frame_index=1, timestamp_s=0.125, active_track_id="track_0001", score=0.9),
            Prediction(frame_index=2, timestamp_s=0.25, active_track_id="track_0001", score=0.8),
            Prediction(frame_index=3, timestamp_s=0.375, active_track_id=None, score=0.0),
        ]
        annotations = {
            "track_0001": [
                {"start_s": 0.125, "end_s": 0.3},
            ]
        }

        metrics = evaluate_predictions(predictions, annotations)

        self.assertEqual(metrics["total_frames"], 4)
        self.assertAlmostEqual(metrics["frame_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["active_f1"], 1.0)
        self.assertAlmostEqual(metrics["speech_f1"], 1.0)
        self.assertAlmostEqual(metrics["active_frame_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
