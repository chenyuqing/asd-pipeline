import unittest

from asd_pipeline.config import PrototypeConfig
from asd_pipeline.models import BoundingBox, DetectedFace
from asd_pipeline.opencv_runtime import HybridFaceDetector


class _FakeDetector:
    def __init__(self, backend_name: str, responses):
        self.backend_name = backend_name
        self.runtime_metadata = {}
        self._responses = list(responses)
        self.calls = 0
        self.closed = False

    def detect(self, bgr_frame, gray_frame):
        del bgr_frame
        del gray_frame
        response = self._responses[self.calls]
        self.calls += 1
        if isinstance(response, Exception):
            raise response
        return response

    def close(self) -> None:
        self.closed = True


class HybridFaceDetectorTests(unittest.TestCase):
    def test_hybrid_uses_primary_results_when_available(self) -> None:
        primary_detection = DetectedFace(BoundingBox(1, 2, 3, 4), confidence=0.9)
        primary = _FakeDetector("mediapipe", [[primary_detection]])
        fallback = _FakeDetector("opencv-cascade", [[]])
        detector = HybridFaceDetector(
            PrototypeConfig(),
            primary_detector=primary,
            fallback_detector=fallback,
        )

        detections = detector.detect(object(), object())

        self.assertEqual(detections, [primary_detection])
        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 0)
        self.assertEqual(detector.runtime_metadata["hybrid_primary_frames"], 1)
        self.assertEqual(detector.runtime_metadata["hybrid_primary_nonempty_frames"], 1)
        self.assertEqual(detector.runtime_metadata["hybrid_fallback_frames"], 0)

    def test_hybrid_falls_back_when_primary_returns_no_detections(self) -> None:
        fallback_detection = DetectedFace(BoundingBox(5, 6, 7, 8), confidence=0.7)
        primary = _FakeDetector("mediapipe", [[]])
        fallback = _FakeDetector("opencv-cascade", [[fallback_detection]])
        detector = HybridFaceDetector(
            PrototypeConfig(),
            primary_detector=primary,
            fallback_detector=fallback,
        )

        detections = detector.detect(object(), object())

        self.assertEqual(detections, [fallback_detection])
        self.assertEqual(primary.calls, 1)
        self.assertEqual(fallback.calls, 1)
        self.assertEqual(detector.runtime_metadata["hybrid_fallback_frames"], 1)
        self.assertEqual(detector.runtime_metadata["hybrid_fallback_due_to_error_frames"], 0)

    def test_hybrid_falls_back_when_primary_raises_runtime_error(self) -> None:
        primary = _FakeDetector("mediapipe", [RuntimeError("boom")])
        fallback_detection = DetectedFace(BoundingBox(9, 10, 11, 12), confidence=0.8)
        fallback = _FakeDetector("opencv-cascade", [[fallback_detection]])
        detector = HybridFaceDetector(
            PrototypeConfig(),
            primary_detector=primary,
            fallback_detector=fallback,
        )

        detections = detector.detect(object(), object())

        self.assertEqual(detections, [fallback_detection])
        self.assertEqual(detector.runtime_metadata["hybrid_fallback_frames"], 1)
        self.assertEqual(detector.runtime_metadata["hybrid_fallback_due_to_error_frames"], 1)
        self.assertEqual(detector.runtime_metadata["hybrid_last_fallback_error"], "boom")


if __name__ == "__main__":
    unittest.main()
