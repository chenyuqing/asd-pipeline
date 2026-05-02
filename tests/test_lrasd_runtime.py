import unittest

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


if __name__ == "__main__":
    unittest.main()
