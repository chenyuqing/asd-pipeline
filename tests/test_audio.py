import unittest

from asd_pipeline.audio import moving_average, rms_for_timestamps


class AudioTests(unittest.TestCase):
    def test_rms_for_timestamps_highlights_energy_bursts(self) -> None:
        samples = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        scores = rms_for_timestamps(
            samples=samples,
            sample_rate=4,
            timestamps_s=[0.0, 0.5, 0.75, 1.5],
            window_ms=500,
        )

        self.assertEqual(len(scores), 4)
        self.assertAlmostEqual(scores[0], 0.0)
        self.assertGreater(scores[1], 0.0)
        self.assertGreater(scores[2], scores[1] - 0.01)
        self.assertAlmostEqual(scores[3], 0.0)

    def test_moving_average_smooths_neighbors(self) -> None:
        self.assertEqual(moving_average([0.0, 1.0, 0.0], radius=1), [0.5, 1.0 / 3.0, 0.5])


if __name__ == "__main__":
    unittest.main()
