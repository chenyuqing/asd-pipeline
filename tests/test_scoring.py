import unittest

from asd_pipeline.scoring import apply_audio_gain, relative_competition_scores, visual_context_score


class ScoringTests(unittest.TestCase):
    def test_relative_competition_scores_sum_to_one(self) -> None:
        scores = relative_competition_scores([0.2, 0.3, 0.5])

        self.assertAlmostEqual(sum(scores), 1.0)
        self.assertGreater(scores[2], scores[1])
        self.assertGreater(scores[1], scores[0])

    def test_visual_context_score_rewards_track_score_and_frame_competition(self) -> None:
        stronger = visual_context_score(visual_track_score=0.8, relative_competition_score=0.7)
        weaker = visual_context_score(visual_track_score=0.3, relative_competition_score=0.2)

        self.assertGreater(stronger, weaker)

    def test_apply_audio_gain_scales_but_does_not_zero_out_high_visual_score(self) -> None:
        boosted = apply_audio_gain(base_score=0.6, audio_score_normalized=1.0)
        suppressed = apply_audio_gain(base_score=0.6, audio_score_normalized=0.0)

        self.assertGreater(boosted, suppressed)
        self.assertGreater(suppressed, 0.0)


if __name__ == "__main__":
    unittest.main()
