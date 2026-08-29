import unittest

from asd_pipeline.focus import build_focus_predictions
from asd_pipeline.models import (
    ActiveSpeakerResult,
    BoundingBox,
    CandidateScore,
    FrameScore,
    FrameStamp,
    Prediction,
)


class FocusPostProcessingTests(unittest.TestCase):
    """覆盖带停顿保持和延迟切换的 tracked speaker 规则。"""

    def test_active_speaker_uses_active_track(self) -> None:
        result = _result(
            predictions=[_prediction(0, "track_0001", 0.9)],
            frame_scores=[_frame_score(0, [_candidate("track_0001", 10, 10, 20, 20, 0.9)])],
        )

        focus = build_focus_predictions(result, hold_s=0.8)

        self.assertEqual(focus.active_frames, 1)
        self.assertEqual(focus.focused_frames, 1)
        self.assertEqual(focus.predictions[0].focus_track_id, "track_0001")
        self.assertEqual(focus.predictions[0].source, "active")
        self.assertEqual(focus.predictions[0].bbox, BoundingBox(10, 10, 20, 20))

    def test_same_speaker_short_pause_stays_tracked_as_hold(self) -> None:
        result = _result(
            predictions=[
                _prediction(0, "track_0001", 0.8),
                _prediction(1, "track_0002", 0.2),
                _prediction(2, "track_0002", 0.25),
            ],
            frame_scores=[
                _frame_score(0, [_candidate("track_0001", 10, 10, 20, 20, 0.8)]),
                _frame_score(1, [_candidate("track_0002", 50, 10, 20, 20, 0.2)]),
                _frame_score(2, [_candidate("track_0002", 50, 10, 20, 20, 0.25)]),
            ],
        )

        focus = build_focus_predictions(result, hold_s=0.4, fps=10.0)

        self.assertEqual([item.source for item in focus.predictions], ["active", "hold", "hold"])
        self.assertEqual([item.focus_track_id for item in focus.predictions], ["track_0001"] * 3)
        self.assertEqual(focus.predictions[2].switch_candidate_track_id, "track_0002")
        self.assertEqual(focus.predictions[2].switch_candidate_streak, 2)

    def test_focus_clears_after_hold_window_if_no_recovery_or_promotion(self) -> None:
        result = _result(
            predictions=[
                _prediction(0, "track_0001", 0.8),
                _prediction(1, "track_0002", 0.1),
                _prediction(2, "track_0002", 0.1),
                _prediction(3, "track_0002", 0.1),
            ],
            frame_scores=[
                _frame_score(0, [_candidate("track_0001", 10, 10, 20, 20, 0.8)]),
                _frame_score(1, [_candidate("track_0002", 50, 10, 20, 20, 0.1)]),
                _frame_score(2, [_candidate("track_0002", 50, 10, 20, 20, 0.1)]),
                _frame_score(3, [_candidate("track_0002", 50, 10, 20, 20, 0.1)]),
            ],
        )

        focus = build_focus_predictions(result, hold_s=0.2, fps=10.0)

        self.assertEqual([item.source for item in focus.predictions], ["active", "hold", "hold", None])
        self.assertIsNone(focus.predictions[3].focus_track_id)

    def test_new_speaker_requires_three_strong_frames_to_switch(self) -> None:
        result = _result(
            predictions=[
                _prediction(0, "track_0001", 0.8),
                _prediction(1, "track_0002", 0.8),
                _prediction(2, "track_0002", 0.85),
                _prediction(3, "track_0002", 0.9),
            ],
            frame_scores=[
                _frame_score(0, [_candidate("track_0001", 10, 10, 20, 20, 0.8)]),
                _frame_score(1, [_candidate("track_0002", 50, 10, 20, 20, 0.8)]),
                _frame_score(2, [_candidate("track_0002", 51, 10, 20, 20, 0.85)]),
                _frame_score(3, [_candidate("track_0002", 52, 10, 20, 20, 0.9)]),
            ],
        )

        focus = build_focus_predictions(result, hold_s=0.8)

        self.assertEqual([item.source for item in focus.predictions], ["active", "hold", "hold", "active"])
        self.assertEqual(focus.predictions[3].focus_track_id, "track_0002")

    def test_switch_streak_resets_when_challenger_changes(self) -> None:
        result = _result(
            predictions=[
                _prediction(0, "track_0001", 0.8),
                _prediction(1, "track_0002", 0.8),
                _prediction(2, "track_0003", 0.85),
                _prediction(3, "track_0002", 0.9),
            ],
            frame_scores=[
                _frame_score(0, [_candidate("track_0001", 10, 10, 20, 20, 0.8)]),
                _frame_score(1, [_candidate("track_0002", 50, 10, 20, 20, 0.8)]),
                _frame_score(2, [_candidate("track_0003", 70, 10, 20, 20, 0.85)]),
                _frame_score(3, [_candidate("track_0002", 51, 10, 20, 20, 0.9)]),
            ],
        )

        focus = build_focus_predictions(result, hold_s=0.8)

        self.assertEqual([item.focus_track_id for item in focus.predictions], ["track_0001"] * 4)
        self.assertEqual(focus.predictions[3].switch_candidate_track_id, "track_0002")
        self.assertEqual(focus.predictions[3].switch_candidate_streak, 1)

    def test_small_margin_does_not_switch_when_previous_track_is_still_present(self) -> None:
        result = _result(
            predictions=[
                _prediction(0, "track_0001", 0.8),
                _prediction(1, "track_0002", 0.54),
                _prediction(2, "track_0002", 0.55),
                _prediction(3, "track_0002", 0.56),
            ],
            frame_scores=[
                _frame_score(0, [_candidate("track_0001", 10, 10, 20, 20, 0.8)]),
                _frame_score(
                    1,
                    [
                        _candidate("track_0002", 50, 10, 20, 20, 0.54),
                        _candidate("track_0001", 11, 10, 20, 20, 0.45),
                    ],
                ),
                _frame_score(
                    2,
                    [
                        _candidate("track_0002", 50, 10, 20, 20, 0.55),
                        _candidate("track_0001", 12, 10, 20, 20, 0.44),
                    ],
                ),
                _frame_score(
                    3,
                    [
                        _candidate("track_0002", 50, 10, 20, 20, 0.56),
                        _candidate("track_0001", 13, 10, 20, 20, 0.43),
                    ],
                ),
            ],
        )

        focus = build_focus_predictions(result, hold_s=0.8)

        self.assertEqual([item.focus_track_id for item in focus.predictions], ["track_0001"] * 4)
        self.assertTrue(all(item.source in ("active", "hold") for item in focus.predictions))

    def test_hold_uses_last_known_bbox_when_current_candidate_missing(self) -> None:
        result = _result(
            predictions=[
                _prediction(0, "track_0001", 0.8),
                _prediction(1, "track_0002", 0.3),
            ],
            frame_scores=[
                _frame_score(0, [_candidate("track_0001", 10, 10, 20, 20, 0.8)]),
                _frame_score(1, [_candidate("track_0002", 50, 10, 20, 20, 0.3)]),
            ],
        )

        focus = build_focus_predictions(result, hold_s=0.8)

        self.assertEqual(focus.predictions[1].source, "hold")
        self.assertEqual(focus.predictions[1].bbox, BoundingBox(10, 10, 20, 20))

    def test_empty_candidates_outputs_empty_focus_without_error(self) -> None:
        result = _result(
            predictions=[_prediction(0, None, 0.0), _prediction(1, None, 0.0)],
            frame_scores=[_frame_score(0, []), _frame_score(1, [])],
        )

        focus = build_focus_predictions(result, hold_s=0.8)

        self.assertEqual(focus.active_frames, 0)
        self.assertEqual(focus.focused_frames, 0)
        self.assertEqual([item.focus_track_id for item in focus.predictions], [None, None])

    def test_active_without_candidate_does_not_reuse_other_track_bbox(self) -> None:
        result = _result(
            predictions=[
                _prediction(0, "track_0001", 0.8),
                _prediction(1, "track_0002", 0.9),
            ],
            frame_scores=[
                _frame_score(0, [_candidate("track_0001", 10, 10, 20, 20, 0.8)]),
                _frame_score(1, []),
            ],
        )

        focus = build_focus_predictions(result, hold_s=0.8)

        self.assertEqual(focus.predictions[1].focus_track_id, "track_0002")
        self.assertEqual(focus.predictions[1].source, "active")
        self.assertIsNone(focus.predictions[1].bbox)


def _result(predictions, frame_scores) -> ActiveSpeakerResult:
    timeline = [
        FrameStamp(frame_index=prediction.frame_index, timestamp_s=prediction.timestamp_s)
        for prediction in predictions
    ]
    return ActiveSpeakerResult(
        backend="lrasd",
        config={"sample_fps": 25.0},
        runtime={"asd_backend_resolved": "lrasd"},
        timeline=timeline,
        tracks=[],
        frame_scores=frame_scores,
        predictions=predictions,
        metrics=None,
        artifacts=None,
    )


def _prediction(frame_index: int, active_track_id, score: float) -> Prediction:
    return Prediction(
        frame_index=frame_index,
        timestamp_s=frame_index / 25.0,
        active_track_id=active_track_id,
        score=score,
    )


def _frame_score(frame_index: int, candidates) -> FrameScore:
    winning = candidates[0] if candidates else None
    return FrameScore(
        frame_index=frame_index,
        timestamp_s=frame_index / 25.0,
        candidates=candidates,
        winning_track_id=winning.track_id if winning else None,
        winning_score=winning.fused_score if winning else 0.0,
    )


def _candidate(track_id: str, x: int, y: int, width: int, height: int, score: float) -> CandidateScore:
    return CandidateScore(
        track_id=track_id,
        bbox=BoundingBox(x, y, width, height),
        visual_score=score,
        visual_score_normalized=score,
        audio_score=0.0,
        audio_score_normalized=0.0,
        fused_score=score,
    )


if __name__ == "__main__":
    unittest.main()
