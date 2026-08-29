import unittest

from asd_pipeline.models import BoundingBox
from asd_pipeline.speaker_crop_cli import build_parser
from asd_pipeline.speaker_crop import (
    adaptive_stabilization_params,
    apply_deadzone,
    build_crop_window,
    calculate_vertical_crop_size,
    choose_target_center,
    limit_center_delta,
    median_center,
    should_hard_switch_track,
    smooth_center,
)


class SpeakerCropTests(unittest.TestCase):
    """覆盖竖屏裁剪的核心几何逻辑。"""

    def test_calculate_vertical_crop_size_keeps_target_ratio(self) -> None:
        crop_width, crop_height = calculate_vertical_crop_size(
            frame_width=1920,
            frame_height=1080,
            out_width=1080,
            out_height=1920,
        )

        self.assertEqual(crop_height, 1080)
        self.assertEqual(crop_width, 608)

    def test_choose_target_center_uses_bbox_when_available(self) -> None:
        center = choose_target_center(
            bbox=BoundingBox(x=100, y=200, width=80, height=40),
            last_center=(320.0, 240.0),
            frame_width=1280,
            frame_height=720,
        )
        self.assertEqual(center, (140.0, 220.0))

    def test_choose_target_center_falls_back_to_last_center(self) -> None:
        center = choose_target_center(
            bbox=None,
            last_center=(300.0, 250.0),
            frame_width=1280,
            frame_height=720,
        )
        self.assertEqual(center, (300.0, 250.0))

    def test_smooth_center_applies_ema(self) -> None:
        smoothed = smooth_center(
            previous_center=(100.0, 100.0),
            target_center=(200.0, 300.0),
            alpha=0.25,
        )
        self.assertEqual(smoothed, (125.0, 150.0))

    def test_build_crop_window_clamps_to_frame_bounds(self) -> None:
        window = build_crop_window(
            frame_width=1920,
            frame_height=1080,
            center_x=50.0,
            center_y=60.0,
            crop_width=608,
            crop_height=1080,
        )
        self.assertEqual(window.x, 0)
        self.assertEqual(window.y, 0)
        self.assertEqual(window.width, 608)
        self.assertEqual(window.height, 1080)

    def test_apply_deadzone_holds_small_motion(self) -> None:
        stabilized = apply_deadzone(
            previous_center=(100.0, 100.0),
            target_center=(103.0, 108.0),
            deadzone_x_px=5.0,
            deadzone_y_px=10.0,
        )
        self.assertEqual(stabilized, (100.0, 100.0))

    def test_limit_center_delta_caps_per_frame_motion(self) -> None:
        limited = limit_center_delta(
            previous_center=(0.0, 0.0),
            target_center=(30.0, 40.0),
            max_delta_px=10.0,
        )
        self.assertAlmostEqual(limited[0], 6.0, places=4)
        self.assertAlmostEqual(limited[1], 8.0, places=4)

    def test_should_hard_switch_track_when_speaker_changes(self) -> None:
        self.assertTrue(should_hard_switch_track("track_0001", "track_0002"))
        self.assertFalse(should_hard_switch_track("track_0001", "track_0001"))
        self.assertFalse(should_hard_switch_track(None, "track_0001"))
        self.assertFalse(should_hard_switch_track("track_0001", None))

    def test_median_center_suppresses_outlier(self) -> None:
        center = median_center([(100.0, 100.0), (101.0, 99.0), (500.0, 600.0), (99.0, 100.0), (102.0, 101.0)])
        self.assertEqual(center, (101.0, 100.0))

    def test_adaptive_stabilization_params_stronger_when_face_large(self) -> None:
        alpha_small, dx_small, _, max_small = adaptive_stabilization_params(
            base_alpha=0.2,
            base_deadzone_x_px=20.0,
            base_deadzone_y_px=30.0,
            base_max_delta_px=10.0,
            focus_bbox=BoundingBox(x=0, y=0, width=80, height=120),
            crop_width=600,
            crop_height=1000,
        )
        alpha_large, dx_large, _, max_large = adaptive_stabilization_params(
            base_alpha=0.2,
            base_deadzone_x_px=20.0,
            base_deadzone_y_px=30.0,
            base_max_delta_px=10.0,
            focus_bbox=BoundingBox(x=0, y=0, width=360, height=620),
            crop_width=600,
            crop_height=1000,
        )
        self.assertLess(alpha_large, alpha_small)
        self.assertGreater(dx_large, dx_small)
        self.assertLess(max_large, max_small)

    def test_parser_supports_dry_run_flag(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--video", "/tmp/a.mp4", "--dry-run"])
        self.assertTrue(args.dry_run)


if __name__ == "__main__":
    unittest.main()
