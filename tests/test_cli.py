import unittest

from asd_pipeline.cli import build_parser


class CliTests(unittest.TestCase):
    def test_cli_accepts_annotations_output_dir_and_window_args(self) -> None:
        parser = build_parser()

        args = parser.parse_args([
            "input.mp4",
            "-o",
            "outputs/test-run",
            "--annotations",
            "anno.json",
            "--start",
            "199.79",
            "--duration",
            "55.0",
            "--face-det-scale",
            "0.35",
            "--face-det-stride",
            "1",
            "--detector-backend",
            "opencv-cascade",
        ])

        self.assertEqual(args.output_dir, "outputs/test-run")
        self.assertEqual(args.annotations, "anno.json")
        self.assertEqual(args.start, 199.79)
        self.assertEqual(args.duration, 55.0)
        self.assertEqual(args.face_det_scale, 0.35)
        self.assertEqual(args.face_det_stride, 1)
        self.assertEqual(args.detector_backend, "opencv-cascade")


if __name__ == "__main__":
    unittest.main()
