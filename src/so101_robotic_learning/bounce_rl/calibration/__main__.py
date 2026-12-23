"""Run image-based extrinsic calibration against a simulated checkerboard."""
import argparse
import json
from pathlib import Path

from .camera import BoardSpec, BoardPose, CameraIntrinsics
from .simulation import DEFAULT_XML, DEFAULT_CAMERAS, run_simulation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--xml", type=Path, default=DEFAULT_XML)
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--columns", type=int, default=7, help="Number of internal corners across")
    parser.add_argument("--rows", type=int, default=5, help="Number of internal corners down")
    parser.add_argument("--square-size", type=float, default=.03, help="Square edge length in meters")
    parser.add_argument("--poses", type=Path, help="JSON list of known board center_m and angles_xyz_deg")
    parser.add_argument("--intrinsics", type=Path, help="JSON camera names -> matrix, width, height, distortion")
    args = parser.parse_args(argv)
    board = BoardSpec(args.columns, args.rows, args.square_size)
    poses = None
    if args.poses:
        values = json.loads(args.poses.read_text(encoding="utf-8"))
        poses = [BoardPose.from_center(board, row["center_m"], row["angles_xyz_deg"]) for row in values]
    optics = None
    if args.intrinsics:
        values = json.loads(args.intrinsics.read_text(encoding="utf-8"))
        optics = {name: CameraIntrinsics(**settings) for name, settings in values.items()}
    run_simulation(args.output, args.xml, args.cameras, board, args.width, args.height, poses, optics)


if __name__ == "__main__":
    main()
