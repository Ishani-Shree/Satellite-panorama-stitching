"""Command line entry point.

What: "satstitch inspect" checks the input images and saves previews, and
"satstitch stitch" makes a mosaic from two images.
Why argparse: it is part of Python and writes the help text itself.
"""

import argparse
import sys

from .config import load_config
from .errors import StitchError
from .pipeline import run_ingest, stitch_pair


def build_parser():
    parser = argparse.ArgumentParser(prog="satstitch")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in [("inspect", "check images and save previews"),
                       ("stitch", "stitch two overlapping images")]:
        command = commands.add_parser(name, help=text)
        command.add_argument("images", nargs="+", help="image files")
        command.add_argument("--config", default="configs/default.yaml")
        command.add_argument("--output", default=f"outputs/{name}")
    return parser


def print_images(images):
    for image in images:
        crs = image.crs.to_string() if image.is_georeferenced else "NOT GEOREFERENCED"
        print(f"{image.path.name}: {image.width} x {image.height}, {image.dtype}, {crs}")


def print_report(report):
    print(f"Matches: {report['matches']}, inliers: {report['inliers']} "
          f"({report['inlier_ratio']:.0%}), method: {report['robust_method']}")
    print(f"Inlier residual RMSE: {report['inlier_residual_rmse_px']:.3f} px "
          f"(agreement of the matches, not the true error)")
    print(f"Overlap SSIM: {report['overlap_ssim']:.3f}")
    print(f"Runtime: {report['runtime_seconds']['total']:.1f} s")
    if not report["mosaic"]["is_georeferenced"]:
        print("Warning: no input has a CRS, so the mosaic is NOT GEOREFERENCED")
    print(f"Mosaic: {report['mosaic']['file']}")


def main(arguments=None):
    args = build_parser().parse_args(arguments)
    try:
        config = load_config(args.config)
        if args.command == "inspect":
            print_images(run_ingest(args.images, args.output, config))
        else:
            print_report(stitch_pair(args.images, args.output, config))
    except StitchError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"All results saved in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
