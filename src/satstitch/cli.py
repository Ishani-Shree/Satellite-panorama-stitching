"""Command line entry point.

What: "satstitch inspect" checks the input images and saves previews.
Why argparse: it is part of Python and writes the help text itself.
"""

import argparse
import sys

from .config import load_config
from .errors import StitchError
from .pipeline import run_ingest


def build_parser():
    parser = argparse.ArgumentParser(prog="satstitch", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="check images and save previews")
    inspect.add_argument("images", nargs="+", help="2 to 20 image files")
    inspect.add_argument("--config", default="configs/default.yaml")
    inspect.add_argument("--output", default="outputs/inspect")
    return parser


def main(arguments=None):
    args = build_parser().parse_args(arguments)
    try:
        config = load_config(args.config)
        images = run_ingest(args.images, args.output, config)
    except StitchError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for image in images:
        crs = image.crs.to_string() if image.is_georeferenced else "NOT GEOREFERENCED"
        print(f"{image.path.name}: {image.width} x {image.height}, {image.dtype}, {crs}")
    print(f"Previews and report saved in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
