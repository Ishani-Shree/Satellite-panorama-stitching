"""Make image pairs whose true alignment is known exactly.

What: image A is a plain crop of a source scene. Image B is a second view that
overlaps A and has a known shift, rotation, scale and brightness change. The
true A -> B transform is saved next to the images.
Why: real images come without the right answer. With a known transform we can
measure the true error of the stitching, not only how well matches agree.

The source is a real scene (--source) or a generated one. With --source-b,
image B is taken from another date of the same place, so real changes in light
and land are included. The truth is then only as exact as the satellite
provider's own alignment of the two dates.

COORDINATES: transforms act on (x, y) = (column, row), and whole numbers are
pixel CENTRES, as in OpenCV. A GeoTIFF geotransform uses pixel CORNERS.

Run: python -m evaluation.synthetic --source data/sentinel2/pair_sources/delhi_february.tif
"""

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.windows import Window
from scipy.ndimage import gaussian_filter, map_coordinates
from shapely.geometry import Polygon, box

from satstitch.config import load_config, read_yaml
from satstitch.errors import StitchError
from satstitch.export import write_geotiff, write_preview, write_report
from satstitch.ingest import iter_windows, open_image, read_window

# Extra source pixels around image B, needed by cubic interpolation.
MARGIN = 16


def generate_scene(size, seed):
    """Create a repeatable 16-bit scene: smooth land, fields and fine texture."""
    rng = np.random.default_rng(seed)
    scene = np.zeros((3, size, size))
    for blur, strength in [(60, 500), (12, 300), (3, 200), (1, 80)]:
        for band in range(3):
            layer = gaussian_filter(rng.standard_normal((size, size)), blur)
            scene[band] += strength * layer / layer.std()
    for _ in range(size * size // 4000):
        row, col = rng.integers(0, size, 2)
        height, width = rng.integers(6, 40, 2)
        scene[:, row:row + height, col:col + width] += rng.normal(0, 400, (3, 1, 1))
    return np.clip(scene + 2500, 1, 10000).astype(np.uint16)


def true_transform(size, origin_a, params):
    """Return the 3x3 matrix taking pixels of A to pixels of B.

    B -> source is built first: rotate and scale about B's centre, then move to
    B's place in the source. A -> source is a plain move. Combining A -> source
    with the inverse of B -> source gives A -> B.
    """
    centre = (size - 1) / 2
    angle = np.deg2rad(params["rotation"])
    cos, sin = params["scale"] * np.cos(angle), params["scale"] * np.sin(angle)
    # Centre of B in the source: beside A, moved left to create the overlap.
    centre_x = origin_a[0] + (1 - params["overlap"]) * size + centre + params["shift_x"]
    centre_y = origin_a[1] + centre + params["shift_y"]
    b_to_source = np.array([
        [cos, -sin, centre_x - cos * centre + sin * centre],
        [sin, cos, centre_y - sin * centre - cos * centre],
        [0, 0, 1],
    ])
    a_to_source = np.array([[1, 0, origin_a[0]], [0, 1, origin_a[1]], [0, 0, 1]], float)
    return np.linalg.inv(b_to_source) @ a_to_source, b_to_source


def warp_image(source, b_to_source, size):
    """Sample image B from the source image with cubic interpolation.

    SciPy is used instead of cv2.warpAffine because it keeps the exact decimal
    coordinates, so the saved transform really is the true one.
    """
    rows, cols = np.mgrid[0:size, 0:size].astype(float)
    x = b_to_source[0, 0] * cols + b_to_source[0, 1] * rows + b_to_source[0, 2]
    y = b_to_source[1, 0] * cols + b_to_source[1, 1] * rows + b_to_source[1, 2]
    left, top = int(np.floor(x.min())) - MARGIN, int(np.floor(y.min())) - MARGIN
    right, bottom = int(np.ceil(x.max())) + MARGIN, int(np.ceil(y.max())) + MARGIN
    if left < 0 or top < 0 or right > source.width or bottom > source.height:
        raise StitchError(
            f"The source ({source.width} x {source.height}) is too small for this pair; "
            f"columns {left}..{right} and rows {top}..{bottom} are needed"
        )
    rgb, valid = read_window(source, Window(left, top, right - left, bottom - top))
    places = [y - top, x - left]
    warped = np.stack([map_coordinates(band.astype(float), places, order=3) for band in rgb])
    # A pixel is valid only if all the source pixels around it are valid.
    warped_valid = map_coordinates(valid.astype(float), places, order=1) > 0.999
    return warped, warped_valid


def change_brightness(rgb, valid, params, dtype, rng):
    """Apply gain, offset and noise, and return the offset and noise used."""
    mean = rgb[:, valid].mean()
    offset, noise = params["brightness_offset"] * mean, params["noise_std"] * mean
    changed = rgb * params["brightness_gain"] + offset + rng.normal(0, 1, rgb.shape) * noise
    limits = np.iinfo(dtype)
    changed = np.clip(np.round(changed), limits.min, limits.max).astype(dtype)
    return changed, {"offset": offset, "noise_std": noise}


def overlap_fraction(size, b_to_source, origin_a):
    """Overlap area divided by the smaller footprint, in source pixels."""
    edges = np.array([[-0.5, -0.5, 1], [size - 0.5, -0.5, 1],
                      [size - 0.5, size - 0.5, 1], [-0.5, size - 0.5, 1]])
    footprint_b = Polygon((edges @ b_to_source.T)[:, :2])
    x, y = origin_a[0] - 0.5, origin_a[1] - 0.5
    footprint_a = box(x, y, x + size, y + size)
    return footprint_a.intersection(footprint_b).area / min(footprint_a.area, footprint_b.area)


def save_image(path, rgb, valid, crs, transform, config):
    """Write one image of the pair, and its preview."""
    size = rgb.shape[1]
    blocks = (
        (window, rgb[:, *window.toslices()], valid[window.toslices()])
        for window in iter_windows(size, size, config.export.block_size)
    )
    write_geotiff(path, size, size, rgb.dtype, crs, transform, blocks, config.export)
    write_preview(path, path.with_suffix(".png"), config)


def make_pair(source_a, source_b, name, params, settings, output_dir, config):
    """Create one pair and save a.tif, b.tif, previews and pair.json."""
    if (source_a.width, source_a.height, source_a.transform, source_a.crs) != (
        source_b.width, source_b.height, source_b.transform, source_b.crs
    ):
        raise StitchError("The two source images must cover exactly the same pixel grid")
    size, seed = settings["size"], settings["seed"]
    # Centre the pair in the source so that a rotated B still fits inside.
    pair_width = round(size * (2 - params["overlap"]))
    origin_a = ((source_a.width - pair_width) // 2, (source_a.height - size) // 2)
    a_to_b, b_to_source = true_transform(size, origin_a, params)

    rgb_a, valid_a = read_window(source_a, Window(*origin_a, size, size))
    warped, valid_b = warp_image(source_b, b_to_source, size)
    rng = np.random.default_rng(seed)
    rgb_b, changes = change_brightness(warped, valid_b, params, source_a.dtype, rng)

    # "nominal": B says it is an ordinary crop beside A, so its map position is
    # wrong by the known warp, much like a satellite with a pointing error.
    crs_b, transform_b = None, Affine.identity()
    if settings["b_georeference"] == "nominal":
        crs_b = source_a.crs
        column = origin_a[0] + round((1 - params["overlap"]) * size)
        transform_b = source_a.transform @ Affine.translation(column, origin_a[1])
    transform_a = source_a.transform @ Affine.translation(*origin_a)

    folder = Path(output_dir) / name
    save_image(folder / "a.tif", rgb_a, valid_a, source_a.crs, transform_a, config)
    save_image(folder / "b.tif", rgb_b, valid_b, crs_b, transform_b, config)
    truth = {
        "a_to_b": a_to_b,
        "convention": "3x3 matrix on (x, y, 1); whole numbers are pixel centres",
        "overlap": overlap_fraction(size, b_to_source, origin_a),
        "parameters": params, "brightness_in_pixel_values": changes, "seed": seed,
        "source_a": source_a.path.name, "source_b": source_b.path.name,
        "different_dates": source_a.path != source_b.path,
    }
    write_report(folder / "pair.json", truth)
    return truth


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", help="source image; a scene is generated if omitted")
    parser.add_argument("--source-b", help="same place on another date, used for image B")
    parser.add_argument("--settings", default="configs/synthetic.yaml")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="data/synthetic")
    args = parser.parse_args()
    if args.source_b and not args.source:
        parser.error("--source-b needs --source")

    config, settings = load_config(args.config), read_yaml(args.settings)
    source_path = args.source
    if source_path is None:
        size = 3 * settings["size"]
        source_path = Path(args.output) / "generated_scene.tif"
        save_image(source_path, generate_scene(size, settings["seed"]),
                   np.ones((size, size), bool), rasterio.CRS.from_epsg(32643),
                   Affine(10, 0, 700000, 0, -10, 3200000), config)
    source_a = open_image(source_path, config.ingest)
    source_b = open_image(args.source_b or source_path, config.ingest)
    for name, params in settings["pairs"].items():
        truth = make_pair(source_a, source_b, name, params, settings, args.output, config)
        print(f"{name}: overlap {truth['overlap']:.1%}, saved in {Path(args.output) / name}")


if __name__ == "__main__":
    main()
