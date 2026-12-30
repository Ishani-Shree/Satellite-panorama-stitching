"""Prepare images for matching: common grid and a grayscale matching copy.

What:
- to_common_grid gives all georeferenced images one CRS and one pixel size.
- matching_copy makes an 8-bit gray image with strong local contrast.
Why CLAHE: it raises contrast in each small square separately, so features are
also found in dark or hazy areas. The clip limit stops it boosting noise.

Every result is a new array or a new file; the original pixels never change.
"""

import math
from dataclasses import replace

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as transform_points

from .export import write_geotiff
from .ingest import footprint, iter_windows, open_image
from .stretch import percentile_stretch

# When reprojecting, check the image outline every this many pixels.
EDGE_STEP = 100


def to_gray(rgb):
    """Brightness as people see it (ITU-R BT.601 weights for R, G, B)."""
    red, green, blue = rgb.astype(np.float32)
    return 0.299 * red + 0.587 * green + 0.114 * blue


def matching_copy(rgb, valid, config):
    """Return the 8-bit gray copy used only for finding matches."""
    gray = percentile_stretch(to_gray(rgb)[None], valid, config.stretch)[0]
    tile = config.preprocess.clahe_tile_pixels
    # CLAHE wants the number of tiles, so work it out from the tile size.
    grid = (max(1, round(gray.shape[1] / tile)), max(1, round(gray.shape[0] / tile)))
    clahe = cv2.createCLAHE(clipLimit=config.preprocess.clahe_clip_limit, tileGridSize=grid)
    return clahe.apply(gray)


def is_north_up(transform):
    """True if rows run exactly east-west, with no rotation or skew."""
    return transform.b == 0 and transform.d == 0


def pixel_size(transform):
    """Width and height of a pixel in map units, also for rotated images."""
    return math.hypot(transform.a, transform.d), math.hypot(transform.b, transform.e)


def to_common_grid(images, output_dir, config):
    """Give every georeferenced image the CRS and pixel size of the first one.

    An image already on that grid is returned as it is, because resampling
    always blurs a little. The others are saved as new files in output_dir.
    Images without a CRS cannot be reprojected and are also returned as is.
    """
    first = next((image for image in images if image.is_georeferenced), None)
    if first is None:
        return images
    size = pixel_size(first.transform)
    result = []
    for number, image in enumerate(images):
        same_grid = (
            not image.is_georeferenced
            or (image.crs == first.crs and is_north_up(image.transform)
                and np.allclose(pixel_size(image.transform), size, rtol=1e-6))
        )
        if not same_grid:
            path = output_dir / f"{number:02d}_{image.path.stem}.tif"
            image = reproject_image(image, path, first.crs, size, config)
        result.append(image)
    return result


def reproject_image(image, path, crs, size, config):
    """Save a reprojected copy, one window at a time, and open it."""
    # Bounds of the image in the new CRS. Points along the edges are used, not
    # only the corners, because straight edges can become curved.
    outline = footprint(image).segmentize(max(pixel_size(image.transform)) * EDGE_STEP)
    xs, ys = transform_points(image.crs, crs, *outline.exterior.xy)
    left, top = min(xs), max(ys)
    width = math.ceil((max(xs) - left) / size[0])
    height = math.ceil((top - min(ys)) / size[1])
    transform = from_origin(left, top, *size)

    options = {"crs": crs, "transform": transform, "width": width, "height": height,
               "resampling": Resampling.cubic}
    if image.nodata is None:
        options["add_alpha"] = True   # marks the empty corners after rotation
    else:
        options.update(src_nodata=image.nodata, nodata=image.nodata)
    with rasterio.open(image.path) as src, WarpedVRT(src, **options) as vrt:
        blocks = (
            (window, vrt.read(list(image.bands), window=window),
             vrt.dataset_mask(window=window) > 0)
            for window in iter_windows(width, height, config.export.block_size)
        )
        write_geotiff(path, width, height, image.dtype, crs, transform, blocks, config.export)
    return open_image(path, replace(config.ingest, bands=[1, 2, 3]))
