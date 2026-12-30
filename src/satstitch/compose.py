"""Build the mosaic from two aligned images (simple version).

What: keeps the reference image A as it is, and fills the rest from B.
Why: with no colour balance or blending yet, any misalignment is easy to see.
Seams, colour balance and blending are added in Phase 4.
Why window by window: for each output tile only the needed part of B is read,
so the mosaic can be larger than memory.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from rasterio.transform import Affine
from rasterio.windows import Window

from .errors import StitchError, TooFewMatchesError
from .fitting import apply_transform
from .ingest import iter_windows, read_window

# Extra source pixels around each tile, needed by cubic interpolation.
MARGIN = 4


@dataclass(frozen=True)
class Canvas:
    """The mosaic grid. Pixel (0, 0) is pixel (left, top) of the reference."""

    left: int
    top: int
    width: int
    height: int


def corner_centres(left, top, width, height):
    """Pixel centres of the four corner pixels of a rectangle."""
    right, bottom = left + width - 1, top + height - 1
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]], float)


def make_canvas(image_a, image_b, b_to_a, settings):
    """Find the smallest grid that holds A and the transformed B.

    The grid is A moved by whole pixels, so A never needs resampling.
    """
    corners_b = corner_centres(0, 0, image_b.width, image_b.height)
    depth = np.column_stack([corners_b, np.ones(4)]) @ b_to_a[2]
    if np.linalg.det(b_to_a[:2, :2]) <= 0 or (depth <= 0).any():
        raise TooFewMatchesError("The fitted transform flips or folds the image, so it is wrong")
    corners = np.vstack([corner_centres(0, 0, image_a.width, image_a.height),
                         apply_transform(b_to_a, corners_b)])
    left, top = (math.floor(v) for v in corners.min(axis=0))
    right, bottom = (math.ceil(v) for v in corners.max(axis=0))
    canvas = Canvas(left, top, right - left + 1, bottom - top + 1)
    if canvas.width * canvas.height > settings.max_canvas_pixels:
        raise StitchError(
            f"The mosaic would be {canvas.width} x {canvas.height} pixels, more than "
            f"compose.max_canvas_pixels allows; the transform is probably wrong"
        )
    return canvas


def canvas_transform(image_a, canvas):
    """Geotransform of the mosaic. Whole-pixel moves need no half-pixel fix."""
    return image_a.transform @ Affine.translation(canvas.left, canvas.top)


def warp_tile(image, image_to_ref, left, top, width, height):
    """Resample one image into a tile given in reference pixels."""
    empty = np.zeros((3, height, width), image.dtype), np.zeros((height, width), bool)
    # Work backwards: find which part of the source this tile needs.
    ref_to_image = np.linalg.inv(image_to_ref)
    corners = apply_transform(ref_to_image, corner_centres(left, top, width, height))
    col0 = max(0, math.floor(corners[:, 0].min()) - MARGIN)
    row0 = max(0, math.floor(corners[:, 1].min()) - MARGIN)
    col1 = min(image.width, math.ceil(corners[:, 0].max()) + MARGIN + 1)
    row1 = min(image.height, math.ceil(corners[:, 1].max()) + MARGIN + 1)
    if col0 >= col1 or row0 >= row1:
        return empty
    rgb, valid = read_window(image, Window(col0, row0, col1 - col0, row1 - row0))

    # tile pixel -> reference pixel -> source pixel -> pixel in the part we read
    tile_to_ref = np.array([[1, 0, left], [0, 1, top], [0, 0, 1]], float)
    image_to_part = np.array([[1, 0, -col0], [0, 1, -row0], [0, 0, 1]], float)
    matrix = image_to_part @ ref_to_image @ tile_to_ref
    size = (width, height)
    warped = cv2.warpPerspective(
        rgb.transpose(1, 2, 0), matrix, size,
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
    ).transpose(2, 0, 1)
    # Cubic interpolation uses neighbours, so drop pixels next to empty ones.
    solid = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    warped_valid = cv2.warpPerspective(
        solid, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) > 0.999
    return warped, warped_valid


def read_reference(image, left, top, width, height):
    """Copy the reference into a tile without resampling; outside is empty."""
    rgb = np.zeros((3, height, width), image.dtype)
    valid = np.zeros((height, width), bool)
    col0, row0 = max(0, left), max(0, top)
    col1, row1 = min(image.width, left + width), min(image.height, top + height)
    if col0 < col1 and row0 < row1:
        place = np.s_[row0 - top:row1 - top, col0 - left:col1 - left]
        rgb[:, *place], valid[place] = read_window(
            image, Window(col0, row0, col1 - col0, row1 - row0))
    return rgb, valid


def mosaic_blocks(image_a, image_b, b_to_a, canvas, block_size):
    """Yield the mosaic tile by tile: A where it has data, otherwise B."""
    for window in iter_windows(canvas.width, canvas.height, block_size):
        tile = (canvas.left + window.col_off, canvas.top + window.row_off,
                window.width, window.height)
        rgb_a, valid_a = read_reference(image_a, *tile)
        rgb_b, valid_b = warp_tile(image_b, b_to_a, *tile)
        rgb = np.where(valid_a, rgb_a, rgb_b)
        rgb[:, ~(valid_a | valid_b)] = 0
        yield window, rgb, valid_a | valid_b
