"""Measure how alike the two aligned images are where they overlap.

What: SSIM (structural similarity) between A and the warped B, from -1 to 1.
Why SSIM: it compares local patterns, not only brightness, so shifted roads
and buildings lower it. It is NOT an alignment error in pixels: real changes
between two dates lower it as well.
"""

import numpy as np
from skimage.metrics import structural_similarity

from .compose import read_reference, warp_tile
from .ingest import iter_windows, read_preview
from .matching.base import shrink_mask
from .preprocess import to_gray

SSIM_WINDOW = 7  # the usual SSIM window size


def overlap_ssim(image_a, image_b, b_to_a, config):
    """Mean SSIM over all pixels that are valid in both images."""
    data_range = brightness_range(image_a, config.stretch, config.export.preview_max_size)
    total, count = 0.0, 0
    for window in iter_windows(image_a.width, image_a.height, config.export.block_size):
        tile = (window.col_off, window.row_off, window.width, window.height)
        if min(window.width, window.height) < SSIM_WINDOW:
            continue
        rgb_b, valid_b = warp_tile(image_b, b_to_a, *tile)
        if not valid_b.any():
            continue
        rgb_a, valid_a = read_reference(image_a, *tile)
        _, similarity = structural_similarity(
            to_gray(rgb_a), to_gray(rgb_b), win_size=SSIM_WINDOW,
            data_range=data_range, full=True)
        # Skip pixels whose SSIM window touches an empty pixel or the tile edge.
        inside = shrink_mask(valid_a & valid_b, SSIM_WINDOW // 2) > 0
        total += similarity[inside].sum()
        count += int(inside.sum())
    return total / count if count else float("nan")


def brightness_range(image, stretch, preview_size):
    """Spread of normal brightness, read from a small copy of the image."""
    rgb, valid = read_preview(image, preview_size)
    low, high = np.percentile(to_gray(rgb)[valid], [stretch.low_percentile, stretch.high_percentile])
    return max(float(high - low), 1.0)
