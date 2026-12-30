"""Find where two images overlap, using their map positions.

What: measures the footprint overlap and returns the part of each image that
should be searched for matches.
Why: matching only the shared ground is faster and gives fewer false matches
than comparing whole images. Without a CRS the whole images are searched.
"""

import math

from rasterio.windows import Window

from .errors import NoOverlapError
from .ingest import footprint


def overlap_fraction(image_a, image_b):
    """Shared area divided by the smaller footprint (both on the common grid)."""
    area_a, area_b = footprint(image_a), footprint(image_b)
    return area_a.intersection(area_b).area / min(area_a.area, area_b.area)


def search_window(image, area, margin):
    """Turn a map area into a pixel window of the image, plus a margin."""
    left, bottom, right, top = area.bounds
    x0, y0 = ~image.transform @ (left, top)
    x1, y1 = ~image.transform @ (right, bottom)
    col0, row0 = max(0, math.floor(x0) - margin), max(0, math.floor(y0) - margin)
    col1 = min(image.width, math.ceil(x1) + margin)
    row1 = min(image.height, math.ceil(y1) + margin)
    return Window(col0, row0, col1 - col0, row1 - row0)


def overlap_windows(image_a, image_b, settings):
    """Return the window to search in A, the one in B, and the overlap.

    The overlap is None when it is unknown because a CRS is missing.
    """
    if not (image_a.is_georeferenced and image_b.is_georeferenced):
        return (Window(0, 0, image_a.width, image_a.height),
                Window(0, 0, image_b.width, image_b.height), None)
    overlap = overlap_fraction(image_a, image_b)
    if overlap < settings.min_overlap:
        raise NoOverlapError(
            f"{image_a.path.name} and {image_b.path.name} overlap by {overlap:.1%}, "
            f"but at least {settings.min_overlap:.0%} is needed"
        )
    area = footprint(image_a).intersection(footprint(image_b))
    return (search_window(image_a, area, settings.search_margin),
            search_window(image_b, area, settings.search_margin), overlap)
