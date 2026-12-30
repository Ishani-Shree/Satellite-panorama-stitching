"""Write results: tiled GeoTIFF, PNG preview and JSON report.

What: the GeoTIFF is written one window at a time, so the full mosaic never
has to be in memory.
Why a tiled GeoTIFF: GIS programs can open one part without reading the rest.
Why an internal mask: it marks empty pixels separately from the colours. Using
"0 means empty" would also hide real pixels whose value is 0.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import ColorInterp

from .ingest import open_image, read_preview
from .stretch import percentile_stretch


def write_geotiff(path, width, height, dtype, crs, transform, blocks, settings):
    """Write an RGB GeoTIFF from (window, rgb, valid) blocks.

    Without a CRS the file is saved in pixel coordinates and tagged as not
    georeferenced, so it cannot be mistaken for a real map.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff", "width": width, "height": height, "count": 3,
        "dtype": dtype, "tiled": True, "photometric": "RGB",
        "blockxsize": settings.block_size, "blockysize": settings.block_size,
        "compress": settings.compression, "BIGTIFF": "IF_SAFER",
    }
    if crs is not None:
        profile.update(crs=crs, transform=transform)
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(path, "w", **profile) as dst:
            dst.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
            dst.update_tags(GEOREFERENCED="YES" if crs is not None else "NO")
            for window, rgb, valid in blocks:
                dst.write(rgb, window=window)
                dst.write_mask(valid, window=window)
    return path


def write_preview(image_path, png_path, config):
    """Save a small 8-bit PNG of an image; empty pixels are transparent."""
    image = open_image(image_path, config.ingest)
    rgb, valid = read_preview(image, config.export.preview_max_size)
    red, green, blue = percentile_stretch(rgb, valid, config.stretch)
    alpha = valid.astype(np.uint8) * 255
    # OpenCV stores colours in blue, green, red order.
    return write_png(png_path, np.dstack([blue, green, red, alpha]))


def write_png(path, pixels):
    """Save an 8-bit image. Encoding first allows any letters in the path."""
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise RuntimeError(f"OpenCV could not encode {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded.tobytes())
    return path


def draw_matches(grey_a, grey_b, points_a, points_b, inliers, max_lines):
    """Draw A and B side by side: green lines are inliers, red are rejected."""
    height = max(grey_a.shape[0], grey_b.shape[0])
    width_a = grey_a.shape[1]
    canvas = np.zeros((height, width_a + grey_b.shape[1]), np.uint8)
    canvas[: grey_a.shape[0], :width_a] = grey_a
    canvas[: grey_b.shape[0], width_a:] = grey_b
    canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
    # Take evenly spaced matches so that the picture stays readable.
    count = min(max_lines, len(points_a))
    for index in np.linspace(0, len(points_a) - 1, count).astype(int):
        colour = (0, 220, 0) if inliers[index] else (0, 0, 255)
        start = tuple(int(v) for v in np.round(points_a[index]))
        end = tuple(int(v) for v in np.round(points_b[index] + [width_a, 0]))
        cv2.line(canvas, start, end, colour, 1, cv2.LINE_AA)
    return canvas


def to_json_value(value):
    """Convert NumPy values and paths to types that JSON supports."""
    if isinstance(value, dict):
        return {str(key): to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_json_value(value.tolist())
    if isinstance(value, np.generic):
        return to_json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None  # JSON has no NaN; null means "not measured"
    return value


def write_report(path, report):
    """Save a report dictionary as readable JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_json_value(report), indent=2), encoding="utf-8")
    return path
