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
from .preprocess import percentile_stretch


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
    ok, encoded = cv2.imencode(".png", np.dstack([blue, green, red, alpha]))
    if not ok:
        raise RuntimeError(f"OpenCV could not encode {png_path}")
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.write_bytes(encoded.tobytes())
    return png_path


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
