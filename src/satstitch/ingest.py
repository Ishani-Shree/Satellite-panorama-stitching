"""Read input images: size, bands, CRS, geotransform and nodata mask.

What: opening an image reads only its header. Pixels are read later, one
window at a time, so a scene larger than memory can still be processed.
Why Rasterio: it reads GeoTIFF, JP2, PNG and JPG through one interface, and
gives the CRS and geotransform that plain image libraries ignore.

Images without a CRS are accepted and flagged with is_georeferenced=False.
Input files are only ever opened for reading.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import ColorInterp
from rasterio.errors import NotGeoreferencedWarning, RasterioError
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry import Polygon

from .errors import BandMismatchError, ImageCountError, UnreadableImageError

# Missing georeferencing is expected; it is reported through is_georeferenced.
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

SUPPORTED_SUFFIXES = {".tif", ".tiff", ".jp2", ".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class ImageInfo:
    """Everything known about one input image except its pixels."""

    path: Path
    width: int
    height: int
    bands: tuple[int, ...]     # the bands used as red, green, blue
    colour_band_count: int     # bands in the file, not counting alpha
    dtype: str
    crs: CRS | None
    transform: Affine          # pixel corner -> map coordinates
    nodata: float | None
    is_georeferenced: bool


def open_image(path, settings):
    """Read the header of one image and check that it can be used."""
    path = Path(path)
    if not path.is_file():
        raise UnreadableImageError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise UnreadableImageError(f"Unsupported file type: {path.name}")
    try:
        with rasterio.open(path) as src:
            # Reading the last row finds most cut-off files right away.
            src.read(1, window=Window(0, src.height - 1, src.width, 1))
            alpha_count = sum(c == ColorInterp.alpha for c in src.colorinterp)
            colour_bands = src.count - alpha_count
            if max(settings.bands) > colour_bands:
                raise BandMismatchError(
                    f"{path.name} has {colour_bands} colour band(s), "
                    f"but bands {settings.bands} are needed"
                )
            dtypes = {src.dtypes[b - 1] for b in settings.bands}
            if len(dtypes) > 1:
                raise BandMismatchError(f"{path.name} mixes data types: {sorted(dtypes)}")
            nodata = src.nodata
            if nodata is None and alpha_count == 0:
                nodata = settings.assumed_nodata
            return ImageInfo(
                path=path,
                width=src.width,
                height=src.height,
                bands=tuple(settings.bands),
                colour_band_count=colour_bands,
                dtype=dtypes.pop(),
                crs=src.crs,
                transform=src.transform,
                nodata=nodata,
                # A CRS without a geotransform does not say where the image is.
                is_georeferenced=src.crs is not None and src.transform != Affine.identity(),
            )
    except RasterioError as error:
        raise UnreadableImageError(f"Cannot read {path.name}: {error}") from error


def open_images(paths, settings):
    """Open a set of images and check that they can be stitched together."""
    if not settings.min_images <= len(paths) <= settings.max_images:
        raise ImageCountError(
            f"Need {settings.min_images} to {settings.max_images} images, got {len(paths)}"
        )
    images = [open_image(path, settings) for path in paths]
    first = images[0]
    for image in images[1:]:
        if image.colour_band_count != first.colour_band_count:
            raise BandMismatchError(
                f"{first.path.name} has {first.colour_band_count} bands "
                f"but {image.path.name} has {image.colour_band_count}"
            )
        if image.dtype != first.dtype:
            raise BandMismatchError(
                f"{first.path.name} is {first.dtype} but {image.path.name} is {image.dtype}"
            )
    return images


def read_window(image, window=None, out_size=None):
    """Read RGB pixels and the valid-pixel mask for one window.

    Returns rgb with shape (3, height, width) and a boolean mask that is True
    where the pixel holds real data. With out_size=(height, width) the image
    is shrunk while reading, so a preview never needs the full raster.
    """
    rgb_shape = None if out_size is None else (len(image.bands), *out_size)
    try:
        with rasterio.open(image.path) as src:
            rgb = src.read(list(image.bands), window=window, out_shape=rgb_shape)
            if src.nodata is None and image.nodata is not None:
                # The file does not declare nodata, so use the configured value.
                # A dark pixel is often 0 in one band, so all bands must match.
                valid = np.any(rgb != image.nodata, axis=0)
            else:
                valid = src.dataset_mask(window=window, out_shape=out_size) > 0
    except RasterioError as error:
        raise UnreadableImageError(f"Cannot read {image.path.name}: {error}") from error
    return rgb, valid


def read_preview(image, max_size):
    """Read a small copy of the whole image, longest side at most max_size."""
    shrink = min(1.0, max_size / max(image.width, image.height))
    size = (max(1, round(image.height * shrink)), max(1, round(image.width * shrink)))
    return read_window(image, out_size=size)


def footprint(image):
    """Outline of the image on the map, in the image's own CRS."""
    corners = [(0, 0), (image.width, 0), (image.width, image.height), (0, image.height)]
    return Polygon([image.transform @ corner for corner in corners])


def iter_windows(width, height, size):
    """Yield windows of at most size x size that cover the raster once."""
    for row in range(0, height, size):
        for col in range(0, width, size):
            yield Window(col, row, min(size, width - col), min(size, height - row))
