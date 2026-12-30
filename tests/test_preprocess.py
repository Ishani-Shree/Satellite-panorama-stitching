import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform

from satstitch.ingest import open_image, read_window
from satstitch.preprocess import matching_copy, to_common_grid
from tests.conftest import TRANSFORM, UTM


def test_matching_copy_does_not_change_the_input(scene, config):
    before = scene.copy()
    valid = np.ones(scene.shape[1:], bool)
    gray = matching_copy(scene, valid, config)
    assert gray.dtype == np.uint8 and gray.shape == scene.shape[1:]
    assert gray.std() > 30
    assert np.array_equal(scene, before)


def test_same_grid_is_not_resampled(save_raster, scene, tmp_path, config):
    paths = [save_raster(f"{n}.tif", scene, driver="GTiff", crs=UTM,
                         transform=TRANSFORM @ Affine.translation(n * 50, 0)) for n in range(2)]
    images = [open_image(p, config.ingest) for p in paths]
    assert to_common_grid(images, tmp_path / "out", config) == images


@pytest.mark.parametrize("options", [{"nodata": 0}, {}])
def test_other_crs_is_reprojected_to_the_right_place(save_raster, scene, tmp_path, config, options):
    first = save_raster("a.tif", scene, driver="GTiff", crs=UTM, transform=TRANSFORM)
    # The neighbouring UTM zone, with a bright square to find again afterwards.
    data = scene.copy()
    data[:, 145:156, 145:156] = 30000
    east, north = (v[0] for v in transform(UTM, "EPSG:32644", [701500], [3198500]))
    other = save_raster("b.tif", data, driver="GTiff", crs="EPSG:32644",
                        transform=Affine(10, 0, east - 1505, 0, -10, north + 1505), **options)
    images = [open_image(p, config.ingest) for p in (first, other)]
    result = to_common_grid(images, tmp_path / "out", config)[1]
    rgb, valid = read_window(result)
    assert result.crs.to_epsg() == 32643 and result.transform.a == 10
    assert not valid.all() and 0.7 < valid.mean()   # empty corners after rotation
    rows, cols = np.nonzero(rgb[0] > 20000)
    x, y = result.transform @ (cols.mean() + 0.5, rows.mean() + 0.5)
    assert abs(x - 701500) < 5 and abs(y - 3198500) < 5   # within half a pixel
    assert open_image(other, config.ingest).crs.to_epsg() == 32644   # input untouched
