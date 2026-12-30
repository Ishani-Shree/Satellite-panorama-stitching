import numpy as np
import pytest

from satstitch.compose import make_canvas, mosaic_blocks, warp_tile
from satstitch.errors import StitchError, TooFewMatchesError
from satstitch.ingest import open_image
from tests.conftest import TRANSFORM, UTM


def shift(x, y):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], float)


@pytest.fixture
def two_images(save_raster, scene, config):
    a, b = scene[:, 20:220, :200], scene[:, :200, 100:300]   # B is 100 right, 20 up
    return [open_image(save_raster(n, d, driver="GTiff", crs=UTM, transform=TRANSFORM),
                       config.ingest) for n, d in (("a.tif", a), ("b.tif", b))]


def build(image_a, image_b, matrix, config, block_size):
    canvas = make_canvas(image_a, image_b, matrix, config.compose)
    rgb = np.zeros((3, canvas.height, canvas.width), int)
    valid = np.zeros((canvas.height, canvas.width), bool)
    for window, tile, tile_valid in mosaic_blocks(image_a, image_b, matrix, canvas, block_size):
        rgb[:, *window.toslices()], valid[window.toslices()] = tile, tile_valid
    return canvas, rgb, valid


def test_shift_mosaic_rebuilds_the_scene(two_images, scene, config):
    canvas, rgb, valid = build(*two_images, shift(100, -20), config, 64)
    assert (canvas.left, canvas.top, canvas.width, canvas.height) == (0, -20, 300, 220)
    assert np.abs(rgb - scene[:, :220].astype(int))[:, valid].max() <= 1
    assert valid[20:, :200].all() and valid[2:198, 102:298].all()
    assert not valid[:20, :100].any() and not valid[200:, 200:].any()


def test_block_size_does_not_change_the_result(two_images, config):
    matrix = np.array([[0.99, 0.1, 90.3], [-0.1, 0.99, -10.7], [0, 0, 1]])
    _, small, valid_small = build(*two_images, matrix, config, 48)
    _, large, valid_large = build(*two_images, matrix, config, 1000)
    assert (valid_small != valid_large).mean() < 0.001
    both = valid_small & valid_large
    assert np.abs(small - large)[:, both].max() <= 2


def test_nodata_does_not_leak_into_the_mosaic(save_raster, scene, config):
    data = scene.copy()
    data[:, :, :100] = 0
    image = open_image(save_raster("n.tif", data, driver="GTiff", nodata=0), config.ingest)
    rgb, valid = warp_tile(image, shift(0.5, 0.5), 0, 0, 300, 300)
    assert not valid[:, :100].any() and valid[5:295, 105:295].all()


def test_bad_transforms_are_refused(two_images, config, change):
    with pytest.raises(TooFewMatchesError, match="flips"):
        make_canvas(*two_images, np.diag([-1.0, 1, 1]), config.compose)
    small = change(config.compose, max_canvas_pixels=50_000)
    with pytest.raises(StitchError, match="max_canvas_pixels"):
        make_canvas(*two_images, shift(100, -20), small)
