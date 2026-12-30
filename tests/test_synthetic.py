import json

import cv2
import numpy as np
import pytest
from rasterio.transform import Affine

from evaluation.synthetic import generate_scene, make_pair, true_transform
from satstitch.errors import StitchError
from satstitch.ingest import open_image, read_window
from tests.conftest import TRANSFORM, UTM

SIZE = 256
SHIFT_ONLY = {"overlap": 0.5, "shift_x": 0, "shift_y": 0, "rotation": 0, "scale": 1,
              "brightness_gain": 1, "brightness_offset": 0, "noise_std": 0}
WARPED = SHIFT_ONLY | {"shift_x": 6.4, "shift_y": -9.3, "rotation": 8, "scale": 1.1}


@pytest.fixture
def source(save_raster, config):
    scene = generate_scene(3 * SIZE, seed=3)
    path = save_raster("source.tif", scene, driver="GTiff", crs=UTM, transform=TRANSFORM)
    return open_image(path, config.ingest)


def build(source, params, folder, config, georeference="nominal"):
    settings = {"size": SIZE, "seed": 5, "b_georeference": georeference}
    truth = make_pair(source, source, "pair", params, settings, folder, config)
    a, b = (open_image(folder / "pair" / name, config.ingest) for name in ("a.tif", "b.tif"))
    return truth, a, b


def test_transform_matches_hand_calculation():
    matrix, _ = true_transform(101, (0, 0), SHIFT_ONLY | {"rotation": 90})
    # B's centre (50, 50) is at x = 0.5 * 101 + 50 = 100.5, y = 50 in A.
    assert np.allclose(matrix @ [100.5, 50, 1], [50, 50, 1])
    # B's x axis points down in A, so 10 pixels down in A is 10 right in B.
    assert np.allclose(matrix @ [100.5, 60, 1], [60, 50, 1])


def test_plain_shift_copies_the_same_pixels(source, tmp_path, config):
    truth, a, b = build(source, SHIFT_ONLY, tmp_path, config)
    assert np.allclose(truth["a_to_b"], [[1, 0, -128], [0, 1, 0], [0, 0, 1]])
    assert truth["overlap"] == pytest.approx(0.5)
    assert np.array_equal(read_window(a)[0][:, :, 128:], read_window(b)[0][:, :, :128])


def test_saved_transform_aligns_the_images(source, tmp_path, config):
    """Warp A with the saved matrix using OpenCV, separate from our own code."""
    _, a, b = build(source, WARPED, tmp_path, config)
    matrix = np.array(json.loads((tmp_path / "pair" / "pair.json").read_text())["a_to_b"])
    image_a = read_window(a)[0][0].astype(np.float32)
    image_b = read_window(b)[0][0].astype(np.float32)

    def error(extra_shift):
        moved = matrix.copy()
        moved[0, 2] += extra_shift
        warped = cv2.warpAffine(image_a, moved[:2], (SIZE, SIZE), flags=cv2.INTER_CUBIC)
        inside = cv2.warpAffine(np.ones_like(image_a), moved[:2], (SIZE, SIZE)) > 0.999
        inside = cv2.erode(inside.astype(np.uint8), np.ones((9, 9))) > 0
        return np.abs(warped - image_b)[inside].mean()

    # The true position must beat even a quarter-pixel shift either way.
    assert error(0) < 0.5 * min(error(-0.25), error(0.25))
    assert error(0) < 0.05 * image_a.std()


def test_brightness_change(source, tmp_path, config):
    params = SHIFT_ONLY | {"brightness_gain": 1.2, "brightness_offset": 0.1}
    truth, a, b = build(source, params, tmp_path, config)
    left, right = read_window(a)[0][:, :, 128:], read_window(b)[0][:, :, :128]
    expected = left * 1.2 + truth["brightness_in_pixel_values"]["offset"]
    assert np.abs(right - expected).max() <= 0.51


def test_same_seed_gives_same_pixels(source, tmp_path, config):
    noisy = WARPED | {"noise_std": 0.02}
    first = read_window(build(source, noisy, tmp_path / "1", config)[2])[0]
    second = read_window(build(source, noisy, tmp_path / "2", config)[2])[0]
    assert np.array_equal(first, second)


def test_georeference_options(source, tmp_path, config):
    _, a, b = build(source, WARPED, tmp_path / "1", config)
    assert b.transform == a.transform @ Affine.translation(128, 0)
    _, a, b = build(source, WARPED, tmp_path / "2", config, "none")
    assert a.is_georeferenced and not b.is_georeferenced


def test_source_too_small(source, tmp_path, config):
    with pytest.raises(StitchError, match="too small"):
        build(source, WARPED | {"shift_y": 400}, tmp_path, config)
