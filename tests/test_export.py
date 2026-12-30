import json

import cv2
import numpy as np
import rasterio

from satstitch.export import write_geotiff, write_preview, write_report
from satstitch.ingest import iter_windows, open_image, read_window
from tests.conftest import TRANSFORM, UTM


def write(path, scene, valid, crs, config):
    height, width = valid.shape
    blocks = ((w, scene[:, *w.toslices()], valid[w.toslices()])
              for w in iter_windows(width, height, 128))
    settings = config.export
    return write_geotiff(path, width, height, scene.dtype, crs, TRANSFORM, blocks, settings)


def test_geotiff_round_trip_with_mask(tmp_path, scene, config, change):
    config = change(config, export=change(config.export, block_size=128))
    data = scene.copy()
    data[:, 100, 100] = 0          # a real black pixel must stay valid
    valid = np.ones(scene.shape[1:], bool)
    valid[:, :40] = False
    path = write(tmp_path / "out.tif", data, valid, UTM, config)
    rgb, read_valid = read_window(open_image(path, config.ingest))
    assert np.array_equal(rgb, data) and np.array_equal(read_valid, valid)
    with rasterio.open(path) as src:
        assert src.crs.to_epsg() == 32643 and src.transform == TRANSFORM
        assert src.profile["tiled"] and src.block_shapes[0] == (128, 128)
        assert src.tags()["GEOREFERENCED"] == "YES"


def test_geotiff_without_crs_is_labelled(tmp_path, scene, config):
    path = write(tmp_path / "out.tif", scene, np.ones(scene.shape[1:], bool), None, config)
    assert not open_image(path, config.ingest).is_georeferenced
    with rasterio.open(path) as src:
        assert src.tags()["GEOREFERENCED"] == "NO"


def test_preview_colour_order_and_transparency(tmp_path, config):
    ramp = np.tile(np.arange(100, dtype=np.uint16), (100, 1))
    data = np.stack([ramp, ramp[:, ::-1], ramp.T])
    valid = np.ones((100, 100), bool)
    valid[:20] = False
    write(tmp_path / "out.tif", data, valid, UTM, config)
    png = write_preview(tmp_path / "out.tif", tmp_path / "out.png", config)
    blue, green, red, alpha = cv2.imread(str(png), cv2.IMREAD_UNCHANGED).transpose(2, 0, 1)
    assert red[50, 95] > 200 and green[50, 95] < 50
    assert (alpha[:20] == 0).all() and (alpha[20:] == 255).all()


def test_report_handles_numpy_and_nan(tmp_path):
    path = write_report(tmp_path / "r.json", {
        "a": np.float32(1.5), "b": np.array([1, 2]), "c": float("nan"), "d": np.bool_(True)})
    assert json.loads(path.read_text()) == {"a": 1.5, "b": [1, 2], "c": None, "d": True}
