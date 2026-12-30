"""End-to-end tests on generated pairs, including the Phase 2 accuracy goal."""

import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from evaluation.metrics import ground_truth_rmse
from evaluation.synthetic import generate_scene, make_pair
from satstitch.cli import main
from satstitch.config import read_yaml
from satstitch.errors import ImageCountError, NoOverlapError
from satstitch.ingest import open_image
from satstitch.pipeline import stitch_pair
from tests.conftest import ROOT, TRANSFORM, UTM

SETTINGS = read_yaml(ROOT / "configs" / "synthetic.yaml")


@pytest.fixture(scope="module")
def pair_folder(tmp_path_factory, config):
    """The 'easy' pair of configs/synthetic.yaml, at half size to save time."""
    folder = tmp_path_factory.mktemp("pairs")
    scene = generate_scene(1400, seed=9)
    path = folder / "source.tif"
    with rasterio.open(path, "w", driver="GTiff", width=1400, height=1400, count=3,
                       dtype="uint16", crs=UTM, transform=TRANSFORM) as dst:
        dst.write(scene)
    source = open_image(path, config.ingest)
    for georeference in ("nominal", "none"):
        make_pair(source, source, georeference, SETTINGS["pairs"]["easy"],
                  {"size": 512, "seed": 1, "b_georeference": georeference}, folder, config)
    return folder


@pytest.mark.parametrize("georeference", ["nominal", "none"])
@pytest.mark.parametrize("order", [("a.tif", "b.tif"), ("b.tif", "a.tif")])
def test_easy_pair_is_within_one_pixel(pair_folder, tmp_path, config, georeference, order):
    folder = pair_folder / georeference
    report = stitch_pair([folder / name for name in order], tmp_path, config)
    truth = np.array(json.loads((folder / "pair.json").read_text())["a_to_b"])
    if report["reference"]["file"] == "b.tif":
        truth = np.linalg.inv(truth)
    rmse = ground_truth_rmse(report["b_to_a"], truth, (512, 512), (512, 512))
    assert rmse["overlap"] <= 1.0
    assert rmse["whole_image"] <= 1.0
    # An image without a CRS must never be the reference if the other has one.
    if georeference == "none":
        assert report["reference"]["file"] == "a.tif"
        assert report["map_position_correction_px"] is None
    with rasterio.open(tmp_path / "05_mosaic" / "mosaic.tif") as mosaic:
        assert mosaic.crs.to_epsg() == 32643
        assert (mosaic.width, mosaic.height) == (report["mosaic"]["width"], report["mosaic"]["height"])


def test_mosaic_keeps_the_reference_at_its_map_position(pair_folder, tmp_path, config):
    folder = pair_folder / "nominal"
    stitch_pair([folder / "a.tif", folder / "b.tif"], tmp_path, config)
    with rasterio.open(folder / "a.tif") as a, rasterio.open(tmp_path / "05_mosaic" / "mosaic.tif") as m:
        window = m.window(*a.bounds)
        assert np.array_equal(m.read(window=window.round_offsets().round_lengths()), a.read())


def test_ground_truth_rmse_of_a_known_mistake():
    truth = np.array([[1, 0, -50], [0, 1, 0], [0, 0, 1]], float)
    wrong = np.array([[1, 0, 53], [0, 1, 4], [0, 0, 1]], float)   # off by (3, 4)
    rmse = ground_truth_rmse(wrong, truth, (100, 100), (100, 100))
    assert rmse["overlap"] == pytest.approx(5) and rmse["whole_image"] == pytest.approx(5)


def test_no_overlap(save_raster, scene, tmp_path, config):
    paths = [save_raster(f"{n}.tif", scene, driver="GTiff", crs=UTM,
                         transform=TRANSFORM @ Affine.translation(n * 290, 0)) for n in range(2)]
    with pytest.raises(NoOverlapError, match="3.3%"):
        stitch_pair(paths, tmp_path, config)


def test_only_two_images_for_now(tmp_path, config):
    with pytest.raises(ImageCountError, match="exactly 2"):
        stitch_pair(["a", "b", "c"], tmp_path, config)


def test_cli_stitches_images_without_any_crs(save_raster, scene, tmp_path, capsys):
    paths = [save_raster(n, d, driver="GTiff")
             for n, d in (("a.tif", scene[:, :, :220]), ("b.tif", scene[:, :, 80:]))]
    code = main(["stitch", *map(str, paths), "--output", str(tmp_path / "out"),
                 "--config", str(ROOT / "configs" / "default.yaml")])
    assert code == 0 and "NOT GEOREFERENCED" in capsys.readouterr().out
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert np.allclose(report["b_to_a"], [[1, 0, 80], [0, 1, 0], [0, 0, 1]], atol=0.05)
