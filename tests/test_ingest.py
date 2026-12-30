import numpy as np
import pytest

from satstitch.errors import BandMismatchError, ImageCountError, UnreadableImageError
from satstitch.ingest import iter_windows, open_image, open_images, read_preview, read_window
from tests.conftest import TRANSFORM, UTM


def test_geotiff_keeps_pixels_crs_and_transform(save_raster, scene, config):
    path = save_raster("a.tif", scene, driver="GTiff", crs=UTM, transform=TRANSFORM)
    image = open_image(path, config.ingest)
    rgb, valid = read_window(image)
    assert image.is_georeferenced and image.crs.to_epsg() == 32643
    assert image.transform == TRANSFORM and image.dtype == "uint16"
    assert np.array_equal(rgb, scene) and valid.all()


@pytest.mark.parametrize("name, driver, options", [
    ("a.png", "PNG", {}),
    ("a.jpg", "JPEG", {"quality": 95}),
    ("a.jp2", "JP2OpenJPEG", {"QUALITY": 100, "REVERSIBLE": "YES"}),
])
def test_other_formats_are_accepted_and_flagged(save_raster, scene, config, name, driver, options):
    small = (scene // 40).astype(np.uint8)
    image = open_image(save_raster(name, small, driver=driver, **options), config.ingest)
    rgb, _ = read_window(image)
    assert not image.is_georeferenced
    assert np.abs(rgb.astype(int) - small).mean() < 5


def test_nodata_needs_all_bands_to_be_empty(save_raster, scene, config):
    data = scene.copy()
    data[:, :10] = 0       # empty rows
    data[0, 50, 50] = 0    # a real pixel that is dark in one band only
    path = save_raster("a.tif", data, driver="GTiff", crs=UTM, transform=TRANSFORM, nodata=0)
    _, valid = read_window(open_image(path, config.ingest))
    assert not valid[:10].any() and valid[10:].all()


def test_assumed_nodata_masks_black_borders(save_raster, scene, config, change):
    data = (scene // 40).astype(np.uint8)
    data[:, :10] = 0
    path = save_raster("a.png", data, driver="PNG")
    _, valid = read_window(open_image(path, change(config.ingest, assumed_nodata=0)))
    assert not valid[:10].any() and valid[10:].all()


def test_alpha_is_a_mask_and_not_a_colour(save_raster, scene, config):
    alpha = np.full((1, 300, 300), 255, np.uint8)
    alpha[:, :, :20] = 0
    data = np.concatenate([(scene // 40).astype(np.uint8), alpha])
    image = open_image(save_raster("a.png", data, driver="PNG"), config.ingest)
    _, valid = read_window(image)
    assert image.colour_band_count == 3
    assert not valid[:, :20].any() and valid[:, 20:].all()


def test_windows_rebuild_the_whole_image(save_raster, scene, config):
    image = open_image(save_raster("a.tif", scene, driver="GTiff"), config.ingest)
    rebuilt = np.zeros_like(scene)
    visits = np.zeros(scene.shape[1:], int)
    for window in iter_windows(image.width, image.height, 128):
        rebuilt[:, *window.toslices()] = read_window(image, window)[0]
        visits[window.toslices()] += 1
    assert np.array_equal(rebuilt, scene) and (visits == 1).all()


def test_preview_is_small(save_raster, scene, config):
    image = open_image(save_raster("a.tif", scene[:, :150], driver="GTiff"), config.ingest)
    rgb, valid = read_preview(image, 100)
    assert rgb.shape == (3, 50, 100) and valid.shape == (50, 100)


def test_unreadable_files(tmp_path, save_raster, scene, config):
    with pytest.raises(UnreadableImageError, match="not found"):
        open_image(tmp_path / "missing.tif", config.ingest)
    text = tmp_path / "text.tif"
    text.write_text("this is not an image")
    with pytest.raises(UnreadableImageError, match="Cannot read"):
        open_image(text, config.ingest)
    whole = save_raster("whole.tif", scene, driver="GTiff").read_bytes()
    cut = tmp_path / "cut.tif"
    cut.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(UnreadableImageError, match="cut.tif"):
        open_image(cut, config.ingest)
    other = tmp_path / "notes.txt"
    other.write_text("x")
    with pytest.raises(UnreadableImageError, match="Unsupported"):
        open_image(other, config.ingest)


def test_mismatched_images(save_raster, scene, config):
    good = save_raster("a.tif", scene, driver="GTiff")
    four = save_raster("b.tif", np.concatenate([scene, scene[:1]]), driver="GTiff", photometric="MINISBLACK", alpha="NO")
    eight_bit = save_raster("c.tif", (scene // 40).astype(np.uint8), driver="GTiff")
    grey = save_raster("d.tif", scene[:1], driver="GTiff")
    with pytest.raises(BandMismatchError, match="bands"):
        open_images([good, four], config.ingest)
    with pytest.raises(BandMismatchError, match="uint8"):
        open_images([good, eight_bit], config.ingest)
    with pytest.raises(BandMismatchError, match="1 colour band"):
        open_images([good, grey], config.ingest)


@pytest.mark.parametrize("count", [1, 21])
def test_image_count_limits(count, config):
    with pytest.raises(ImageCountError, match=f"got {count}"):
        open_images(["a.tif"] * count, config.ingest)
