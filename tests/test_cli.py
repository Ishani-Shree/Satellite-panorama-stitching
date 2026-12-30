import json

from satstitch.cli import main
from tests.conftest import ROOT, TRANSFORM, UTM

CONFIG = str(ROOT / "configs" / "default.yaml")


def test_inspect_saves_previews_and_report(save_raster, scene, tmp_path, capsys):
    a = save_raster("a.tif", scene, driver="GTiff", crs=UTM, transform=TRANSFORM)
    b = save_raster("b.tif", scene, driver="GTiff")
    output = tmp_path / "out"
    assert main(["inspect", str(a), str(b), "--config", CONFIG, "--output", str(output)]) == 0
    images = json.loads((output / "01_ingest" / "report.json").read_text())["images"]
    assert [image["is_georeferenced"] for image in images] == [True, False]
    assert (output / "01_ingest" / "00_a.png").exists()
    assert "NOT GEOREFERENCED" in capsys.readouterr().out


def test_expected_errors_are_short_messages(capsys):
    assert main(["inspect", "missing1.tif", "missing2.tif", "--config", CONFIG]) == 1
    assert "File not found" in capsys.readouterr().err
