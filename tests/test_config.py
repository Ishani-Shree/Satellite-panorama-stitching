import pytest

from satstitch.config import load_config
from satstitch.errors import ConfigError
from tests.conftest import ROOT

DEFAULT = (ROOT / "configs" / "default.yaml").read_text(encoding="utf-8")


def test_default_settings_have_the_right_types(config):
    assert config.seed == 42
    assert config.ingest.bands == [1, 2, 3]
    assert config.stretch.high_percentile == 98.0


@pytest.mark.parametrize("old, new, message", [
    ("seed: 42", "sed: 42", "sed"),
    ("  block_size: 512", "  blok_size: 512", "blok_size"),
    ("seed: 42", "", "missing"),
    ("block_size: 512", "block_size: 500", "multiple of 16"),
    ("low_percentile: 2.0", "low_percentile: 99.0", "low_percentile"),
    ("bands: [1, 2, 3]", "bands: [0, 1, 2]", "bands"),
])
def test_bad_settings_give_a_clear_error(tmp_path, old, new, message):
    assert old in DEFAULT
    path = tmp_path / "bad.yaml"
    path.write_text(DEFAULT.replace(old, new), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_missing_settings_file():
    with pytest.raises(ConfigError, match="Cannot read"):
        load_config("no_such_file.yaml")
