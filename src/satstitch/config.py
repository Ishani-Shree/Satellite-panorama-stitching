"""Typed settings loaded from a YAML file.

What: each section of the YAML file becomes a small frozen dataclass.
Why: YAML is easy to edit by hand, and dataclasses give every setting a name,
a type and a check. Unknown or missing keys raise an error, so a misspelled
threshold cannot be silently ignored.
"""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from .errors import ConfigError


@dataclass(frozen=True)
class IngestConfig:
    bands: list[int]
    min_images: int
    max_images: int
    assumed_nodata: float | None


@dataclass(frozen=True)
class StretchConfig:
    low_percentile: float
    high_percentile: float


@dataclass(frozen=True)
class ExportConfig:
    block_size: int
    compression: str
    preview_max_size: int


@dataclass(frozen=True)
class Config:
    seed: int
    ingest: IngestConfig
    stretch: StretchConfig
    export: ExportConfig


def read_yaml(path):
    """Read a YAML file and return it as a dictionary."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except OSError as error:
        raise ConfigError(f"Cannot read settings file {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain 'name: value' settings")
    return data


def build_section(section_class, values, name):
    """Create one dataclass, checking that the keys match exactly."""
    if not isinstance(values, dict):
        raise ConfigError(f"'{name}' must be a group of settings")
    expected = {field.name for field in fields(section_class)}
    unknown = sorted(set(values) - expected)
    missing = sorted(expected - set(values))
    if unknown or missing:
        raise ConfigError(f"In '{name}': unknown settings {unknown}, missing settings {missing}")
    return section_class(**values)


def load_config(path):
    """Load and check the settings file."""
    data = read_yaml(path)
    for name, section_class in [
        ("ingest", IngestConfig), ("stretch", StretchConfig), ("export", ExportConfig),
    ]:
        if name in data:
            data[name] = build_section(section_class, data[name], name)
    config = build_section(Config, data, "settings file")
    check_config(config)
    return config


def check_config(config):
    """Reject values that would only fail later with a confusing message."""
    bands = config.ingest.bands
    if len(bands) != 3 or not all(isinstance(b, int) and b >= 1 for b in bands):
        raise ConfigError("ingest.bands must be three band numbers starting from 1")
    if not 2 <= config.ingest.min_images <= config.ingest.max_images:
        raise ConfigError("ingest needs 2 <= min_images <= max_images")
    if not 0 <= config.stretch.low_percentile < config.stretch.high_percentile <= 100:
        raise ConfigError("stretch needs 0 <= low_percentile < high_percentile <= 100")
    if config.export.block_size <= 0 or config.export.block_size % 16:
        raise ConfigError("export.block_size must be a positive multiple of 16")
    if config.export.preview_max_size <= 0:
        raise ConfigError("export.preview_max_size must be positive")
