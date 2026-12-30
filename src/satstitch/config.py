"""Typed settings loaded from a YAML file.

What: each section of the YAML file becomes a small frozen dataclass.
Why: YAML is easy to edit by hand, and dataclasses give every setting a name,
a type and a check. Unknown or missing keys raise an error, so a misspelled
threshold cannot be silently ignored.
"""

from dataclasses import dataclass, fields, is_dataclass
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
    match_view_lines: int


@dataclass(frozen=True)
class PreprocessConfig:
    clahe_clip_limit: float
    clahe_tile_pixels: int


@dataclass(frozen=True)
class PairsConfig:
    min_overlap: float
    search_margin: int


@dataclass(frozen=True)
class SiftConfig:
    max_features: int
    contrast_threshold: float
    edge_threshold: float
    ratio: float


@dataclass(frozen=True)
class MatchingConfig:
    matcher: str
    border_pixels: int
    sift: SiftConfig


@dataclass(frozen=True)
class FittingConfig:
    model: str
    method: str
    threshold: float
    confidence: float
    max_iterations: int
    min_inliers: int
    min_inlier_ratio: float


@dataclass(frozen=True)
class ComposeConfig:
    max_canvas_pixels: int


@dataclass(frozen=True)
class Config:
    seed: int
    ingest: IngestConfig
    stretch: StretchConfig
    export: ExportConfig
    preprocess: PreprocessConfig
    pairs: PairsConfig
    matching: MatchingConfig
    fitting: FittingConfig
    compose: ComposeConfig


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
    # A field whose type is itself a dataclass is a nested group of settings.
    values = {
        field.name: build_section(field.type, values[field.name], field.name)
        if is_dataclass(field.type) else values[field.name]
        for field in fields(section_class)
    }
    return section_class(**values)


def load_config(path):
    """Load and check the settings file."""
    config = build_section(Config, read_yaml(path), "settings file")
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
    if not 0 < config.pairs.min_overlap < 1 or config.pairs.search_margin < 0:
        raise ConfigError("pairs needs 0 < min_overlap < 1 and search_margin >= 0")
    if not 0 < config.matching.sift.ratio < 1:
        raise ConfigError("matching.sift.ratio must be between 0 and 1")
    if config.fitting.model not in ("affine", "homography"):
        raise ConfigError("fitting.model must be 'affine' or 'homography'")
    if config.fitting.threshold <= 0 or not 0 <= config.fitting.min_inlier_ratio <= 1:
        raise ConfigError("fitting needs threshold > 0 and min_inlier_ratio from 0 to 1")
