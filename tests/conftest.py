"""Shared test images. Everything is generated, so no downloads are needed."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from evaluation.synthetic import generate_scene
from satstitch.config import load_config

ROOT = Path(__file__).parents[1]
UTM = "EPSG:32643"
TRANSFORM = Affine(10, 0, 700000, 0, -10, 3200000)


@pytest.fixture(scope="session")
def config():
    return load_config(ROOT / "configs" / "default.yaml")


@pytest.fixture(scope="session")
def scene():
    return generate_scene(300, seed=1)


@pytest.fixture
def save_raster(tmp_path):
    """Return a function that writes an array with plain Rasterio."""
    def save(name, data, **options):
        path = tmp_path / name
        with rasterio.open(path, "w", width=data.shape[2], height=data.shape[1],
                           count=data.shape[0], dtype=data.dtype, **options) as dst:
            dst.write(data)
        return path
    return save


@pytest.fixture
def change():
    """dataclasses.replace under a short name, for editing frozen settings."""
    return dataclasses.replace
