"""Download small windows of real Sentinel-2 images listed in dataset.yaml.

What: saves RGB GeoTIFFs (16-bit reflectance) and the matching SCL cloud band.
Why this source: the AWS archive is free and needs no login, and its files are
Cloud Optimized GeoTIFFs, so only the needed window is downloaded instead of
the whole tile. Naming exact scenes makes the dataset repeatable.

Run: python -m evaluation.download_data
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from satstitch.config import read_yaml

# Fast settings for reading remote files: do not list the folder, and retry.
REMOTE_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MAX_RETRY": 4,
    "GDAL_HTTP_RETRY_DELAY": 2,
}


def scene_url(base_url, scene):
    """Build the folder address, e.g. .../2026/2/S2B_43RGM_20260217_1_L2A."""
    date = scene.split("_")[2]
    return f"{base_url}/{date[:4]}/{int(date[4:6])}/{scene}"


def save_tif(path, data, crs, transform, nodata, description):
    """Write through a temporary name so a broken download is never kept."""
    temporary = path.with_name(path.name + ".part")
    with rasterio.open(
        temporary, "w", driver="GTiff", width=data.shape[2], height=data.shape[1],
        count=data.shape[0], dtype=data.dtype, crs=crs, transform=transform,
        nodata=nodata, tiled=True, blockxsize=512, blockysize=512, compress="deflate",
    ) as dst:
        dst.write(data)
        dst.update_tags(SOURCE=description)
    temporary.replace(path)


def download_image(name, item, dataset, folder):
    """Download one RGB window and its SCL window; skip files already there."""
    rgb_path, scl_path = folder / f"{name}.tif", folder / "scl" / f"{name}_SCL.tif"
    if rgb_path.exists() and scl_path.exists():
        return f"{name}: already downloaded"
    scl_path.parent.mkdir(parents=True, exist_ok=True)
    url = scene_url(dataset["base_url"], item["scene"])
    window = Window(*item["window"])
    with rasterio.Env(**REMOTE_OPTIONS):
        layers = []
        for band in dataset["bands"]:
            with rasterio.open(f"{url}/{band}.tif") as src:
                layers.append(src.read(1, window=window))
                crs, transform = src.crs, src.window_transform(window)
        save_tif(rgb_path, np.stack(layers), crs, transform, 0, item["scene"])
        with rasterio.open(f"{url}/SCL.tif") as src:
            # SCL pixels are 20 m, twice the size of the 10 m colour pixels.
            half = Window(*[value / 2 for value in item["window"]])
            save_tif(scl_path, src.read(window=half), src.crs,
                     src.window_transform(half), 0, item["scene"])
    return f"{name}: downloaded from {item['scene']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", default="configs/dataset.yaml")
    parser.add_argument("--output", default="data/sentinel2")
    args = parser.parse_args()
    dataset = read_yaml(args.dataset)
    jobs = [
        (name, item, dataset, Path(args.output) / group)
        for group in ("mosaic", "pair_sources")
        for name, item in dataset[group].items()
    ]
    # Downloads mostly wait for the network, so a few threads save time.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for message in pool.map(lambda job: download_image(*job), jobs):
            print(message)


if __name__ == "__main__":
    main()
