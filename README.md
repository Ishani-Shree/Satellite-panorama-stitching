# Automatic Image Stitching for Seamless Panorama Generation for Satellite Images

Takes 2 to 20 overlapping optical RGB satellite images and will produce one
seamless, georeferenced mosaic.

**Status: Phase 1 of 6.** Images can be read, checked, previewed and exported,
and test pairs with a known answer can be generated. Stitching starts in Phase 2.

## Setup (Windows PowerShell)

```powershell
conda create -p .\.conda-env --override-channels -c conda-forge python=3.11 pip
.\.conda-env\python.exe -m pip install -r requirements.txt
.\.conda-env\python.exe -m pip install --no-deps -e .
```

`requirements.txt` holds the exact versions used; `pyproject.toml` lists what the
project needs.

## Commands

```powershell
# Run the tests (no downloads needed)
.\.conda-env\python.exe -m pytest

# Download the real Sentinel-2 images listed in configs/dataset.yaml
.\.conda-env\python.exe -m evaluation.download_data

# Check the six real images and save previews and a report
.\.conda-env\python.exe -m satstitch inspect (Get-ChildItem data\sentinel2\mosaic\*.tif)

# Make pairs with a known transform from one real scene
.\.conda-env\python.exe -m evaluation.synthetic --source data\sentinel2\pair_sources\delhi_february.tif

# The same, but image B comes from another date
.\.conda-env\python.exe -m evaluation.synthetic --source data\sentinel2\pair_sources\delhi_february.tif --source-b data\sentinel2\pair_sources\delhi_april.tif --output data\synthetic_two_dates
```

## Data

Sentinel-2 L2A at 10 m, tile 43RGM (Delhi, India), from the free
[Earth Search archive on AWS](https://registry.opendata.aws/sentinel-2-l2a-cogs/).
Credit: contains modified Copernicus Sentinel data 2026.

- `mosaic/`: six 2048 x 2048 images from six dates, in a 3 x 2 grid with 25%
  overlap between neighbours, plus their SCL cloud bands.
- `pair_sources/`: the same 3072 x 3072 area on two dates.

These images are already well aligned by the provider, so stitching them mainly
tests colour balance, seams and blending. Alignment accuracy is measured on the
synthetic pairs, where the true transform is known.

## Coordinates

Transforms act on (x, y) = (column, row), and whole numbers are pixel centres, as
in OpenCV. A GeoTIFF geotransform uses pixel corners, which is half a pixel away.

## Modules

| File | Purpose |
|---|---|
| `src/satstitch/config.py` | typed settings from YAML |
| `src/satstitch/errors.py` | clear errors for expected problems |
| `src/satstitch/ingest.py` | reads images, CRS, geotransform, nodata mask |
| `src/satstitch/preprocess.py` | contrast stretch (more in Phase 2) |
| `src/satstitch/export.py` | GeoTIFF, PNG preview, JSON report |
| `src/satstitch/pipeline.py` | runs the stages and saves each result |
| `src/satstitch/cli.py` | command line |
| `evaluation/download_data.py` | downloads the real images |
| `evaluation/synthetic.py` | makes pairs with a known transform |
