# Automatic Image Stitching for Seamless Panorama Generation for Satellite Images

Takes 2 to 20 overlapping optical RGB satellite images and will produce one
seamless, georeferenced mosaic.

**Status: Phase 2 of 6.** Two images can be aligned with SIFT and joined into one
georeferenced mosaic. Colour balance, seams, blending and more than two images
come in Phase 4, so a colour step at the join is expected for now.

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

# Stitch two real images
.\.conda-env\python.exe -m satstitch stitch data\sentinel2\mosaic\delhi_r0c0.tif data\sentinel2\mosaic\delhi_r0c1.tif

# Make pairs with a known transform from one real scene
.\.conda-env\python.exe -m evaluation.synthetic --source data\sentinel2\pair_sources\delhi_february.tif

# The same, but image B comes from another date
.\.conda-env\python.exe -m evaluation.synthetic --source data\sentinel2\pair_sources\delhi_february.tif --source-b data\sentinel2\pair_sources\delhi_april.tif --output data\synthetic_two_dates

# The same, from a generated scene
.\.conda-env\python.exe -m evaluation.synthetic --output data\synthetic_generated

# Measure the true alignment error on all of these pairs
.\.conda-env\python.exe -m evaluation.evaluate_pairs data\synthetic data\synthetic_two_dates data\synthetic_generated
```

## Alignment results (SIFT, affine)

Made by `evaluation.evaluate_pairs`; the full table is `outputs/evaluation/pairs.csv`.

| Dataset | Pair | Inliers | Inlier residual RMSE (px) | Ground-truth RMSE, overlap (px) | Ground-truth RMSE, all of B (px) |
|---|---|---|---|---|---|
| synthetic | easy | 3280 | 0.125 | 0.005 | 0.010 |
| synthetic | hard | 2841 | 0.257 | 0.006 | 0.018 |
| synthetic | medium | 2804 | 0.181 | 0.009 | 0.011 |
| synthetic_two_dates | easy | 1067 | 0.472 | 0.310 | 0.294 |
| synthetic_two_dates | hard | 820 | 0.583 | 0.326 | 0.284 |
| synthetic_two_dates | medium | 906 | 0.488 | 0.307 | 0.345 |
| synthetic_generated | easy | 3895 | 0.238 | 0.005 | 0.007 |
| synthetic_generated | hard | 2016 | 0.502 | 0.028 | 0.050 |
| synthetic_generated | medium | 3109 | 0.282 | 0.008 | 0.013 |

- **Inlier residual RMSE** says how well the matches agree with each other.
  **Ground-truth RMSE** is the real error against the known transform.
- Pairs from one date are easy: both images come from the same pixels. In
  `synthetic_two_dates` the images are seven weeks apart, which is more realistic.
  Its "truth" also contains the provider's own small misalignment between dates.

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
| `src/satstitch/stretch.py` | percentile contrast stretch |
| `src/satstitch/preprocess.py` | common grid, gray matching copy (cloud mask in Phase 4) |
| `src/satstitch/pairs.py` | footprint overlap and search windows |
| `src/satstitch/matching/` | shared matcher interface and SIFT |
| `src/satstitch/fitting.py` | robust transform fit and pair rejection |
| `src/satstitch/compose.py` | two-image mosaic, tile by tile |
| `src/satstitch/quality.py` | SSIM in the overlap |
| `src/satstitch/export.py` | GeoTIFF, PNG preview, JSON report |
| `src/satstitch/pipeline.py` | runs the stages and saves each result |
| `src/satstitch/cli.py` | command line |
| `evaluation/download_data.py` | downloads the real images |
| `evaluation/synthetic.py` | makes pairs with a known transform |
| `evaluation/metrics.py` | ground-truth RMSE |
| `evaluation/evaluate_pairs.py` | alignment error of every synthetic pair, as CSV |
