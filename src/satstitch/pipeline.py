"""Run the pipeline stages in order and save the result of each one.

What: stitches two images: ingest, preprocess, match, fit, compose, export.
Phase 4 extends this to many images.
Why save every stage: each step can be checked, and shown, on its own.
"""

import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .compose import canvas_transform, make_canvas, mosaic_blocks
from .errors import ImageCountError
from .export import draw_matches, write_geotiff, write_png, write_preview, write_report
from .fitting import apply_transform, fit_transform
from .ingest import open_images, read_window
from .matching import create_matcher
from .pairs import overlap_windows
from .preprocess import matching_copy, to_common_grid
from .quality import overlap_ssim


def describe_image(image):
    """Return the facts about one image that belong in the report."""
    return {
        "file": image.path.name,
        "width": image.width,
        "height": image.height,
        "dtype": image.dtype,
        "crs": image.crs.to_string() if image.crs else None,
        "transform": list(image.transform)[:6],
        "nodata": image.nodata,
        "is_georeferenced": image.is_georeferenced,
    }


def run_ingest(paths, output_dir, config):
    """Check the images, then save a preview of each and a JSON report."""
    stage_dir = Path(output_dir) / "01_ingest"
    images = open_images(paths, config.ingest)
    for number, image in enumerate(images):
        # The number keeps files with the same name in different folders apart.
        write_preview(image.path, stage_dir / f"{number:02d}_{image.path.stem}.png", config)
    write_report(stage_dir / "report.json", {"images": [describe_image(i) for i in images]})
    return images


def match_images(image_a, image_b, stage_dir, config):
    """Match the overlapping parts; points are returned in full-image pixels."""
    window_a, window_b, overlap = overlap_windows(image_a, image_b, config.pairs)
    parts = []
    for name, image, window in (("a", image_a, window_a), ("b", image_b, window_b)):
        rgb, valid = read_window(image, window)
        gray = matching_copy(rgb, valid, config)
        write_png(stage_dir / "02_preprocess" / f"gray_{name}.png", gray)
        parts += [gray, valid]
    matches = create_matcher(config.matching).match(*parts)
    offset_a = np.array([window_a.col_off, window_a.row_off])
    offset_b = np.array([window_b.col_off, window_b.row_off])
    return matches, matches.shifted(offset_a, offset_b), parts[0], parts[2], overlap


def map_position_error(image_a, image_b, b_to_a):
    """How far the matches moved B's centre from its stated map position."""
    if not (image_a.is_georeferenced and image_b.is_georeferenced):
        return None
    centre = np.array([[(image_b.width - 1) / 2, (image_b.height - 1) / 2]])
    # +0.5 and -0.5 convert between pixel centres and pixel corners.
    stated = ~image_a.transform @ (image_b.transform @ tuple(centre[0] + 0.5))
    fitted = apply_transform(b_to_a, centre)[0]
    return float(np.hypot(*(fitted - (np.array(stated) - 0.5))))


def stitch_pair(paths, output_dir, config):
    """Stitch two images and return the report. Stage results are saved."""
    if len(paths) != 2:
        raise ImageCountError(f"Stitching works with exactly 2 images for now, got {len(paths)}")
    start = time.perf_counter()
    runtime = {}

    def finish(stage):
        """Store the time since the previous stage ended."""
        runtime[stage] = time.perf_counter() - start - sum(runtime.values())

    output_dir = Path(output_dir)
    images = run_ingest(paths, output_dir, config)
    finish("ingest")

    images = to_common_grid(images, output_dir / "02_preprocess", config)
    # The reference stays fixed, so prefer an image with a map position.
    images = sorted(images, key=lambda image: not image.is_georeferenced)
    image_a, image_b = images
    finish("preprocess")

    local, matches, gray_a, gray_b, overlap = match_images(image_a, image_b, output_dir, config)
    match_dir = output_dir / "03_matching"
    match_dir.mkdir(parents=True, exist_ok=True)
    np.savez(match_dir / "matches.npz", points_a=matches.points_a,
             points_b=matches.points_b, scores=matches.scores)
    finish("matching")

    fit = fit_transform(matches, config.fitting, config.seed)
    write_png(match_dir / "matches.png", draw_matches(
        gray_a, gray_b, local.points_a, local.points_b, fit.inliers,
        config.export.match_view_lines))
    write_report(output_dir / "04_fitting" / "transform.json", {
        "b_to_a": fit.b_to_a, "a": image_a.path.name, "b": image_b.path.name,
        "convention": "3x3 matrix on (x, y, 1); whole numbers are pixel centres"})
    finish("fitting")

    canvas = make_canvas(image_a, image_b, fit.b_to_a, config.compose)
    crs = image_a.crs if image_a.is_georeferenced else None
    block_size = config.export.block_size
    mosaic = write_geotiff(
        output_dir / "05_mosaic" / "mosaic.tif", canvas.width, canvas.height, image_a.dtype,
        crs, canvas_transform(image_a, canvas),
        mosaic_blocks(image_a, image_b, fit.b_to_a, canvas, block_size), config.export)
    write_preview(mosaic, mosaic.with_suffix(".png"),
                  # The mosaic always stores red, green, blue as bands 1, 2, 3.
                  replace(config, ingest=replace(config.ingest, bands=[1, 2, 3])))
    finish("compose_and_export")

    ssim = overlap_ssim(image_a, image_b, fit.b_to_a, config)
    finish("quality")
    report = {
        "reference": describe_image(image_a), "moved": describe_image(image_b),
        "mosaic": {"file": mosaic, "width": canvas.width, "height": canvas.height,
                   "is_georeferenced": crs is not None},
        "matcher": config.matching.matcher,
        "footprint_overlap": overlap,
        "model": config.fitting.model, "robust_method": fit.method,
        "matches": len(matches), "inliers": int(fit.inliers.sum()),
        "inlier_ratio": fit.inlier_ratio,
        "inlier_residual_rmse_px": fit.inlier_residual_rmse,
        "map_position_correction_px": map_position_error(image_a, image_b, fit.b_to_a),
        "overlap_ssim": ssim,
        "b_to_a": fit.b_to_a,
        "runtime_seconds": runtime | {"total": sum(runtime.values())},
    }
    write_report(output_dir / "report.json", report)
    return report
