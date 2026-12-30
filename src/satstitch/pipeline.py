"""Run the pipeline stages in order and save the result of each one.

What: currently the ingest stage; later phases add the next stages here.
Why save every stage: each step can be checked, and shown, on its own.
"""

from pathlib import Path

from .export import write_preview, write_report
from .ingest import open_images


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
