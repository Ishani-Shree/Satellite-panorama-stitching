"""Stitch synthetic pairs and compare the result with the true transform.

What: runs the normal pipeline on every pair folder and writes one CSV row
per pair. A rejected pair is written as a failure, not left out.
Why: this is the source of every alignment number used in the report.

Run: python -m evaluation.evaluate_pairs data/synthetic data/synthetic_two_dates
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from satstitch.config import load_config
from satstitch.errors import StitchError
from satstitch.pipeline import stitch_pair

from .metrics import ground_truth_rmse

COLUMNS = ["dataset", "pair", "matcher", "status", "true_overlap", "matches", "inliers",
           "inlier_ratio", "inlier_residual_rmse_px", "ground_truth_rmse_overlap_px",
           "ground_truth_rmse_whole_image_px", "overlap_ssim", "runtime_seconds"]


def evaluate_pair(folder, output_dir, config):
    """Stitch one pair and return its CSV row."""
    truth = json.loads((folder / "pair.json").read_text(encoding="utf-8"))
    row = dict.fromkeys(COLUMNS, "")
    row.update(dataset=folder.parent.name, pair=folder.name, matcher=config.matching.matcher,
               true_overlap=round(truth["overlap"], 4))
    try:
        report = stitch_pair([folder / "a.tif", folder / "b.tif"], output_dir, config)
    except StitchError as error:
        row["status"] = f"failed: {error}"
        return row
    sizes = [(report[k]["width"], report[k]["height"]) for k in ("reference", "moved")]
    rmse = ground_truth_rmse(report["b_to_a"], np.array(truth["a_to_b"]), *sizes)
    row.update(
        status="ok", matches=report["matches"], inliers=report["inliers"],
        inlier_ratio=round(report["inlier_ratio"], 4),
        inlier_residual_rmse_px=round(report["inlier_residual_rmse_px"], 4),
        ground_truth_rmse_overlap_px=round(rmse["overlap"], 4),
        ground_truth_rmse_whole_image_px=round(rmse["whole_image"], 4),
        overlap_ssim=round(report["overlap_ssim"], 4),
        runtime_seconds=round(report["runtime_seconds"]["total"], 2))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="+", help="folders made by evaluation.synthetic")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="outputs/evaluation")
    args = parser.parse_args()
    config, output = load_config(args.config), Path(args.output)
    rows = []
    for dataset in args.datasets:
        for truth_file in sorted(Path(dataset).glob("*/pair.json")):
            folder = truth_file.parent
            row = evaluate_pair(folder, output / folder.parent.name / folder.name, config)
            rows.append(row)
            print(f"{row['dataset']}/{row['pair']}: {row['status']}, "
                  f"inliers {row['inliers']}, residual {row['inlier_residual_rmse_px']} px, "
                  f"ground truth {row['ground_truth_rmse_overlap_px']} px in the overlap, "
                  f"{row['ground_truth_rmse_whole_image_px']} px over all of B")
    if not rows:
        parser.error("no pair.json files found in the given folders")
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "pairs.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Table saved in {output / 'pairs.csv'}")


if __name__ == "__main__":
    main()
