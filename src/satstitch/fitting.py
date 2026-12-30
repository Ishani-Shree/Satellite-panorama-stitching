"""Fit one transform to the matches and reject unreliable pairs.

What: finds the affine (or homography) that moves points of B onto A.
Why affine: satellites look almost straight down from far away, so shift,
rotation, scale and skew describe the difference well. A homography has two
more parameters that model perspective and can bend the image if data is weak.
Why a robust method: some matches are always wrong. RANSAC tries many small
random samples and keeps the transform that most matches agree with. MAGSAC
improves on it by not depending on one exact error threshold.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .errors import TooFewMatchesError


@dataclass(frozen=True)
class Fit:
    b_to_a: np.ndarray           # 3x3 matrix on (x, y, 1), pixel centres
    inliers: np.ndarray          # True for matches that agree with the transform
    inlier_ratio: float
    inlier_residual_rmse: float  # how well inliers agree; NOT the true error
    method: str                  # the robust method that was really used


def apply_transform(matrix, points):
    """Move (N, 2) points with a 3x3 matrix."""
    moved = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    return moved[:, :2] / moved[:, 2:]


def estimate(points_b, points_a, method, settings):
    """Call OpenCV and return a 3x3 matrix (or None) and the inlier mask."""
    options = {"method": getattr(cv2, method), "ransacReprojThreshold": settings.threshold,
               "maxIters": settings.max_iterations, "confidence": settings.confidence}
    if settings.model == "homography":
        matrix, mask = cv2.findHomography(points_b, points_a, **options)
    else:
        matrix, mask = cv2.estimateAffine2D(points_b, points_a, **options)
        if matrix is not None:
            matrix = np.vstack([matrix, [0, 0, 1]])
    return matrix, mask


def choose_method(settings):
    """Return the configured method, or RANSAC if OpenCV cannot use it here.

    Not every OpenCV version supports the USAC methods for affine transforms,
    so the method is tried on points that have a known, simple answer.
    """
    if not hasattr(cv2, settings.method):
        return "RANSAC"
    grid = np.stack(np.meshgrid(np.arange(8), np.arange(8)), -1).reshape(-1, 2) * 50.0
    try:
        matrix, _ = estimate(grid, grid + 5, settings.method, settings)
    except cv2.error:
        return "RANSAC"
    expected = np.array([[1, 0, 5], [0, 1, 5], [0, 0, 1]])
    works = matrix is not None and np.allclose(matrix, expected, atol=1e-3)
    return settings.method if works else "RANSAC"


def fit_transform(matches, settings, seed):
    """Fit the transform from B to A, or raise an error if it is unreliable."""
    if len(matches) < settings.min_inliers:
        raise TooFewMatchesError(
            f"Only {len(matches)} matches were found; {settings.min_inliers} are needed"
        )
    method = choose_method(settings)
    cv2.setRNGSeed(seed)
    matrix, mask = estimate(matches.points_b, matches.points_a, method, settings)
    if matrix is None:
        raise TooFewMatchesError("No transform agrees with the matches")
    inliers = mask.ravel().astype(bool)
    count, ratio = int(inliers.sum()), float(inliers.mean())
    if count < settings.min_inliers or ratio < settings.min_inlier_ratio:
        raise TooFewMatchesError(
            f"Pair rejected: {count} inliers (minimum {settings.min_inliers}), "
            f"inlier ratio {ratio:.2f} (minimum {settings.min_inlier_ratio})"
        )
    errors = apply_transform(matrix, matches.points_b[inliers]) - matches.points_a[inliers]
    rmse = float(np.sqrt((errors ** 2).sum(axis=1).mean()))
    return Fit(matrix, inliers, ratio, rmse, method)
