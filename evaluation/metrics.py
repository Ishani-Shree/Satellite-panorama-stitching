"""Ground-truth alignment error, for synthetic pairs only.

What: takes points of B, moves them with the estimated and with the true
transform, and measures the distance between the two results in pixels of A.
Why: this is the real alignment error. The inlier residual RMSE only says how
well the matches agree with each other, and can be small when the answer is
wrong.
"""

import numpy as np

from satstitch.fitting import apply_transform


def ground_truth_rmse(b_to_a, true_a_to_b, size_a, size_b, points_per_side=50):
    """Return the RMSE inside the overlap and over the whole of image B.

    size_a and size_b are (width, height). The whole-image error is normally
    larger, because outside the overlap there are no matches to hold B in place.
    """
    x = np.linspace(0, size_b[0] - 1, points_per_side)
    y = np.linspace(0, size_b[1] - 1, points_per_side)
    points_b = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    true_a = apply_transform(np.linalg.inv(true_a_to_b), points_b)
    squared = ((apply_transform(b_to_a, points_b) - true_a) ** 2).sum(axis=1)
    limit = np.array(size_a) - 1
    inside = ((true_a >= 0) & (true_a <= limit)).all(axis=1)
    overlap = float(np.sqrt(squared[inside].mean())) if inside.any() else float("nan")
    return {"overlap": overlap, "whole_image": float(np.sqrt(squared.mean()))}
