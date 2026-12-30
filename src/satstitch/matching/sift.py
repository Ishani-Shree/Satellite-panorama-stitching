"""SIFT matching with Lowe's ratio test.

What: finds distinctive points in each image, describes each one with 128
numbers, and pairs the points whose descriptions are closest.
Why SIFT: it handles changes of scale, rotation and brightness, needs no
training or GPU, and is the standard classical method to compare against.
Why the ratio test: in fields and city blocks many places look alike. A match
is kept only if the best candidate is clearly closer than the second best.
"""

import cv2
import numpy as np

from .base import Matcher, Matches, shrink_mask


class SiftMatcher(Matcher):
    def __init__(self, settings):
        self.settings = settings
        self.detector = cv2.SIFT_create(
            nfeatures=settings.sift.max_features,
            contrastThreshold=settings.sift.contrast_threshold,
            edgeThreshold=settings.sift.edge_threshold,
            # Without this OpenCV places every keypoint 0.25 px off centre.
            enable_precise_upscale=True,
        )

    def match(self, gray_a, valid_a, gray_b, valid_b):
        border = self.settings.border_pixels
        keys_a, desc_a = self.detector.detectAndCompute(gray_a, shrink_mask(valid_a, border))
        keys_b, desc_b = self.detector.detectAndCompute(gray_b, shrink_mask(valid_b, border))
        # The ratio test needs at least two candidates.
        if len(keys_a) == 0 or len(keys_b) < 2:
            return Matches(np.empty((0, 2)), np.empty((0, 2)), np.empty(0))

        good = []
        for best, second in cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2):
            if best.distance < self.settings.sift.ratio * second.distance:
                score = 1 - best.distance / second.distance
                good.append((score, keys_a[best.queryIdx].pt, keys_b[best.trainIdx].pt))

        # Use each point once, best score first. SIFT can describe one point
        # several times, and copies would make the inlier count look too good.
        good.sort(reverse=True)
        used_a, used_b, kept = set(), set(), []
        for score, point_a, point_b in good:
            if point_a not in used_a and point_b not in used_b:
                used_a.add(point_a)
                used_b.add(point_b)
                kept.append((score, point_a, point_b))
        return Matches(
            np.array([k[1] for k in kept], float).reshape(-1, 2),
            np.array([k[2] for k in kept], float).reshape(-1, 2),
            np.array([k[0] for k in kept], float),
        )
