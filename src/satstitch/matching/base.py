"""The interface that every matcher follows.

What: a matcher takes two gray images with their valid masks and returns
pairs of points that show the same place.
Why: with one interface, SIFT and LightGlue can be swapped in the settings
and compared fairly, because everything around them stays the same.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Matches:
    """Matched points: row i of points_a shows the same place as row i of points_b.

    Points are (x, y), and whole numbers are pixel centres.
    """

    points_a: np.ndarray  # shape (N, 2)
    points_b: np.ndarray  # shape (N, 2)
    scores: np.ndarray    # shape (N,), 0 to 1, higher is better

    def __len__(self):
        return len(self.points_a)

    def shifted(self, offset_a, offset_b):
        """Move the points from window coordinates to full-image coordinates."""
        return Matches(self.points_a + offset_a, self.points_b + offset_b, self.scores)


class Matcher(ABC):
    """Base class of all matchers."""

    @abstractmethod
    def match(self, gray_a, valid_a, gray_b, valid_b):
        """Return the Matches between two 8-bit gray images."""


def shrink_mask(valid, border):
    """Remove pixels close to empty ones, where the edge makes false features.

    The outside of the image counts as empty too.
    """
    kernel = np.ones((2 * border + 1, 2 * border + 1), np.uint8)
    return cv2.erode(valid.astype(np.uint8), kernel,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) * 255
