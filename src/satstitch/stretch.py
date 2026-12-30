"""Percentile contrast stretch from any data type to 8-bit.

What: maps the 2nd to 98th percentile of each band to 0-255.
Why percentiles: satellite scenes have a few very bright pixels (roofs,
clouds). Stretching from minimum to maximum would leave the rest almost
black, while percentiles ignore those extremes.

It has its own file because both the matching copies and the previews use it.
"""

import numpy as np


def percentile_stretch(bands, valid, settings):
    """Stretch each band to 0-255 using percentiles of its valid pixels."""
    result = np.zeros(bands.shape, dtype=np.uint8)
    if not valid.any():
        return result
    percentiles = [settings.low_percentile, settings.high_percentile]
    for index, band in enumerate(bands):
        low, high = np.percentile(band[valid], percentiles)
        # A flat band has high == low; the 1e-9 avoids dividing by zero.
        scaled = (band.astype(np.float32) - low) / max(high - low, 1e-9)
        result[index] = np.round(np.clip(scaled, 0, 1) * 255)
        result[index][~valid] = 0
    return result
