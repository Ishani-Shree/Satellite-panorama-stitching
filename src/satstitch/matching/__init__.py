"""Matchers: different ways to find the same ground point in two images.

create_matcher picks one by its name in the settings. Every matcher follows
the interface in base.py, so the rest of the pipeline does not change.
"""

from ..errors import ConfigError
from .sift import SiftMatcher


def create_matcher(settings):
    """Build the matcher named in the settings."""
    if settings.matcher == "sift":
        return SiftMatcher(settings)
    raise ConfigError(f"Unknown matcher '{settings.matcher}'; available: sift")
