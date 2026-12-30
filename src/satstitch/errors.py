"""Errors that the user can act on.

Why: one shared base class lets the command line and the app show a short
message for expected problems, while real bugs still give a full traceback.
"""


class StitchError(Exception):
    """Base class for every expected problem."""


class ConfigError(StitchError):
    """The settings file is missing, misspelled or has a bad value."""


class UnreadableImageError(StitchError):
    """A file is missing, damaged or not a supported image."""


class BandMismatchError(StitchError):
    """Images do not have the same bands or data type."""


class ImageCountError(StitchError):
    """Too few or too many images were given."""


class NoOverlapError(StitchError):
    """The images do not share enough ground."""


class TooFewMatchesError(StitchError):
    """The images could not be aligned reliably."""
