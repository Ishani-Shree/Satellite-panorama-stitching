import cv2
import numpy as np
import pytest

from satstitch import fitting
from satstitch.errors import ConfigError, TooFewMatchesError
from satstitch.fitting import apply_transform, fit_transform
from satstitch.matching import create_matcher
from satstitch.matching.base import Matches, shrink_mask
from satstitch.preprocess import matching_copy

TRUE = np.array([[1.02, -0.05, 30.5], [0.04, 0.99, -12.25], [0, 0, 1]])


def fake_matches(good, bad, seed=0, noise=0.2):
    rng = np.random.default_rng(seed)
    points_b = rng.uniform(0, 1000, (good + bad, 2))
    points_a = apply_transform(TRUE, points_b) + rng.normal(0, noise, points_b.shape)
    points_a[good:] = rng.uniform(0, 1000, (bad, 2))
    return Matches(points_a, points_b, np.ones(good + bad))


@pytest.mark.parametrize("model", ["affine", "homography"])
@pytest.mark.parametrize("method", ["USAC_MAGSAC", "RANSAC"])
def test_fit_finds_the_transform_despite_wrong_matches(config, change, model, method):
    settings = change(config.fitting, model=model, method=method)
    fit = fit_transform(fake_matches(300, 200), settings, seed=1)
    corners = np.array([[0, 0], [999, 0], [999, 999], [0, 999]], float)
    error = apply_transform(fit.b_to_a, corners) - apply_transform(TRUE, corners)
    assert np.abs(error).max() < 0.5
    assert 290 <= fit.inliers.sum() <= 310 and fit.method == method


def test_unsupported_method_falls_back_to_ransac(config, change, monkeypatch):
    assert fitting.choose_method(change(config.fitting, method="NOT_A_METHOD")) == "RANSAC"

    def fail(*args, **kwargs):
        raise cv2.error("not supported")
    monkeypatch.setattr(cv2, "estimateAffine2D", fail)
    assert fitting.choose_method(config.fitting) == "RANSAC"


@pytest.mark.parametrize("good, bad, message", [
    (10, 0, "Only 10 matches"), (20, 30, "Pair rejected"), (40, 400, "Pair rejected")])
def test_unreliable_pairs_are_rejected(config, good, bad, message):
    with pytest.raises(TooFewMatchesError, match=message):
        fit_transform(fake_matches(good, bad), config.fitting, seed=1)


def test_fit_is_repeatable(config):
    first, second = (fit_transform(fake_matches(200, 200), config.fitting, 1) for _ in range(2))
    assert np.array_equal(first.b_to_a, second.b_to_a)


def test_sift_has_no_offset(scene, config):
    """In a half-turned copy, x becomes size - 1 - x. An offset would double."""
    valid = np.ones(scene.shape[1:], bool)
    gray = matching_copy(scene, valid, config)
    turned = gray[::-1, ::-1].copy()
    matches = create_matcher(config.matching).match(gray, valid, turned, valid)
    total = matches.points_a + matches.points_b
    assert len(matches) >= 30
    assert np.abs(np.median(total, axis=0) - 299).max() < 0.05
    assert len(np.unique(matches.points_a, axis=0)) == len(matches)


def test_sift_ignores_masked_and_empty_images(scene, config):
    valid = np.ones(scene.shape[1:], bool)
    gray = matching_copy(scene, valid, config)
    left_empty = valid.copy()
    left_empty[:, :150] = False
    matcher = create_matcher(config.matching)
    matches = matcher.match(gray, left_empty, gray, valid)
    assert matches.points_a[:, 0].min() >= 150 + config.matching.border_pixels - 1
    assert len(matcher.match(np.zeros_like(gray), valid, gray, valid)) == 0
    assert len(matcher.match(gray, ~valid, gray, valid)) == 0


def test_shrink_mask_treats_the_outside_as_empty():
    mask = shrink_mask(np.ones((20, 20), bool), 3)
    assert (mask > 0).sum() == 14 * 14 and mask[10, 10] and not mask[2, 10]


def test_unknown_matcher(config, change):
    with pytest.raises(ConfigError, match="Unknown matcher"):
        create_matcher(change(config.matching, matcher="magic"))
