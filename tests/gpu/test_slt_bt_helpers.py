"""Weight-free helpers of vlt.metrics.backtranslation.slt."""

import numpy as np
import pytest

from vlt.metrics.backtranslation.slt import frechet_distance, scoring_language, to_native_rate


def test_frechet_distance_of_independent_gaussians():
    """Closed form for diagonal covariances: sum (mu_a - mu_b)^2 + (sigma_a - sigma_b)^2."""
    rng = np.random.default_rng(1)
    a, b = rng.normal(0.0, 1.0, size=(200_000, 2)), rng.normal(1.0, 2.0, size=(200_000, 2))
    assert frechet_distance(a, a + [3, -1]) == pytest.approx(10.0, abs=1e-8)
    assert frechet_distance(a, b) == pytest.approx(4.0, rel=2e-2)


def test_frechet_distance_of_rank_deficient_sets_is_finite():
    rng = np.random.default_rng(2)
    assert np.isfinite(frechet_distance(rng.normal(size=(3, 16)), rng.normal(size=(4, 16))))


def test_native_rate_interpolates_rotations_on_the_short_arc():
    features = np.zeros((10, 184), np.float32)
    features[:, 0] = features[:, 130] = np.arange(10) * 0.1  # a rotation angle and an expression
    out = to_native_rate(features, 50.0)
    assert out.shape == (20, 184)
    expected = np.minimum(np.arange(20) / 2, 9) * 0.1
    np.testing.assert_allclose(out[:, [0, 130]], np.stack([expected] * 2, 1), atol=1e-6)
    wrap = np.zeros((2, 184), np.float32)
    wrap[:, 0] = 2.9, -2.9  # slerp takes the short arc through pi, lerp would pass through 0
    assert abs(to_native_rate(wrap, 50.0)[1, 0]) == pytest.approx(np.pi, abs=1e-5)
    assert to_native_rate(features, None) is to_native_rate(features, 25.4) is features
    with pytest.raises(ValueError, match="must be positive"):
        to_native_rate(features, -1.0)


@pytest.mark.parametrize(
    "version, language",
    [
        ("csldaily", "zh"),
        ("CSLDaily", "zh"),
        ("csldaily_v2", "zh"),
        ("phoenix14t", "other"),
        (None, "other"),
    ],
)
def test_scoring_language_matches_upstream_substring_rule(version, language):
    assert scoring_language({"version": version} if version else {}) == language
