"""Checks of the effective spin priors used to remove the PE prior."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import trapezoid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "kde_analysis"))
import priors
import priors_vectorize

AMAX = 0.999
PRIORS = ["chi_effective_prior_from_isotropic_spins", "chi_effective_prior_from_aligned_spins"]


@pytest.mark.parametrize("name", PRIORS)
@pytest.mark.parametrize("q", [0.1, 0.35, 0.7, 0.95])
def test_normalized(name, q):
    x = np.linspace(-1, 1, 20002)
    pdf = getattr(priors_vectorize, name)(np.full_like(x, q), AMAX, x)
    assert np.all(pdf >= 0)
    assert trapezoid(pdf, x) == pytest.approx(1, abs=5e-3)


@pytest.mark.parametrize("name", PRIORS)
def test_vectorized_matches_scalar(name):
    rng = np.random.default_rng(1)
    q, x = rng.uniform(0.05, 0.99, 200), rng.uniform(-0.99, 0.99, 200)
    scalar = [getattr(priors, name)(qi, AMAX, xi)[0] for qi, xi in zip(q, x)]
    np.testing.assert_allclose(getattr(priors_vectorize, name)(q, AMAX, x), scalar, rtol=1e-8)
