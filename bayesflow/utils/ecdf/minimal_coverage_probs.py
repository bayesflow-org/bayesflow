"""Minimal coverage probabilities for uniform empirical cumulative distribution functions.

Säilynoja, T., Bürkner, P. C., & Vehtari, A. (2022).
Graphical test for discrete uniformity and its applications in goodness-of-fit
evaluation and multiple sample comparison. Statistics and Computing, 32(2), 32.
https://doi.org/10.1007/s11222-022-10090-6
"""

import numpy as np
from scipy.stats import binom as scipy_binomial


def minimal_coverage_from_counts(counts: np.ndarray, n: int, z: np.ndarray) -> np.ndarray:
    """Twice the smallest inclusive binomial tail on the evaluation grid."""
    lower = scipy_binomial.cdf(counts, n, z)
    upper = scipy_binomial.sf(counts - 1, n, z)
    return 2 * np.minimum(lower, upper).min(axis=-1)


def simulate_minimal_coverage(z: np.ndarray, n: int, simulations: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate uniform ECDF counts on a sorted grid in bounded batches."""
    probabilities = np.diff(np.r_[0.0, z, 1.0])
    result = np.empty(simulations)
    # Bound the number of grid cells passed to SciPy in one call.
    batch_size = max(1, 100_000 // len(probabilities))
    for start in range(0, simulations, batch_size):
        batch = result[start : start + batch_size]
        counts = rng.multinomial(n, probabilities, size=len(batch))[:, :-1]
        np.cumsum(counts, axis=1, out=counts)
        batch[:] = minimal_coverage_from_counts(counts, n, z)
    return result
