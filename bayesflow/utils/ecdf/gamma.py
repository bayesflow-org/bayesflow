"""Gamma test of uniform ranks for simulation-based calibration (Modrák et al., 2025)."""

import numpy as np
from scipy.stats import binom


def log_gamma_test(
    ranks: np.ndarray,
    num_post_draws: int,
    quantile: float = 0.05,
    num_null_draws: int = 1000,
    rng: np.random.Generator | int = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Gamma test of uniform ranks [1]. Returns ``log(gamma / gamma_null)``, where ``gamma_null`` is the
    ``quantile`` of the null distribution (negative values reject at that level), and the Monte Carlo
    p-value ``(1 + #{null <= gamma}) / (1 + num_null_draws)``.

    Parameters
    ----------
    ranks : np.ndarray of shape (num_ranks,) or (num_ranks, num_variables)
        Ranks in ``{0, ..., num_post_draws}``, tested per column.
    num_post_draws : int
        Number of posterior draws used to compute the ranks.
    quantile : float in (0, 1), default 0.05
        The quantile of the null distribution used as threshold.
    num_null_draws : int, default 1000
        Number of gamma values simulated under uniformity of ranks.
    rng : np.random.Generator or int, optional (default = None)
        Random generator or seed for simulating the null distribution.

    Returns
    -------
    log_gamma, p_value : np.ndarray
        Arrays of shape ``ranks.shape[1:]``.
    """
    ranks = np.asarray(ranks)
    null_distribution = gamma_null_distribution(ranks.shape[0], num_post_draws, num_null_draws, rng=rng)
    gamma = np.apply_along_axis(gamma_discrepancy, 0, ranks, num_post_draws=num_post_draws)
    log_gamma = np.log(gamma / np.quantile(null_distribution, quantile))
    p_value = (1 + np.sum(null_distribution <= gamma[..., None], axis=-1)) / (1 + num_null_draws)
    return log_gamma, p_value


def gamma_null_distribution(
    num_ranks: int,
    num_post_draws: int = 1000,
    num_null_draws: int = 1000,
    rng: np.random.Generator | int = None,
) -> np.ndarray:
    """
    Computes the distribution of expected gamma values under uniformity of ranks.

    Parameters
    ----------
    num_ranks : int
        Number of ranks to use for each gamma.
    num_post_draws : int, default 1000
        Number of posterior draws that were used to calculate the rank distribution.
    num_null_draws : int, default 1000
        Number of returned gamma values under uniformity of ranks.
    rng : np.random.Generator or int, optional (default = None)
        Random generator or seed.

    Returns
    -------
    result : np.ndarray
        Array of shape (num_null_draws,) containing gamma values under uniformity of ranks.
    """
    rng = np.random.default_rng(rng)
    # Uniform ranks fall into the num_post_draws + 1 values equally often, so the counts of ranks
    # smaller than each value are cumulative sums of multinomial counts
    probabilities = np.full(num_post_draws + 1, 1 / (num_post_draws + 1))
    counts = rng.multinomial(num_ranks, probabilities, size=num_null_draws)
    return _gamma(np.cumsum(counts, axis=1), num_ranks, num_post_draws)


def gamma_discrepancy(ranks: np.ndarray, num_post_draws: int = 100) -> float:
    """
    Quantifies deviation from uniformity by the likelihood of observing the
    most extreme point on the empirical CDF of the given rank distribution
    according to [1] (equation 7).

    [1]  Martin Modrák. Angie H. Moon. Shinyoung Kim. Paul Bürkner. Niko Huurre.
    Kateřina Faltejsková. Andrew Gelman. Aki Vehtari.
    "Simulation-Based Calibration Checking for Bayesian Computation:
    The Choice of Test Quantities Shapes Sensitivity."
    Bayesian Anal. 20 (2) 461 - 488, June 2025. https://doi.org/10.1214/23-BA1404

    Parameters
    ----------
    ranks : array of shape (num_ranks,)
        Empirical rank distribution
    num_post_draws : int, optional, default 100
        Number of posterior draws used to generate ranks.

    Returns
    -------
    result : float
        Gamma discrepancy values for each parameter.
    """
    # observed count of ranks smaller than i, for i = 1, ..., num_post_draws + 1
    R_i = np.searchsorted(np.sort(ranks), np.arange(1, num_post_draws + 2), side="left")
    return float(_gamma(R_i, len(ranks), num_post_draws))


def _gamma(R_i: np.ndarray, num_ranks: int, num_post_draws: int) -> np.ndarray:
    """
    Likelihood of the most extreme point on the empirical CDF of the ranks under uniformity,
    given the counts ``R_i`` of ranks smaller than i along the last axis.
    """
    # expected proportion of ranks smaller than i
    z_i = np.arange(1, num_post_draws + 2) / (num_post_draws + 1)
    bin_1 = binom.cdf(R_i, num_ranks, z_i)
    bin_2 = binom.sf(R_i - 1, num_ranks, z_i)
    return 2 * np.min(np.minimum(bin_1, bin_2), axis=-1)
