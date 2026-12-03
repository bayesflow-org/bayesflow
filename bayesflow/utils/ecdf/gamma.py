"""Gamma test of uniform ranks for simulation-based calibration (Modrák et al., 2025)."""

import numpy as np
from .minimal_coverage_probs import minimal_coverage_from_counts, simulate_minimal_coverage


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
    z = np.arange(1, num_post_draws + 2) / (num_post_draws + 1)
    return simulate_minimal_coverage(z, num_ranks, num_null_draws, np.random.default_rng(rng))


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
    edges = np.arange(1, num_post_draws + 2)
    counts = np.searchsorted(np.sort(ranks), edges, side="left")
    return float(minimal_coverage_from_counts(counts, len(ranks), edges / (num_post_draws + 1)))
