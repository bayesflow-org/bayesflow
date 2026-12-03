from collections.abc import Callable, Mapping, Sequence

import numpy as np

from ...utils.dict_utils import dicts_to_arrays, compute_test_quantities
from ...utils.ecdf.gamma import gamma_discrepancy, gamma_null_distribution, log_gamma_test
from ...utils.ecdf.ranks import randomized_ranks

__all__ = ["calibration_log_gamma", "gamma_discrepancy", "gamma_null_distribution"]


def calibration_log_gamma(
    estimates: Mapping[str, np.ndarray] | np.ndarray,
    targets: Mapping[str, np.ndarray] | np.ndarray,
    variable_keys: Sequence[str] = None,
    variable_names: Sequence[str] = None,
    test_quantities: dict[str, Callable] = None,
    num_null_draws: int = 1000,
    quantile: float = 0.05,
    rng: np.random.Generator | int = None,
):
    """
    Compute the log gamma discrepancy statistic to test posterior calibration,
    see [1] for additional information.
    Log gamma is log(gamma/gamma_null), where gamma_null is the 5th percentile of the
    null distribution under uniformity of ranks.
    That is, if adopting a hypothesis testing framework,then log_gamma < 0 implies
    a rejection of the hypothesis of uniform ranks at the 5% level.
    This diagnostic is typically more sensitive than the Kolmogorov-Smirnoff test or
    ChiSq test.

    [1] Modrák, M., Moon, A. H., Kim, S., Bürkner, P., Huurre, N., Faltejsková, K., Gelman, A., & Vehtari, A.
    (2025). Simulation-based calibration checking for Bayesian computation: The choice of test quantities
    shapes sensitivity. Bayesian Analysis, 20(2), 461-488. https://doi.org/10.1214/23-BA1404

    Parameters
    ----------
    estimates  : np.ndarray of shape (num_datasets, num_draws, num_variables)
        The random draws from the approximate posteriors over ``num_datasets``
    targets : np.ndarray of shape (num_datasets, num_variables)
        The corresponding ground-truth values sampled from the prior
    variable_keys : Sequence[str], optional (default = None)
       Select keys from the dictionaries provided in estimates and targets.
       By default, select all keys.
    variable_names : Sequence[str], optional (default = None)
        Optional variable names to show in the output.
    test_quantities   : dict or None, optional, default: None
        A dict that maps plot titles to functions that compute
        test quantities based on estimate/target draws.

        The dict keys are automatically added to ``variable_keys``
        and ``variable_names``.
        Test quantity functions are expected to accept a dict of draws with
        shape ``(batch_size, ...)`` as the first (typically only)
        positional argument and return an NumPy array of shape
        ``(batch_size,)``.
        The functions do not have to deal with an additional
        sample dimension, as appropriate reshaping is done internally.
    num_null_draws : int, default 1000
        Number of gamma values simulated under uniformity of ranks to form the null distribution.
        Sets the resolution ``1 / (num_null_draws + 1)`` of the p-values.
    quantile : float in (0, 1), default 0.05
        The quantile from the null distribution to be used as a threshold.
    rng : np.random.Generator or int, optional (default = None)
        Random generator or seed for simulating the null distribution.

    Returns
    -------
    result : dict
        Dictionary containing:

        - "values" : float or np.ndarray
            The log gamma values per variable
        - "p_values" : np.ndarray
            Monte Carlo p-values per variable, ``(1 + #{null <= gamma}) / (1 + num_null_draws)``.
        - "metric_name" : str
            The name of the metric ("Log Gamma").
        - "variable_names" : str
            The (inferred) variable names.
    """

    # Optionally, compute and prepend test quantities from draws
    if test_quantities is not None:
        updated_data = compute_test_quantities(
            targets=targets,
            estimates=estimates,
            variable_keys=variable_keys,
            variable_names=variable_names,
            test_quantities=test_quantities,
        )
        variable_names = updated_data["variable_names"]
        variable_keys = updated_data["variable_keys"]
        estimates = updated_data["estimates"]
        targets = updated_data["targets"]

    samples = dicts_to_arrays(
        estimates=estimates,
        targets=targets,
        variable_keys=variable_keys,
        variable_names=variable_names,
    )

    num_post_draws = samples["estimates"].shape[1]

    # rank statistics
    rng = np.random.default_rng(rng)
    ranks = randomized_ranks(samples["estimates"], samples["targets"], rng)
    log_gammas, p_values = log_gamma_test(ranks, num_post_draws, quantile, num_null_draws, rng)

    output = {
        "values": log_gammas,
        "p_values": p_values,
        "metric_name": "Log Gamma",
        "variable_names": samples["estimates"].variable_names,
    }

    return output
