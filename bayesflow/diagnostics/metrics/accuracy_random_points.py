from collections.abc import Callable, Mapping, Sequence

import numpy as np

from ...utils.dict_utils import dicts_to_arrays
from ...utils.ecdf.gamma import log_gamma_test
from ...utils.ecdf.ranks import randomized_ranks


def _l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((a - b) ** 2, axis=-1))


def accuracy_random_points(
    estimates: Mapping[str, np.ndarray] | np.ndarray,
    targets: Mapping[str, np.ndarray] | np.ndarray,
    variable_keys: Sequence[str] = None,
    variable_names: Sequence[str] = None,
    references: np.ndarray = None,
    resolution: int = 20,
    standardize: bool = True,
    distance: Callable = None,
    quantile: float = 0.05,
    rng: np.random.Generator = None,
) -> dict:
    """
    Computes the TARP (Test of Accuracy with Random Points) diagnostic.

    TARP is a global diagnostic which checks whether the estimated posteriors
    are calibrated by measuring expected coverage probabilities (ECP) across
    credibility levels [1].

    By default, each dataset uses a random reference from a different dataset.
    The per-dataset ranks are tested for uniformity with the gamma test, as in [3].

    References:
    [1] Lemos et al., 2023, https://proceedings.mlr.press/v202/lemos23a/lemos23a.pdf
    [2] sbi, TARP with ATC, https://github.com/sbi-dev/sbi/blob/main/sbi/diagnostics/tarp.py
    [3] Arruda & Acerbi, 2027, In-context classifier two-sample tests for simulation-based inference

    Parameters
    ----------
    estimates  : np.ndarray or dict[str, np.ndarray]
        The random draws from the approximate posteriors, either as a NumPy array of
        shape (num_datasets, num_draws, num_variables) or as a dictionary mapping variable
        names to arrays, over ``num_datasets``.
    targets : np.ndarray or dict[str, np.ndarray]
        The corresponding ground-truth values sampled from the prior, either as a NumPy
        array of shape (num_datasets, num_variables) or as a dictionary mapping variable
        names to arrays.
    variable_keys : Sequence[str], optional (default = None)
       Select keys from the dictionaries provided in estimates and targets.
       By default, select all keys.
    variable_names : Sequence[str], optional (default = None)
        Optional variable names to show in the output.
    references : np.ndarray, optional (default = None)
        Reference points of shape ``(num_datasets, num_variables)``, e.g. independent
        prior draws. By default, sample one point uniformly from the target and
        draws of each dataset, then cyclically shift these points by a nonzero offset.
    resolution : int, default: 20
        The number of credibility intervals (CIs) to consider
    standardize : bool (default = True)
        Whether to center and scale each parameter using the pooled targets and draws.
    distance : callable, optional (default = L2)
        Distance function accepting two arrays of shape ``(..., D)`` and
        returning distances of shape ``(...,)``. Defaults to Euclidean (L2).
    quantile : float in (0, 1) (default = 0.05)
        The quantile of the gamma null distribution.
    rng : np.random.Generator or int, optional (default = None)
        Random generator or seed for the reference derangement, the randomized coverage
        values and the gamma null distribution.

    Returns
    -------
    result : dict
        Dictionary containing:

        - "values" : float
            Area to curve: signed difference between ECP and the diagonal
            for alpha > 0.5. Values near 0 indicate calibration;
            positive values indicate overdispersion; negative values indicate
            underdispersion.
        - "log_gamma" : float
            Log gamma statistic of the per-dataset TARP ranks, relative to the ``quantile``
            of its null under uniform ranks, see
            :py:func:`~bayesflow.diagnostics.metrics.calibration_log_gamma`.
            Values below 0 reject calibration at the ``quantile`` level.
        - "gamma_pvalue" : float
            Monte Carlo p-value of the gamma test, ``(1 + #{null <= gamma}) / (1 + num_null_draws)``.
            Small values indicate miscalibration.
        - "coverage_values" : np.ndarray
            Coverage value per dataset, of shape ``(num_datasets,)``: the
            randomized fraction of posterior draws closer to the reference than
            the target. Uniform on (0, 1) for a calibrated posterior.
        - "metric_name" : str
            The name of the metric ("TARP").
        - "variable_names" : str
            The (inferred) variable names.
    """
    if distance is None:
        distance = _l2

    samples = dicts_to_arrays(
        estimates=estimates,
        targets=targets,
        variable_keys=variable_keys,
        variable_names=variable_names,
    )

    thetas = samples["targets"]
    posterior_samples = samples["estimates"]
    num_datasets, num_draws, _ = posterior_samples.shape
    if num_draws == 0:
        raise ValueError("TARP requires at least one posterior draw per dataset.")

    rng = np.random.default_rng(rng)
    if standardize:
        pooled = np.concatenate((thetas[:, None], posterior_samples), axis=1)
        mean = pooled.mean(axis=(0, 1))
        std = pooled.std(axis=(0, 1))
        scale = np.where(std == 0, 1, std)
        pooled = (pooled - mean) / scale
        thetas, posterior_samples = pooled[:, 0], pooled[:, 1:]
        if references is not None:
            references = (references - mean) / scale

    if references is None:
        if num_datasets < 2:
            raise ValueError("Pass explicit references when using a single dataset.")
        draw_ids = rng.integers(num_draws + 1, size=num_datasets)
        candidates = np.where(draw_ids[:, None] == 0, thetas, posterior_samples[np.arange(num_datasets), draw_ids - 1])
        references = np.roll(candidates, rng.integers(1, num_datasets), axis=0)

    sample_dists = distance(references[:, None, :], posterior_samples)
    theta_dists = distance(references, thetas)

    # number of posterior samples closer to reference than true theta, ties broken at random
    num_closer = randomized_ranks(sample_dists, theta_dists, rng)
    coverage_values = (num_closer + rng.uniform(size=num_datasets)) / (num_draws + 1)

    hist, alpha_grid = np.histogram(coverage_values, bins=resolution, range=(0.0, 1.0), density=True)

    # empirical CDF via cumsum, prepend 0 to match alpha_grid length
    ecp = np.cumsum(hist) / hist.sum()
    ecp = np.concatenate([[0.0], ecp])

    midindex = alpha_grid.shape[0] // 2
    dalpha = alpha_grid[1] - alpha_grid[0]
    atc = np.sum((ecp[midindex:] - alpha_grid[midindex:]) * dalpha)

    # gamma test: under calibration the ranks are uniform on {0...num_draws}
    log_gamma, gamma_pvalue = log_gamma_test(num_closer, num_draws, quantile, rng=rng)

    variable_names = samples["estimates"].variable_names
    return {
        "values": atc,
        "log_gamma": log_gamma,
        "gamma_pvalue": gamma_pvalue,
        "coverage_values": coverage_values,
        "metric_name": "TARP",
        "variable_names": variable_names,
    }
