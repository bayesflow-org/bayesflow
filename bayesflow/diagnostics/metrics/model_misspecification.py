"""Batch comparisons and individual diagnostic scores for observed datasets.

The original batch comparisons retain their scalar statistics. The per-dataset
diagnostics fit reference quantities once and score individual summary vectors.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import numpy as np
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist, pdist

import keras

from bayesflow.estimators import BasicEstimator, Estimator
from bayesflow.metrics.functional import maximum_mean_discrepancy
from bayesflow.networks import InferenceNetwork
from bayesflow.types import Tensor


def bootstrap_comparison(
    observed_samples: np.ndarray,
    reference_samples: np.ndarray,
    comparison_fn: Callable[[Tensor, Tensor], Tensor],
    num_null_samples: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the distance between observed and reference samples and generates a distribution of null sample
    distances by bootstrapping for hypothesis testing.

    Parameters
    ----------
    observed_samples : np.ndarray
        Observed samples, shape (num_observed, ...).
    reference_samples : np.ndarray
        Reference samples, shape (num_reference, ...).
    comparison_fn : Callable[[Tensor, Tensor], Tensor]
        Function to compute the distance metric.
    num_null_samples : int
        Number of null samples to generate for hypothesis testing. Default is 100.

    Returns
    -------
    distance_observed : np.ndarray
        A scalar NumPy array containing the distance between observed and reference samples.
    distance_null : np.ndarray
        A distribution of distance values under the null hypothesis.

    Raises
    ------
    ValueError
        - If the number of number of observed samples exceeds the number of reference samples
        - If the shapes of observed and reference samples do not match on dimensions besides the first one.
    """
    observed_samples = np.asarray(observed_samples)
    reference_samples = np.asarray(reference_samples)

    num_observed = observed_samples.shape[0]
    num_reference = reference_samples.shape[0]

    if observed_samples.shape[1:] != reference_samples.shape[1:]:
        raise ValueError(
            f"Expected observed and reference samples to have the same shape, "
            f"but got {observed_samples.shape[1:]} != {reference_samples.shape[1:]}."
        )

    dtype = keras.config.floatx()
    observed_samples = keras.ops.convert_to_tensor(observed_samples, dtype=dtype)
    reference_samples = keras.ops.convert_to_tensor(reference_samples, dtype=dtype)

    distance_observed = comparison_fn(observed_samples, reference_samples)
    distance_observed = keras.ops.convert_to_numpy(distance_observed)

    if distance_observed.ndim != 0:
        raise ValueError(f"Expected comparison_fn to return a scalar, but got shape {distance_observed.shape}.")

    distance_null_samples = np.empty(num_null_samples, dtype=distance_observed.dtype)
    for i in range(num_null_samples):
        bootstrap_indices = np.random.randint(num_reference, size=num_observed)
        bootstrap_samples = keras.ops.take(reference_samples, bootstrap_indices, axis=0)
        distance_null = comparison_fn(bootstrap_samples, reference_samples)
        distance_null_samples[i] = keras.ops.convert_to_numpy(distance_null)

    return distance_observed, distance_null_samples


def summary_space_comparison(
    observed_data: Mapping[str, np.ndarray],
    reference_data: Mapping[str, np.ndarray],
    estimator: BasicEstimator,
    num_null_samples: int = 100,
    comparison_fn: Callable = maximum_mean_discrepancy,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the distance between observed and reference data in the summary space and
    generates a distribution of distance values under the null hypothesis to assess model misspecification.

    By default, the Maximum Mean Discrepancy (MMD) is used as a distance function.

    [1] M. Schmitt, P.-C. Bürkner, U. Köthe, and S. T. Radev, "Detecting model misspecification in amortized Bayesian
    inference with neural networks," arXiv e-prints, Dec. 2021, Art. no. arXiv:2112.08866.
    URL: https://arxiv.org/abs/2112.08866

    Parameters
    ----------
    observed_data : dict[str, np.ndarray]
        Dictionary of observed data as NumPy arrays, which will be preprocessed by the estimator's adapter and passed
        through its summary network.
    reference_data : dict[str, np.ndarray]
        Dictionary of reference data as NumPy arrays, which will be preprocessed by the estimator's adapter and passed
        through its summary network.
    estimator : BasicEstimator
        An instance of :py:class:`~bayesflow.estimators.BasicEstimator` used to compute summary statistics
        from the data.
    num_null_samples : int, optional
        Number of null samples to generate for hypothesis testing. Default is 100.
    comparison_fn : Callable, optional
        Distance function to compare the data in the summary space.
    **kwargs : dict
        Additional keyword arguments for the adapter and sampling process.

    Returns
    -------
    distance_observed : np.ndarray
        A scalar NumPy array containing the MMD value between observed and reference summaries.
    distance_null : np.ndarray
        A distribution of MMD values under the null hypothesis.

    Raises
    ------
    ValueError
        If estimator is not an instance of BasicEstimator or does not have a summary network.
    """

    if not isinstance(estimator, BasicEstimator):
        raise ValueError("The estimator must be an instance of BasicEstimator.")

    if not hasattr(estimator, "summary_network") or estimator.summary_network is None:
        comparison_fn_name = (
            "bayesflow.metrics.functional.maximum_mean_discrepancy"
            if comparison_fn is maximum_mean_discrepancy
            else comparison_fn.__name__
        )
        raise ValueError(
            "The estimator must have a summary network. If you have manually crafted summary "
            "statistics, or want to compare raw data and not summary statistics, please use the "
            f"`bootstrap_comparison` function with `comparison_fn={comparison_fn_name}` on the respective arrays."
        )

    observed_summaries = estimator.summarize(observed_data)
    reference_summaries = estimator.summarize(reference_data)

    distance_observed, distance_null = bootstrap_comparison(
        observed_samples=observed_summaries,
        reference_samples=reference_summaries,
        comparison_fn=comparison_fn,
        num_null_samples=num_null_samples,
    )

    return distance_observed, distance_null


def mahalanobis_distance(observed_samples: np.ndarray, reference_samples: np.ndarray) -> np.ndarray:
    """Computes the mean Mahalanobis distance of the observed samples to the distribution of the reference samples.

    Like :py:func:`~bayesflow.metrics.functional.maximum_mean_discrepancy`, it can be passed as ``comparison_fn`` to
    :py:func:`bootstrap_comparison` and :py:func:`summary_space_comparison`. The Mahalanobis distance in summary
    space follows [1]. Trailing dimensions are flattened. The covariance is inverted with the pseudo-inverse, so
    deviations along directions in which the reference samples do not vary (e.g., constant or collinear dimensions)
    do not contribute to the distance.

    [1] Li, C., Vehtari, A., Bürkner, P.-C., Radev, S. T., Acerbi, L., & Schmitt, M. (2024). Amortized Bayesian
    workflow. arXiv:2409.04332.

    Parameters
    ----------
    observed_samples : np.ndarray
        Observed samples, shape (num_observed, ...).
    reference_samples : np.ndarray
        Reference samples used to estimate the mean and covariance, shape (num_reference, ...).

    Returns
    -------
    distance : np.ndarray
        A scalar NumPy array containing the mean Mahalanobis distance (not squared) of the observed samples.

    Raises
    ------
    ValueError
        If the shapes of observed and reference samples do not match on dimensions besides the first one.

    Examples
    --------
    >>> distance_observed, distance_null = bf.diagnostics.summary_space_comparison(
    ...     observed_data, reference_data, estimator, comparison_fn=bf.diagnostics.mahalanobis_distance
    ... )
    """
    observed_samples = keras.ops.convert_to_numpy(observed_samples)
    reference_samples = keras.ops.convert_to_numpy(reference_samples)

    if observed_samples.shape[1:] != reference_samples.shape[1:]:
        raise ValueError(
            f"Expected observed and reference samples to have the same shape, "
            f"but got {observed_samples.shape[1:]} != {reference_samples.shape[1:]}."
        )

    observed_samples = observed_samples.reshape(observed_samples.shape[0], -1)
    reference_samples = reference_samples.reshape(reference_samples.shape[0], -1)

    mean = np.mean(reference_samples, axis=0)
    covariance = np.atleast_2d(np.cov(reference_samples, rowvar=False))
    centered = observed_samples - mean

    return np.mean(_l2_distances(centered, np.linalg.pinv(covariance, hermitian=True)))


def _l2_distances(centered, precision):
    squared = np.einsum("ni,ij,nj->n", centered, precision, centered)
    return np.sqrt(np.maximum(squared, 0.0))


def _summaries(samples, name, num_features=None):
    """Check that the first axis indexes datasets and the second indexes summary features."""
    values = np.asarray(samples)
    # NumPy reports bfloat16 as kind "V", which also includes structured arrays.
    is_real = values.dtype.kind in "iuf" or values.dtype.name == "bfloat16"
    if values.ndim != 2 or 0 in values.shape or not is_real:
        raise ValueError(f"{name} must be a non-empty, real numeric array of shape (num_datasets, num_features).")
    if num_features is not None and values.shape[1] != num_features:
        raise ValueError(f"Expected {num_features} features in {name}, got {values.shape[1]}.")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain only finite values.")
    return values.astype(np.float64, copy=False)


def fit_summary_diagnostic(
    reference_samples: np.ndarray,
    *,
    method: str = "mahalanobis",
    **kwargs,
) -> Callable[[np.ndarray], np.ndarray]:
    """Fit a per-dataset diagnostic once and return a reusable scoring function.

    Parameters
    ----------
    reference_samples : np.ndarray
        Reference summaries of shape (num_reference, num_features), with at least two rows.
    method : str, optional
        Diagnostic to fit, one of ``"mahalanobis"`` (default), ``"mmd"`` or ``"density"``.
    **kwargs
        Method-specific options, as in :func:`mahalanobis_scores`, :func:`mmd_scores` or :func:`density_scores`.

    Returns
    -------
    callable
        Maps summaries of shape (num_datasets, num_features) to scores of shape (num_datasets,).
        The same fitted reference is used for every call.

    Notes
    -----
    For ``method="density"``, a supplied network is trained in place. Use a fresh
    network for each fit. Retraining it changes the scores returned by this callable.

    Examples
    --------
    Fit once and reuse the calibration offset and threshold for both batches.

    >>> rng = np.random.default_rng(42)
    >>> reference, calibration, first, second = [rng.normal(size=(n, 3)) for n in (200, 150, 6, 4)]
    >>> score = bf.diagnostics.fit_summary_diagnostic(reference, method="mmd")
    >>> calibration_scores = score(calibration)
    >>> offset = calibration_scores.mean()
    >>> threshold = np.quantile(calibration_scores - offset, 0.95)
    >>> flags = [score(batch) - offset > threshold for batch in (first, second)]
    >>> [batch_flags.shape for batch_flags in flags]
    [(6,), (4,)]
    """
    reference = _summaries(reference_samples, "reference_samples").copy()
    if len(reference) < 2:
        raise ValueError("At least two reference summaries are required.")
    if method == "mahalanobis":
        compute = _fit_mahalanobis(reference, **kwargs)
    elif method == "mmd":
        compute = _fit_mmd(reference, **kwargs)
    elif method == "density":
        compute = _fit_density(reference, **kwargs)
    else:
        raise ValueError(f"Unknown diagnostic method: {method!r}.")

    num_features = reference.shape[1]

    def score(samples):
        x = _summaries(samples, "samples", num_features)
        values = np.asarray(compute(x), dtype=np.float64)
        if values.shape != (len(x),) or not np.all(np.isfinite(values)):
            raise ValueError(f"Expected one finite diagnostic score per dataset, got shape {values.shape}.")
        return values

    return score


def _score_samples(observed_samples, reference_samples, **options):
    """Check both inputs before fitting a potentially expensive diagnostic."""
    reference = _summaries(reference_samples, "reference_samples")
    observed = _summaries(observed_samples, "observed_samples", reference.shape[1])
    score = fit_summary_diagnostic(reference, **options)
    return score(observed)


def _ledoit_wolf(centered):
    """Shrink the maximum-likelihood covariance towards a scaled identity (Ledoit and Wolf, 2004)."""
    n, d = centered.shape
    empirical = centered.T @ centered / n
    target = np.eye(d) * (np.trace(empirical) / d)
    delta = np.sum((empirical - target) ** 2)
    if delta == 0:
        return empirical
    # Mean squared error of the covariance estimate, without forming n outer products.
    squared_norms = np.sum(centered**2, axis=1)
    beta = (np.mean(squared_norms**2) - np.sum(empirical**2)) / n
    shrinkage = np.clip(beta / delta, 0.0, 1.0)
    return (1.0 - shrinkage) * empirical + shrinkage * target


def _fit_mahalanobis(reference, *, norm="l2", covariance="empirical"):
    if norm not in ("l2", "linf"):
        raise ValueError("norm must be 'l2' or 'linf'.")

    mean = reference.mean(axis=0)
    if covariance == "empirical":
        cov = np.atleast_2d(np.cov(reference, rowvar=False))
    elif covariance == "ledoit_wolf":
        cov = _ledoit_wolf(reference - mean)
    else:
        raise ValueError("covariance must be 'empirical' or 'ledoit_wolf'.")

    # Check rank in correlation space so feature units do not determine the cutoff.
    scale = np.sqrt(np.diag(cov))
    try:
        if np.any(scale == 0):
            raise np.linalg.LinAlgError("A feature has zero variance.")
        corr = cov / scale[:, None] / scale[None, :]
        if np.linalg.matrix_rank(corr, hermitian=True) < len(scale):
            raise np.linalg.LinAlgError("The correlation matrix is rank deficient.")
        chol = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError as error:
        if norm == "linf":
            raise ValueError("Cholesky whitening requires a positive definite covariance.") from error
        # A pseudoinverse in correlation space would change the distance off the reference subspace.
        precision = np.linalg.pinv(cov, hermitian=True)
        return lambda x: _l2_distances(x - mean, precision)

    order = 2 if norm == "l2" else np.inf

    def score(x):
        standardized = (x - mean) / scale
        whitened = solve_triangular(chol, standardized.T, lower=True)
        return np.linalg.norm(whitened, ord=order, axis=0)

    return score


def mahalanobis_scores(
    observed_samples: np.ndarray,
    reference_samples: np.ndarray,
    *,
    norm: Literal["l2", "linf"] = "l2",
    covariance: Literal["empirical", "ledoit_wolf"] = "empirical",
) -> np.ndarray:
    """Compute one distance per dataset from the center of the reference summaries.

    Parameters
    ----------
    observed_samples, reference_samples : np.ndarray
        Two-dimensional arrays with one row per dataset and matching summary dimensions.
    norm : {"l2", "linf"}, optional
        Euclidean norm or largest absolute coordinate after lower Cholesky whitening.
        The latter can depend on feature order. If the covariance is numerically singular
        after rescaling, ``"l2"`` uses the pseudoinverse of the original covariance and
        ``"linf"`` raises a ValueError.
    covariance : {"empirical", "ledoit_wolf"}, optional
        Sample covariance (divisor n - 1) or Ledoit-Wolf shrinkage towards a scaled identity.

    Returns
    -------
    np.ndarray
        Distances of shape (num_observed,). For well-conditioned sample covariances,
        the default scores average to :func:`mahalanobis_distance` up to rounding.
        With very different feature scales, the batch function's pseudoinverse can
        discard directions that the per-dataset scores retain.
    """
    return _score_samples(observed_samples, reference_samples, method="mahalanobis", norm=norm, covariance=covariance)


def summary_space_diagnostics(
    observed_samples: np.ndarray | Mapping[str, np.ndarray],
    reference_samples: np.ndarray | Mapping[str, np.ndarray],
    calibration_samples: np.ndarray | Mapping[str, np.ndarray] | None = None,
    *,
    method: str = "mahalanobis",
    estimator: Estimator | None = None,
    num_null_samples: int = 100,
    quantiles: Sequence[float] | None = (0.05, 0.95),
    center: bool = False,
    seed: int | None = None,
    **kwargs,
) -> dict:
    """Score each observed dataset and calibrate the scores against the same fitted reference.

    Each call fits a new diagnostic, including training the network for ``method="density"``.
    To reuse calibration quantiles across batches, use :func:`fit_summary_diagnostic`
    and keep the same scorer and centering offset.

    Parameters
    ----------
    observed_samples, reference_samples : np.ndarray or mapping
        Summary matrices of shape (num_datasets, num_features). When an estimator is supplied,
        pass the corresponding raw data dictionaries instead.
    calibration_samples : np.ndarray or mapping, optional
        Independently simulated or held-out datasets under the assumed
        model. If omitted, bootstrap calibration is used.
    method : str, optional
        Diagnostic passed to :func:`fit_summary_diagnostic`.
    estimator : Estimator, optional
        A trained estimator with a callable ``summarize`` method. Pass raw data mappings
        for all supplied splits. Omit ``estimator`` for precomputed summary matrices.
    num_null_samples : int, optional
        Number of bootstrap scores. Ignored when calibration samples are supplied.
    quantiles : sequence of float or None, optional
        Quantile levels in [0, 1], returned in the requested order. Pass None to omit computation.
    center : bool, optional
        Subtract the calibration mean from both sets of scores before computing quantiles.
    seed : int, optional
        Local bootstrap seed. Does not seed model training or bandwidth estimation.
    **kwargs
        Options for the selected diagnostic. For ``method="density"``, pass a fresh
        ``network`` to train on the reference summaries, or omit it to use a new
        ``CouplingFlow``. See :func:`density_scores` for training options.

    Returns
    -------
    dict
        ``scores`` and ``calibration_scores`` are one-dimensional arrays. ``quantiles`` contains the
        requested calibration quantiles or None. ``offset`` is the subtracted mean or zero.
        ``calibration_method`` records ``"independent"`` or ``"bootstrap"``.

    Raises
    ------
    ValueError
        If the estimator cannot summarize the data, the input format does not match
        the estimator setting, or the summaries or calibration options are invalid.

    Notes
    -----
    When calibration samples are not provided, the reference samples are
    resampled with replacement to approximate the null distribution of
    individual diagnostic scores.

    Since the reference samples are also used to fit the diagnostic,
    bootstrap calibration may yield optimistic thresholds. Independent
    calibration samples are preferable when additional simulations are
    available.

    Examples
    --------
    >>> rng = np.random.default_rng(42)
    >>> observed, reference, calibration = [rng.normal(size=(n, 3)) for n in (10, 200, 150)]
    >>> result = bf.diagnostics.summary_space_diagnostics(observed, reference, calibration)
    >>> result["scores"].shape
    (10,)
    """
    if quantiles is not None:
        quantiles = np.asarray(quantiles, dtype=float)
        if quantiles.ndim != 1 or quantiles.size == 0 or not np.all((0 <= quantiles) & (quantiles <= 1)):
            raise ValueError("quantiles must be a non-empty sequence of probabilities in [0, 1].")

    if estimator is not None and not callable(getattr(estimator, "summarize", None)):
        raise ValueError("estimator must provide a callable summarize() method. Omit it for precomputed summaries.")

    def summarize(samples, name, num_features=None):
        if estimator is not None:
            if not isinstance(samples, Mapping):
                raise ValueError(
                    f"{name} must be a raw data mapping when estimator is provided. "
                    "Omit estimator for precomputed summaries."
                )
            samples = estimator.summarize(samples)
        elif isinstance(samples, Mapping):
            raise ValueError(f"{name} is a mapping. Provide an estimator or pass precomputed summary matrices.")
        return _summaries(samples, name, num_features)

    reference = summarize(reference_samples, "reference_samples")
    observed = summarize(observed_samples, "observed_samples", reference.shape[1])
    if calibration_samples is None:
        _check_count(num_null_samples, "num_null_samples")
        indices = np.random.default_rng(seed).integers(len(reference), size=num_null_samples)
        calibration = reference[indices]
        calibration_method = "bootstrap"
    else:
        calibration = summarize(calibration_samples, "calibration_samples", reference.shape[1])
        calibration_method = "independent"

    score = fit_summary_diagnostic(reference, method=method, **kwargs)
    calibration_scores = score(calibration)
    offset = float(calibration_scores.mean()) if center else 0.0
    calibration_scores = calibration_scores - offset
    return {
        "scores": score(observed) - offset,
        "calibration_scores": calibration_scores,
        "quantiles": np.quantile(calibration_scores, quantiles) if quantiles is not None else None,
        "offset": offset,
        "calibration_method": calibration_method,
    }


def _check_count(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _median_bandwidth_squared(reference, max_pairs, seed):
    """Estimate a fixed RBF scale using reference pairs only."""
    n = len(reference)
    if n * (n - 1) // 2 <= max_pairs:
        distances = pdist(reference, metric="sqeuclidean")
    else:
        rng = np.random.default_rng(seed)
        i = rng.integers(n, size=max_pairs)
        j = rng.integers(n - 1, size=max_pairs)
        j += j >= i
        distances = np.empty(max_pairs)
        for start in range(0, max_pairs, 4096):
            block = slice(start, start + 4096)
            delta = reference[i[block]] - reference[j[block]]
            distances[block] = np.einsum("ij,ij->i", delta, delta)
    positive = distances[distances > 0]
    return float(np.median(positive)) if positive.size else 1.0


def _fit_mmd(
    reference,
    *,
    kernel="rbf",
    bandwidth=None,
    scales=None,
    chunk_size=512,
    max_pairs=500000,
    bandwidth_seed=2025,
):
    _check_count(chunk_size, "chunk_size")
    _check_count(max_pairs, "max_pairs")
    if kernel == "rbf":
        if scales is not None:
            raise ValueError("scales applies only to the IMQ kernel.")
        if bandwidth is None:
            bandwidth2 = _median_bandwidth_squared(reference, max_pairs, bandwidth_seed)
        else:
            if not np.isscalar(bandwidth) or np.asarray(bandwidth).dtype.kind not in "iuf" or bandwidth <= 0:
                raise ValueError("bandwidth must be finite and positive.")
            bandwidth = float(bandwidth)
            bandwidth2 = bandwidth * bandwidth
        if not 0 < bandwidth2 < np.inf:
            raise ValueError("The squared bandwidth must be finite and positive.")

        def kernel_gap(dist2):
            return -np.expm1(-0.5 * dist2 / bandwidth2)

    elif kernel in ("imq", "inverse_multiquadratic"):
        if bandwidth is not None:
            raise ValueError("bandwidth applies only to the RBF kernel.")
        scales = np.logspace(-6, 6, 11) if scales is None else np.array(scales, dtype=float)
        if scales.ndim != 1 or scales.size == 0 or not np.all(np.isfinite(scales) & (scales > 0)):
            raise ValueError("scales must be a non-empty sequence of finite positive numbers.")

        def kernel_gap(dist2):
            # Evaluate t / (t + c) with the correct limits at t = 0 and t = infinity.
            with np.errstate(divide="ignore", over="ignore"):
                return sum(1.0 / (1.0 + scale / dist2) for scale in scales)

    else:
        raise ValueError("kernel must be 'rbf', 'imq' or 'inverse_multiquadratic'.")

    def mean_gap(x):
        means = np.zeros(len(x))
        for i in range(0, len(x), chunk_size):
            block = x[i : i + chunk_size]
            for j in range(0, len(reference), chunk_size):
                dist2 = cdist(block, reference[j : j + chunk_size], metric="sqeuclidean")
                means[i : i + chunk_size] += kernel_gap(dist2).sum(axis=1)
        return means / len(reference)

    # Both kernels have constant diagonals. Accumulate k(x, x) - k(x, y) directly
    # to avoid cancellation when the kernel values are close to the diagonal.
    reference_gap = mean_gap(reference).mean()

    def score(x):
        squared = 2 * mean_gap(x) - reference_gap
        return np.sqrt(np.maximum(squared, 0.0))

    return score


def mmd_scores(
    observed_samples: np.ndarray,
    reference_samples: np.ndarray,
    *,
    kernel: Literal["rbf", "imq", "inverse_multiquadratic"] = "rbf",
    bandwidth: float | None = None,
    scales: Sequence[float] | None = None,
    chunk_size: int = 512,
    max_pairs: int = 500_000,
    bandwidth_seed: int | None = 2025,
) -> np.ndarray:
    r"""Compute the MMD from each singleton to the empirical reference distribution.

    Parameters
    ----------
    observed_samples, reference_samples : np.ndarray
        Two-dimensional arrays with one row per dataset and matching summary dimensions.
    kernel : {"rbf", "imq", "inverse_multiquadratic"}, optional
        Gaussian RBF or inverse multiquadratic (IMQ) kernel.
    bandwidth : float, optional
        RBF bandwidth :math:`h` in :math:`\exp(-\|x-y\|^2/(2h^2))`. By default, use the median
        positive squared reference distance for :math:`h^2`, or 1 if there is no positive distance.
        Both the bandwidth and its square must be finite and positive.
    scales : sequence of float, optional
        IMQ scales :math:`c` in :math:`\sum_c c/(c+\|x-y\|^2)`. Defaults to 11 logarithmically
        spaced values from 1e-6 to 1e6. Each scale contributes one to the kernel diagonal.
    chunk_size : int, optional
        Maximum number of rows along each axis of a kernel block.
    max_pairs : int, optional
        Above this many distinct index pairs, estimate the RBF bandwidth from this many
        random pairs with replacement, excluding self-pairs.
    bandwidth_seed : int, optional
        Seed for sampling reference pairs when needed.

    Returns
    -------
    np.ndarray
        Nonnegative MMD values of shape (num_observed,). The reference term includes
        diagonal entries. The square root is taken after clipping roundoff below zero.
    """
    return _score_samples(
        observed_samples,
        reference_samples,
        method="mmd",
        kernel=kernel,
        bandwidth=bandwidth,
        scales=scales,
        chunk_size=chunk_size,
        max_pairs=max_pairs,
        bandwidth_seed=bandwidth_seed,
    )


def _fit_density(reference, *, network=None, epochs=50, batch_size=128, optimizer="adam", callbacks=None, verbose=0):
    """Fit one unconditional density model on the reference summaries and return its NLL scorer."""
    from bayesflow.datasets import OfflineDataset
    from bayesflow.networks import CouplingFlow

    _check_count(epochs, "epochs")
    _check_count(batch_size, "batch_size")
    if network is None:
        if reference.shape[1] < 2:
            raise ValueError("The default coupling flow needs at least two features. Supply a suitable network.")
        network = CouplingFlow()
    elif not callable(getattr(network, "log_prob", None)):
        raise ValueError("network must provide a callable log_prob() method.")

    # Subtract the same offset before casting so large shifts do not erase small differences.
    reference_mean = reference.mean(axis=0, dtype=np.float64)

    def data(x):
        return {"inference_variables": (x - reference_mean).astype(keras.config.floatx(), copy=False)}

    dataset = OfflineDataset(data=data(reference), batch_size=batch_size, adapter=None)
    model = BasicEstimator(inference_network=network, standardize="inference_variables")
    model.compile(optimizer=optimizer)
    model.fit(dataset=dataset, epochs=epochs, callbacks=callbacks, verbose=verbose)

    def score(x):
        return -model.log_prob(data(x))

    return score


def density_scores(
    observed_samples: np.ndarray,
    reference_samples: np.ndarray,
    *,
    network: InferenceNetwork | None = None,
    **kwargs,
) -> np.ndarray:
    """Compute one negative log density per dataset under an unconditional reference model.

    Parameters
    ----------
    observed_samples, reference_samples : np.ndarray
        Two-dimensional summary matrices with one row per dataset and matching feature counts.
        Only the reference summaries are used for training. Their mean is subtracted
        from all inputs in float64 before conversion to the network's input dtype.
    network : InferenceNetwork, optional
        Network compatible with unconditional training in a BasicEstimator. It must provide
        one log density per row via ``log_prob``. The supplied network is trained in place.
        By default, create a new CouplingFlow, which requires at least two summary features.
    **kwargs
        Training options: ``epochs`` (50), ``batch_size`` (128), ``optimizer`` ("adam"),
        ``callbacks`` (None) and ``verbose`` (0).

    Returns
    -------
    np.ndarray
        Raw negative log densities of shape (num_observed,). For repeated evaluations, use
        :func:`fit_summary_diagnostic` with ``method="density"`` to reuse the fitted model.
    """
    return _score_samples(observed_samples, reference_samples, method="density", network=network, **kwargs)
