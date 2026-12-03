"""
This module provides functions for computing distances between observation samples and reference samples with distance
distributions within the reference samples for hypothesis testing.
"""

from collections.abc import Mapping, Callable

import numpy as np

import keras

from bayesflow.estimators import BasicEstimator
from bayesflow.metrics.functional import maximum_mean_discrepancy
from bayesflow.types import Tensor


def bootstrap_comparison(
    observed_samples: np.ndarray,
    reference_samples: np.ndarray,
    comparison_fn: Callable[[Tensor, Tensor], Tensor],
    num_null_samples: int = 100,
    rng: np.random.Generator | int = None,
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
    rng : np.random.Generator or int, optional
        Random generator or seed for the bootstrap.

    Returns
    -------
    distance_observed : np.ndarray
        A scalar NumPy array containing the distance between observed and reference samples.
    distance_null : np.ndarray
        A distribution of distance values under the null hypothesis.

    Raises
    ------
    ValueError
        - If the number of observed samples exceeds the number of reference samples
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

    rng = np.random.default_rng(rng)
    distance_null_samples = np.empty(num_null_samples, dtype=distance_observed.dtype)
    for i in range(num_null_samples):
        bootstrap_indices = rng.integers(num_reference, size=num_observed)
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
    rng: np.random.Generator | int = None,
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
    rng : np.random.Generator or int, optional
        Random generator or seed for the bootstrap.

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
        rng=rng,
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

    squared_distances = np.einsum("ni,ij,nj->n", centered, np.linalg.pinv(covariance, hermitian=True), centered)

    return np.mean(np.sqrt(np.maximum(squared_distances, 0.0)))
