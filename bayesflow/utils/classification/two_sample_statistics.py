"""Test statistics of the classifier two-sample test, computed from held-out classifier scores."""

import numpy as np
from scipy.stats import norm, rankdata

from ..ecdf.ranks import randomized_ranks


def combine_p_values(p_values: list[float]) -> float:
    """
    Combine the p-values of cross-validation splits, which may depend on each other, by twice their mean.
    This is valid under arbitrary dependence (Vovk & Wang, 2020). A single p-value is returned as is.
    """
    return min(1.0, 2 * float(np.mean(p_values))) if len(p_values) > 1 else p_values[0]


def regression_statistic(scores: np.ndarray, labels: np.ndarray, prior: float | None = None) -> float:
    """
    Global regression statistic ``mean((m(x) - pi)^2)`` of Kim et al. (2019). The class prior ``pi`` defaults
    to the label frequency and must be 0.5 for classifiers trained with balancing class weights.
    """
    return np.mean((scores - (np.mean(labels) if prior is None else prior)) ** 2)


def area_under_the_curve(target_scores: np.ndarray, estimate_scores: np.ndarray) -> float:
    """Area under the ROC curve ``P(s_tar > s_est) + P(s_tar = s_est) / 2`` via mid-ranks."""
    num_targets, num_estimates = len(target_scores), len(estimate_scores)
    ranks = rankdata(np.concatenate([target_scores, estimate_scores]))
    u_statistic = ranks[:num_targets].sum() - num_targets * (num_targets + 1) / 2
    return u_statistic / (num_targets * num_estimates)


def sbc_ranks(
    target_scores: np.ndarray,
    estimate_scores: np.ndarray,
    target_groups: np.ndarray,
    estimate_groups: np.ndarray,
    seed: int | np.random.Generator | None = None,
) -> np.ndarray:
    """
    Rank of each true parameter's score among the scores of the draws of its condition, with uniform
    tie-breaking, in the order of the sorted target groups. Every condition needs one target and equally many
    estimates.
    """
    rng = np.random.default_rng(seed)
    # one row of draw scores per condition, in the order of the sorted targets
    draws = estimate_scores[np.argsort(estimate_groups, kind="stable")].reshape(len(target_scores), -1)
    return randomized_ranks(draws, target_scores[np.argsort(target_groups)], rng)


def conformal_test(
    target_scores: np.ndarray,
    estimate_scores: np.ndarray,
    seed: int | np.random.Generator | None = None,
    groups: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float]:
    """
    Budget-matched conformal ("multiple") test of Bansal et al. (2026): one conformal p-value per
    estimate against the target scores as calibration set, whose average is standardized to be
    asymptotically standard normal under the null. Returns the test statistic and its one-sided
    p-value; large statistics and small p-values indicate a difference.

    ``groups`` gives the condition of every target and estimate score (joint C2ST). Scores that share a
    condition are dependent, so the variance is then estimated from the per-condition sums of the
    linearized statistic instead, which needs at least 2 conditions.
    """
    rng = np.random.default_rng(seed)
    num_calibration, num_test = len(target_scores), len(estimate_scores)
    if num_calibration < 2 or num_test < 2:
        raise ValueError(
            f"The conformal test needs at least 2 held-out samples per distribution, but found "
            f"{num_calibration} target and {num_test} estimate samples."
        )

    # Conformal p-value of each estimate, with uniform tie-breaking
    calibration = np.sort(target_scores)
    num_below = np.searchsorted(calibration, estimate_scores, side="left")
    num_equal = np.searchsorted(calibration, estimate_scores, side="right") - num_below
    tie_breaks = rng.uniform(size=num_test)
    conformal_p_values = (num_below + tie_breaks * num_equal) / num_calibration

    # Variance of the average p-value, which is a two-sample U-statistic: the mid-rank of each calibration
    # score within the test scores contributes its empirical variance, the test scores contribute the
    # variance 1/12 of the uniform p-values under the null.
    test_sorted = np.sort(estimate_scores)
    cdf = np.searchsorted(test_sorted, target_scores, side="right") / num_test
    cdf_left = np.searchsorted(test_sorted, target_scores, side="left") / num_test
    mid_cdf = (cdf + cdf_left) / 2
    if groups is not None:
        # 0.5 - mean(p) is approximately a sum of independent per-condition terms (Hajek projection)
        group_ids, inverse = np.unique(np.r_[groups[0], groups[1]], return_inverse=True)
        if len(group_ids) < 2:
            raise ValueError("The grouped conformal test needs held-out samples of at least 2 conditions.")
        contributions = np.r_[(mid_cdf - 0.5) / num_calibration, (0.5 - conformal_p_values) / num_test]
        per_group = np.bincount(inverse, weights=contributions)
        variance = len(group_ids) / (len(group_ids) - 1) * np.sum((per_group - per_group.mean()) ** 2)
        standard_error = np.sqrt(max(variance, np.finfo(float).tiny))
    else:
        variance = np.var(mid_cdf, ddof=1) + num_calibration / (12 * num_test)
        standard_error = np.sqrt(variance / num_calibration)

    statistic = (0.5 - np.mean(conformal_p_values)) / standard_error
    return statistic, norm.sf(statistic)


def witness_test(
    target_scores: np.ndarray,
    estimate_scores: np.ndarray,
    seed: int | np.random.Generator | None = None,
    groups: tuple[np.ndarray, np.ndarray] | None = None,
    num_permutations: int = 1000,
) -> tuple[float, float]:
    """
    Witness test of Kübler et al. (2023): the mean held-out classifier probability of the targets minus that of
    the estimates, against its permutation distribution.

    ``groups`` gives the condition of every target and estimate score (joint C2ST); scores are then only permuted
    within a condition.
    """
    rng = np.random.default_rng(seed)
    statistic = np.mean(target_scores) - np.mean(estimate_scores)
    if groups is None:
        scores, num_targets = np.r_[target_scores, estimate_scores], len(target_scores)
        null_targets = np.array([rng.permutation(scores)[:num_targets].sum() for _ in range(num_permutations)])
        num_estimates = len(estimate_scores)
    else:
        # one row per condition: its target score, then the scores of its draws
        draws = estimate_scores[np.argsort(groups[1], kind="stable")].reshape(len(target_scores), -1)
        scores = np.c_[target_scores[np.argsort(groups[0])], draws]
        # under the null, any score of a condition is equally likely to be its target's
        chosen = rng.integers(scores.shape[1], size=(num_permutations, len(scores)))
        null_targets = scores[np.arange(len(scores)), chosen].sum(axis=1)
        num_targets, num_estimates = len(scores), draws.size
    null = null_targets / num_targets - (scores.sum() - null_targets) / num_estimates
    return statistic, (1 + np.sum(null >= statistic)) / (num_permutations + 1)
