r"""
Numerical diagnostics for evaluating trained :py:class:`~bayesflow.workflows.Workflow`\ s.
"""

from .calibration_error import calibration_error
from .posterior_contraction import posterior_contraction
from .root_mean_squared_error import root_mean_squared_error
from .expected_calibration_error import expected_calibration_error
from .classifier_two_sample_test import classifier_two_sample_test
from .model_misspecification import (
    bootstrap_comparison,
    density_scores,
    fit_summary_diagnostic,
    mahalanobis_distance,
    mahalanobis_scores,
    mmd_scores,
    summary_space_diagnostics,
    summary_space_comparison,
)
from .calibration_log_gamma import calibration_log_gamma, gamma_null_distribution, gamma_discrepancy
from .posterior_z_score import posterior_z_score
from .correlation import correlation
from .canonical_correlation_metric import canonical_correlation_metric
from .accuracy import accuracy
from .brier_score import brier_score
from .accuracy_random_points import accuracy_random_points

from ...utils._docs import _add_imports_to_all

_add_imports_to_all(include_modules=[])
