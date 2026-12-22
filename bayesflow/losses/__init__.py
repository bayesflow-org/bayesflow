"""Auxiliary losses added to an estimator's training objective with ``estimator.compile(auxiliary_losses=[...])``.

The main training losses are defined by the inference and summary networks, not here.

Examples
--------
>>> from bayesflow.losses import PointSupervision
>>> from bayesflow.scoring_rules import MeanScore, QuantileScore
>>> estimator.compile(
...     optimizer="adam",
...     auxiliary_losses=[
...         PointSupervision(scores=[MeanScore(), QuantileScore(q=[0.1, 0.9])], indices=["all", [0]], weight=0.5),
...     ],
... )
"""

from .auxiliary_loss import AuxiliaryLoss
from .context import EstimatorContext
from .point_supervision import PointSupervision

from ..utils._docs import _add_imports_to_all

_add_imports_to_all(include_modules=[])
