"""Auxiliary losses added to an estimator's training objective with ``estimator.compile(auxiliary_losses=[...])``.

The main training losses are defined by the inference and summary networks, not here.
"""

from .auxiliary_loss import AuxiliaryLoss
from .context import EstimatorContext

from ..utils._docs import _add_imports_to_all

_add_imports_to_all(include_modules=[])
