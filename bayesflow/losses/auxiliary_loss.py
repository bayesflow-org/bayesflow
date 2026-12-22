from collections.abc import Mapping, Sequence

import keras

from bayesflow.types import Shape, Tensor
from bayesflow.utils.serialization import deserialize, serializable

from .context import EstimatorContext


@serializable("bayesflow.losses")
class AuxiliaryLoss:
    """Base class for additional terms in an estimator's training loss.

    Subclasses implement :meth:`compute`, which is called in `compute_metrics` from an estimator.
    There, the estimator adds ``weight * loss`` to its own loss in every training and validation step.

    Losses cannot hold trainable layers or seed generators, because their state is not updated during
    training. Put trainable layers in the estimator's networks and draw randomness with
    ``context.seed_generator``.

    Parameters
    ----------
    weight : float, optional
        Multiplier of the loss in the total training loss. Default is 1.0.
        Fixed during training. To change it between calls to ``fit``, set it and compile the estimator again.
    name : str, optional
        Prefix of the reported metrics. Defaults to the class name.
    """

    def __init__(self, weight: float = 1.0, name: str | None = None):
        self.weight = weight
        self.name = name or self.__class__.__name__

    def build(self, data_shapes: Mapping[str, Shape]) -> None:
        """Prepare the loss for the given data shapes. Called once the shapes are known, before training.

        Override to validate shapes or derive sizes from them. ``data_shapes`` holds the adapted batch
        shapes and, with a summary network, ``"_summary_outputs"``.
        """

    def compute(self, context: EstimatorContext) -> dict[str, Tensor]:
        """Compute the loss for one batch.

        Returns a dict with the scalar ``"loss"``, before weighting, and optional scalar metrics to report.
        """
        raise NotImplementedError

    def get_config(self) -> dict:
        return {"weight": self.weight, "name": self.name}

    @classmethod
    def from_config(cls, config, custom_objects=None):
        return cls(**deserialize(config, custom_objects=custom_objects))


def validate_auxiliary_losses(losses: Sequence[AuxiliaryLoss]) -> list:
    """Check types and name uniqueness of auxiliary losses."""
    losses = list(losses)
    for loss in losses:
        if not isinstance(loss, AuxiliaryLoss):
            raise TypeError(f"Auxiliary losses must be instances of AuxiliaryLoss, got {type(loss).__name__}.")

    names = [loss.name for loss in losses]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Auxiliary loss names must be unique, got {duplicates}. Pass name=... to tell them apart.")

    return losses


def check_stateless(loss: AuxiliaryLoss) -> None:
    """Raise if an attribute of the loss is a seed generator or a trainable layer or variable."""
    for attribute, value in vars(loss).items():
        for item in keras.tree.flatten(value):
            trainable = isinstance(item, (keras.Layer, keras.Variable)) and item.trainable
            if trainable or isinstance(item, keras.random.SeedGenerator):
                raise ValueError(
                    f"Auxiliary loss '{loss.name}' holds a {type(item).__name__} in '{attribute}', but its state "
                    "would not be updated during training. Put trainable layers in the estimator's networks, draw "
                    "randomness with context.seed_generator, or set trainable=False on frozen layers."
                )
