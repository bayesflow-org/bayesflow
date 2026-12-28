import math
from collections.abc import Mapping, Sequence

import keras

from bayesflow.types import Shape, Tensor
from bayesflow.utils.serialization import serializable, serialize

from .auxiliary_loss import AuxiliaryLoss


@serializable("bayesflow.losses")
class PointSupervision(AuxiliaryLoss):
    """Trains leading summary dimensions as point estimates of the inference variables.

    Each score claims the next chunk of summary dimensions, sized by its head shape: ``len(indices)`` for
    ``MeanScore`` or ``MedianScore``, ``len(q) * len(indices)`` for ``QuantileScore``, reshaped to
    ``(batch_size, len(q), len(indices))``. Targets are the standardized inference variables.

    The estimates shape the summary space and are not meant to be read out. Links of the scores, such as the
    quantile ordering of ``QuantileScore``, are not applied.

    Pass all scores to one instance. Separate instances claim the same summary dimensions.

    Parameters
    ----------
    scores : Sequence[ScoringRule]
        Point scoring rules with a single ``"value"`` head, e.g. ``MeanScore``, ``MedianScore``, ``QuantileScore``.
    indices : Sequence[Sequence[int] | "all"], optional
        Inference-variable indices per score. Defaults to ``"all"`` for every score.
    weight : float, optional
        Multiplier of the loss in the total training loss. Default is 1.0.
    name : str, optional
        Prefix of the reported metrics.
    """

    def __init__(
        self,
        scores: Sequence,
        indices: Sequence[Sequence[int] | str] | None = None,
        weight: float = 1.0,
        name: str | None = None,
    ):
        super().__init__(weight=weight, name=name)
        self.scores = list(scores)
        self.indices = ["all"] * len(self.scores) if indices is None else list(indices)
        if len(self.indices) != len(self.scores):
            raise ValueError("PointSupervision needs one entry in `indices` per score.")
        self.chunks = []

    def build(self, data_shapes: Mapping[str, Shape]) -> None:
        summary_shape = data_shapes.get("_summary_outputs")
        if summary_shape is None:
            raise ValueError(f"Auxiliary loss '{self.name}' needs a summary network.")

        num_variables = data_shapes["inference_variables"][-1]
        start = 0
        chunks = []
        for score, index in zip(self.scores, self.indices):
            index = list(range(num_variables)) if index == "all" else list(index)
            if min(index) < 0 or max(index) >= num_variables:
                raise ValueError(f"Indices {index} are out of range for {num_variables} inference variables.")

            head_shapes = score.get_head_shapes_from_target_shape((None, len(index)))
            if set(head_shapes) != {"value"}:
                raise ValueError(f"PointSupervision needs single-head scores, got {type(score).__name__}.")

            head_shape = tuple(head_shapes["value"])
            stop = start + math.prod(head_shape)
            chunks.append((start, stop, index, head_shape))
            start = stop

        if start > summary_shape[-1]:
            raise ValueError(
                f"Auxiliary loss '{self.name}' claims {start} summary dimensions, "
                f"but the summary network has {summary_shape[-1]}. Increase its summary_dim."
            )

        self.chunks = chunks

    def compute(self, context) -> dict[str, Tensor]:
        metrics = {}
        loss = 0.0
        for i, (score, (start, stop, index, head_shape)) in enumerate(zip(self.scores, self.chunks)):
            estimates = keras.ops.reshape(context.summary_outputs[:, start:stop], (-1, *head_shape))
            targets = keras.ops.take(context.inference_variables, index, axis=-1)
            value = score.score({"value": estimates}, targets, context.sample_weight)

            metrics[f"{type(score).__name__}_{i}"] = value
            loss = loss + value

        metrics["loss"] = loss
        return metrics

    def get_config(self) -> dict:
        return super().get_config() | serialize({"scores": self.scores, "indices": self.indices})
