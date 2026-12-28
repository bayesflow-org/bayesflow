from collections.abc import Mapping

import keras

from bayesflow.types import Tensor


class EstimatorContext:
    """Inputs and intermediate results of one training or validation step, passed to :meth:`AuxiliaryLoss.compute`.

    Attributes
    ----------
    estimator : Estimator
        The estimator computing the loss.
    stage : str
        ``"training"`` or ``"validation"``.
    data : dict[str, Tensor]
        The adapted batch before standardization, including extra keys kept by the adapter.
    inference_variables : Tensor
        Inference variables, standardized if the estimator standardizes them.
    conditions : Tensor or None
        Conditions of the inference network: standardized inference conditions concatenated with summary outputs.
    summary_outputs : Tensor or None
        Outputs of the summary network, or ``None`` without a summary network.
    sample_weight : Tensor or None
        Per-example weights of the batch.
    """

    def __init__(
        self,
        estimator,
        *,
        stage: str,
        data: Mapping[str, Tensor],
        inference_variables: Tensor,
        conditions: Tensor | None = None,
        summary_outputs: Tensor | None = None,
        sample_weight: Tensor | None = None,
    ):
        self.estimator = estimator
        self.stage = stage
        self.data = dict(data)
        self.inference_variables = inference_variables
        self.conditions = conditions
        self.summary_outputs = summary_outputs
        self.sample_weight = sample_weight

    @property
    def seed_generator(self) -> keras.random.SeedGenerator:
        """Seed generator tracked by the estimator. Use it for all randomness inside auxiliary losses."""
        return self.estimator.seed_generator
