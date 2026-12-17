from collections.abc import Mapping, Sequence
from typing import Literal, Tuple

import numpy as np

import keras

from bayesflow.adapters import Adapter
from bayesflow.losses import EstimatorContext
from bayesflow.networks import InferenceNetwork, SummaryNetwork
from bayesflow.masking import MaskHandler, MaskName
from bayesflow.types import Tensor
from bayesflow.utils import split_arrays
from bayesflow.utils.keras_utils import resolve_seed
from bayesflow.utils.serialization import serialize, serializable

from .estimator import Estimator
from .helpers import Sampler, ConditionBuilder

from ..networks.helpers import Standardization


@serializable("bayesflow.estimators")
class BasicEstimator(Estimator):
    """
    Defines a wrapper for estimating arbitrary continuous distributions of the form:
    `p(inference_variables | summary(summary_variables), inference_conditions)`

    Any of the quantities on the RHS are optional. Can be used for neural posterior
    estimation (NPE), neural likelihood estimation (NLE), or any other kind of
    neural density estimation.

    Parameters
    ----------
    inference_network : InferenceNetwork
        The inference network used for posterior or likelihood approximation.
    adapter : bayesflow.adapters.Adapter, optional
        Adapter for data processing. You can use :py:meth:`build_adapter`
        to create it. If ``None`` (default), an identity adapter is used
        that makes a shallow copy and passes data through unchanged.
    summary_network : SummaryNetwork, optional
        The summary network used for data summarization (default is None).
    standardize : str | Sequence[str] | None
        The variables to standardize before passing to the networks. Can be either
        "all" or any subset of ["inference_variables", "summary_variables", "inference_conditions"].
        (default is "inference_variables").
    **kwargs : dict, optional
        Additional arguments passed to the :py:class:`bayesflow.estimators.Estimator` class.
    """

    supports_auxiliary_losses = True

    def __init__(
        self,
        *,
        inference_network: InferenceNetwork,
        adapter: Adapter | None = None,
        summary_network: SummaryNetwork | None = None,
        standardize: str | Sequence[str] | None = "inference_variables",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.adapter = adapter if adapter is not None else Adapter()
        self.inference_network = inference_network
        self.summary_network = summary_network
        self.sampler = Sampler()
        self.standardizer = Standardization(standardize)
        self.condition_builder = ConditionBuilder()
        self.has_distribution = True

        self.seed_generator = keras.random.SeedGenerator()

    def compute_metrics(
        self,
        inference_variables: Tensor,
        inference_conditions: Tensor | None = None,
        summary_variables: Tensor | None = None,
        sample_weight: Tensor | None = None,
        summary_attention_mask: Tensor | None = None,
        summary_mask: Tensor | None = None,
        inference_attention_mask: Tensor | None = None,
        inference_mask: Tensor | None = None,
        stage: str = "training",
        **kwargs,
    ) -> dict[str, Tensor]:
        """
        Computes loss and tracks metrics for the inference and summary networks.

        This method orchestrates the end-to-end computation of metrics and loss for a model
        with both inference and optional summary network. It handles standardization of input
        variables, combines summary outputs with inference conditions when necessary, and
        aggregates loss and all tracked metrics into a unified dictionary. The returned dictionary
        includes both the total loss and all individual metrics, with keys indicating their source.

        Parameters
        ----------
        inference_variables : Tensor
            Input tensor(s) for the inference network. These are typically latent variables to be modeled.
        inference_conditions : Tensor, optional
            Conditioning variables for the inference network (default is None).
            May be combined with outputs from the summary network if present.
        summary_variables : Tensor, optional
            Input tensor(s) for the summary network (default is None). Required if
            a summary network is present.
        sample_weight : Tensor, optional
            Weighting tensor for metric computation (default is None).
        summary_attention_mask : Tensor, optional
            Attention mask forwarded to the summary network (default is None).
        summary_mask : Tensor, optional
            Padding / key mask forwarded to the summary network (default is None).
        inference_attention_mask : Tensor, optional
            Attention mask forwarded to the inference network (default is None).
        inference_mask : Tensor, optional
            Padding / key mask forwarded to the inference network (default is None).
        stage : str, optional
            Current training stage (e.g., "training", "validation", "inference"). Controls
            the behavior of standardization and some metric computations (default is "training").

        Returns
        -------
        metrics : dict[str, Tensor]
            Dictionary containing the total loss under the key "loss", as well as all tracked
            metrics for the inference and summary networks and the auxiliary losses. Each metric key is
            prefixed with the class name of its network or the name of its auxiliary loss.
        """

        raw_inference_variables = inference_variables
        inference_variables = self.standardizer.maybe_standardize(
            inference_variables, key="inference_variables", stage=stage
        )

        masks = dict(
            summary_attention_mask=summary_attention_mask,
            summary_mask=summary_mask,
            inference_attention_mask=inference_attention_mask,
            inference_mask=inference_mask,
        )
        summary_kwargs = MaskHandler.collect_summary_masks(masks)
        inference_kwargs = self._prepare_inference_kwargs(MaskHandler.collect_inference_masks(masks), adapted=kwargs)

        resolved_conditions, summary_outputs, summary_metrics = self._standardize_and_resolve(
            inference_conditions, summary_variables, stage=stage, purpose="metrics", **summary_kwargs
        )
        inference_metrics = self.inference_network.compute_metrics(
            inference_variables,
            conditions=resolved_conditions,
            sample_weight=sample_weight,
            stage=stage,
            **inference_kwargs,
        )

        if "loss" in summary_metrics:
            loss = inference_metrics["loss"] + summary_metrics["loss"]
        else:
            loss = inference_metrics.pop("loss")

        inference_metrics = {
            f"{self.inference_network.__class__.__name__}/{key}": value for key, value in inference_metrics.items()
        }
        summary_metrics = {
            f"{self.summary_network.__class__.__name__}/{key}": value for key, value in summary_metrics.items()
        }

        auxiliary_metrics = {}
        if self.auxiliary_losses:
            batch = dict(
                inference_variables=raw_inference_variables,
                inference_conditions=inference_conditions,
                summary_variables=summary_variables,
                sample_weight=sample_weight,
                **masks,
            )
            context = EstimatorContext(
                self,
                stage=stage,
                data={key: value for key, value in batch.items() if value is not None} | kwargs,
                inference_variables=inference_variables,
                conditions=resolved_conditions,
                summary_outputs=summary_outputs,
                sample_weight=sample_weight,
            )
            for auxiliary_loss in self.auxiliary_losses:
                values = auxiliary_loss.compute(context)
                loss = loss + auxiliary_loss.weight * values["loss"]
                auxiliary_metrics |= {f"{auxiliary_loss.name}/{key}": value for key, value in values.items()}

        metrics = self._with_layer_losses(loss) | inference_metrics | summary_metrics | auxiliary_metrics
        return metrics

    def fit(self, *args, **kwargs):
        """
        Trains the estimator on the provided dataset or on-demand data generated from the given simulator.
        If `dataset` is not provided, a dataset is built from the `simulator`.
        If the model has not been built, it will be built using a batch from the dataset.

        Parameters
        ----------
        dataset : keras.utils.PyDataset, optional
            A dataset containing simulations for training. If provided, `simulator` must be None.
        simulator : Simulator, optional
            A simulator used to generate a dataset. If provided, `dataset` must be None.
        **kwargs
            Additional keyword arguments passed to `keras.Model.fit()`, as described in:

        https://github.com/keras-team/keras/blob/v3.13.2/keras/src/backend/tensorflow/trainer.py#L314

        Returns
        -------
        keras.callbacks.History
            A history object containing the training loss and metrics values.

        Raises
        ------
        ValueError
            If both `dataset` and `simulator` are provided or neither is provided.
        """
        return super().fit(*args, **kwargs, adapter=self.adapter)

    def get_config(self):
        base_config = super().get_config()
        config = {
            "adapter": self.adapter,
            "inference_network": self.inference_network,
            "summary_network": self.summary_network,
            "standardize": self.standardizer.standardize,
        }

        return base_config | serialize(config)

    @property
    def mask_handler(self):
        """The semantic mask handler owned by the inference network, if any.

        ``ScoringRuleEstimator`` shares this implementation but wraps a
        ``ScoringRuleNetwork`` rather than an ``InferenceNetwork``.  Semantic
        inference masking is consequently a no-op for that specialization.
        """
        return getattr(self.inference_network, "mask_handler", None)

    def _prepare_inference_kwargs(self, kwargs: Mapping, adapted: Mapping | None = None) -> dict:
        """Route explicit kwargs over adapted masks and standardize fixed values."""
        inference_kwargs = MaskHandler.with_inference_masks(kwargs, adapted)
        if self.mask_handler is None:
            return MaskHandler.without_semantic_kwargs(inference_kwargs)

        return self._standardize_fixed_target_value(inference_kwargs)

    def _standardize_fixed_target_value(self, kwargs: dict) -> dict:
        fixed_target_value = kwargs.get(MaskName.FIXED_TARGET_VALUE)
        if fixed_target_value is not None:
            kwargs[MaskName.FIXED_TARGET_VALUE] = self.standardizer.maybe_standardize(
                fixed_target_value,
                key="inference_variables",
                stage="inference",
                forward=True,
            )
        return kwargs

    def sample(
        self,
        *,
        num_samples: int,
        conditions: Mapping[str, np.ndarray] | None = None,
        split: bool = False,
        batch_size: int | None = None,
        sample_shape: Literal["infer"] | Tuple[int] | int = "infer",
        return_summaries: bool = False,
        seed: int | keras.random.SeedGenerator | None = None,
        to_numpy: bool = True,
        **kwargs,
    ) -> dict[str, np.ndarray | Tensor]:
        """
        Generates samples from the estimator given input conditions. The `conditions` dictionary is preprocessed
        using the `adapter`. Samples are converted to NumPy arrays after inference.

        Parameters
        ----------
        num_samples : int
            Number of samples to generate.
        conditions : dict[str, np.ndarray], optional
            Dictionary of conditioning variables as NumPy arrays.
        split : bool, default=False
            Whether to split the output arrays along the last axis and return one sample array per target variable.
        batch_size : int or None, optional
            If provided, the conditions are split into batches of size `batch_size`, for which samples are generated
            sequentially. Can help with memory management for large sample sizes.
        sample_shape : str or tuple of int, optional
            Trailing structural dimensions of each generated sample, excluding the batch and target (intrinsic)
            dimension. For example, use `(time,)` for time series or `(height, width)` for images.

            If set to `"infer"` (default), the structural dimensions are inferred from the `inference_conditions`.
            In that case, all non-vector dimensions except the last (channel) dimension are treated as structural
            dimensions. For example, if the final `inference_conditions` have shape `(batch_size, time, channels)`,
            then `sample_shape` is inferred as `(time,)`, and the generated samples will have shape
            `(num_conditions, num_samples, time, target_dim)`.
        return_summaries: bool, optional
            If set to True and a summary network is present, will return the learned summary statistics for
            the provided conditions.
        seed : int, keras.random.SeedGenerator, or None, optional
            Seed for reproducible sampling. An integer is converted to a ``keras.random.SeedGenerator``
            and shared across all stochastic operations in the call. A ``SeedGenerator`` is passed through
            as-is. If ``None`` (default), this instance's own seed generator is used.
        to_numpy: bool, optional
            If True, the returned samples be converted to numpy arrays
            (as opposed to returned as keras backend tensors).
        **kwargs : dict
            Additional keyword arguments for the sampling process.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing generated samples with the same keys as `conditions`.
        """
        seed = resolve_seed(seed, self.seed_generator)

        resolved_conditions, adapted, summary_outputs = self._prepare_conditions(conditions, batch_size=batch_size)

        kwargs = self._maybe_inject_guidance_unstandardize(kwargs)
        inference_kwargs = self._prepare_inference_kwargs(kwargs, adapted=adapted)

        if resolved_conditions is None:
            structural_rank = (
                0 if sample_shape == "infer" else 1 if isinstance(sample_shape, int) else len(sample_shape)
            )
            inferred_batch_size = MaskHandler.infer_batch_size(inference_kwargs, structural_rank)
            data_batch_size = (
                inferred_batch_size
                if inferred_batch_size is not None
                else MaskHandler.infer_batch_size(adapted, structural_rank)
            )
        else:
            data_batch_size = None

        samples = self.sampler.sample(
            inference_network=self.inference_network,
            num_samples=num_samples,
            conditions=resolved_conditions,
            batch_size=batch_size,
            data_batch_size=data_batch_size,
            sample_shape=sample_shape,
            seed=seed,
            **inference_kwargs,
        )

        # Unstandardize and inverse-adapt samples (tree-aware for nested dict outputs)
        samples = keras.tree.map_structure(
            lambda s: self.standardizer.maybe_standardize(
                s, key="inference_variables", stage="inference", forward=False
            ),
            samples,
        )
        samples = keras.tree.map_structure(
            lambda s: self.adapter({"inference_variables": s}, inverse=True, strict=False),
            samples,
        )
        if to_numpy:
            samples = keras.tree.map_structure(keras.ops.convert_to_numpy, samples)

        if return_summaries and summary_outputs is not None:
            samples["_summaries"] = summary_outputs

        if split:
            samples = split_arrays(samples, axis=-1)

        return samples

    def log_prob(self, data: Mapping[str, np.ndarray], to_numpy: bool = True, **kwargs) -> np.ndarray | Tensor:
        """
        Computes the log-probability of given data under the model. The `data` dictionary is preprocessed using the
        `adapter`. Log-probabilities are returned as NumPy arrays.

        Parameters
        ----------
        data : Mapping[str, np.ndarray]
            Dictionary of observed data as NumPy arrays.
        to_numpy: bool, optional
            If True, the returned log-probability be converted to a numpy array
            (as opposed to returned as keras backend tensor).
        **kwargs : dict
            Additional keyword arguments for the adapter and log-probability computation.

        Returns
        -------
        np.ndarray
            Log-probabilities of the distribution `p(inference_variables | inference_conditions, h(summary_conditions))`
        """

        # NOTE: We cannot use _prepare_conditions here because we need
        # log_det_jac from the adapter call (log_det_jac=True), which
        # _prepare_conditions does not support.
        adapted, log_det_jac = self.adapter(data, strict=False, log_det_jac=True, stage="inference")
        inference_kwargs = self._prepare_inference_kwargs(kwargs, adapted=adapted)

        summary_kwargs = MaskHandler.collect_summary_masks(adapted)

        resolved_conditions, _, _ = self._standardize_and_resolve(
            adapted.get("inference_conditions"),
            adapted.get("summary_variables"),
            stage="inference",
            batch_size=kwargs.get("batch_size", None),
            **summary_kwargs,
        )

        if self.mask_handler is None:
            log_det_jac_mask = None
        else:
            inference_masks = self.mask_handler.resolve(
                inference_kwargs,
                targets=adapted["inference_variables"],
            )
            log_det_jac_mask = inference_masks.fixed_target_mask

        inference_variables, log_det_jac_std = self.standardizer.maybe_standardize(
            adapted.get("inference_variables"),
            key="inference_variables",
            stage="inference",
            log_det_jac=True,
            log_det_jac_mask=log_det_jac_mask,
        )

        log_det_jac = log_det_jac.get("inference_variables", 0.0)
        log_det_jac += log_det_jac_std

        log_prob = self.inference_network.log_prob(
            inference_variables,
            conditions=resolved_conditions,
            **inference_kwargs,
        )

        log_prob = keras.tree.map_structure(lambda lp: lp + log_det_jac, log_prob)

        if to_numpy:
            log_prob = keras.tree.map_structure(keras.ops.convert_to_numpy, log_prob)

        return log_prob

    def ancestral_sample(
        self,
        *,
        conditions: Mapping[str, np.ndarray],
        ancestral_conditions: Mapping[str, np.ndarray],
        split: bool = False,
        batch_size: int | None = None,
        sample_shape: Literal["infer"] | Tuple[int] | int = "infer",
        return_summaries: bool = False,
        summary_outputs: Tensor | np.ndarray | None = None,
        seed: int | keras.random.SeedGenerator | None = None,
        **kwargs,
    ) -> dict[str, np.ndarray]:
        """
        Generates ancestral samples from the estimator given input conditions. The `conditions` and
         `ancestral_conditions dictionary is preprocessed using the `adapter`.
          Samples are converted to NumPy arrays after inference.
          Expected shape of each condition variable is (n_datasets, n_children, ...) and
          of each ancestral condition variable is (n_datasets, n_parent_samples, ...).

        Parameters
        ----------
        conditions : dict[str, np.ndarray]
            Dictionary of conditioning variables as NumPy arrays.
        ancestral_conditions : dict[str, np.ndarray]
            Dictionary of ancestral conditioning variables as NumPy arrays.
        split : bool, default=False
            Whether to split the output arrays along the last axis and return one sample array per target variable.
        batch_size : int or None, optional
            If provided, the conditions are split into batches of size `batch_size`, for which samples are generated
            sequentially. Can help with memory management for large sample sizes.
        sample_shape : str or tuple of int, optional
            Trailing structural dimensions of each generated sample, excluding the batch and target (intrinsic)
            dimension. For example, use `(time,)` for time series or `(height, width)` for images.

            If set to `"infer"` (default), the structural dimensions are inferred from the `inference_conditions`.
            In that case, all non-vector dimensions except the last (channel) dimension are treated as structural
            dimensions. For example, if the final `inference_conditions` have shape `(batch_size, time, channels)`,
            then `sample_shape` is inferred as `(time,)`, and the generated samples will have shape
            `(num_conditions, num_samples, time, target_dim)`.
        return_summaries: bool, optional
            If set to True and a summary network is present, will return the learned summary statistics for
            the provided conditions.
        summary_outputs : Tensor | np.ndarray | None, optional
            Precomputed summary outputs to be used as conditions for sampling. If provided, these will be used instead
            of the conditions. Should have shape (n_datasets, n_compositional_conditions, ...).
        seed : int, keras.random.SeedGenerator, or None, optional
            Seed for reproducible sampling. An integer is converted to a ``keras.random.SeedGenerator``
            and shared across all stochastic operations in the call. A ``SeedGenerator`` is passed through
            as-is. If ``None`` (default), this instance's own seed generator is used.
        **kwargs : dict
            Additional keyword arguments for the sampling process.

        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing generated samples with the same keys as `conditions`.
            Samples of shape (n_datasets, n_children, n_samples, ...)
        """
        seed = resolve_seed(seed, self.seed_generator)

        first_conditions_arr = np.asarray(next(iter(conditions.values())))
        first_ancestral_arr = np.asarray(next(iter(ancestral_conditions.values())))
        n_datasets = first_conditions_arr.shape[0]
        n_children = first_conditions_arr.shape[1]
        n_parent_samples = first_ancestral_arr.shape[1]

        resolved_conditions, adapted, summary_outputs = self._prepare_ancestral_conditions(
            conditions,
            ancestral_conditions=ancestral_conditions,
            batch_size=batch_size,
            summary_outputs=summary_outputs,
        )

        kwargs = self._maybe_inject_guidance_unstandardize(kwargs)
        inference_kwargs = self._prepare_inference_kwargs(kwargs, adapted=adapted)

        samples = self.sampler.sample(
            inference_network=self.inference_network,
            num_samples=1,
            conditions=resolved_conditions,
            batch_size=batch_size,
            sample_shape=sample_shape,
            seed=seed,
            **inference_kwargs,
        )

        # Unstandardize and inverse-adapt samples (tree-aware for nested dict outputs)
        samples = keras.tree.map_structure(
            lambda s: self.standardizer.maybe_standardize(
                s, key="inference_variables", stage="inference", forward=False
            ),
            samples,
        )
        samples = keras.tree.map_structure(
            lambda s: self.adapter({"inference_variables": s}, inverse=True, strict=False),
            samples,
        )
        samples = keras.tree.map_structure(keras.ops.convert_to_numpy, samples)
        samples = {k: s.reshape((n_datasets, n_children, n_parent_samples, *s.shape[2:])) for k, s in samples.items()}

        if return_summaries and summary_outputs is not None:
            samples["_summaries"] = summary_outputs

        if split:
            samples = split_arrays(samples, axis=-1)

        return samples
