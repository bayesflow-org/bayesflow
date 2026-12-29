from collections.abc import Mapping, Sequence
from typing import Literal, Tuple

import keras
import numpy as np

from bayesflow.adapters import Adapter
from bayesflow.networks import InferenceNetwork, TimeSeriesTransformer
from bayesflow.networks.decoders import RecurrentDecoder, TransformerDecoder
from bayesflow.masking import MaskHandler, MaskName
from bayesflow.types import Tensor
from bayesflow.utils import split_samples, sum_except_batch
from bayesflow.utils.keras_utils import resolve_seed
from bayesflow.utils.serialization import serialize, serializable

from .basic_estimator import BasicEstimator
from .helpers import AutoregressiveConditionBuilder, AutoregressiveSampler


@serializable("bayesflow.estimators")
class AutoregressiveEstimator(BasicEstimator):
    """Estimate a joint smoothing or filtering distribution with an arbitrary inference network.

    A bidirectional encoder represents the complete conditions sequence and
    learns a smoothing representation using past and future conditions. A causal
    decoder combines this representation with shifted targets to learn the
    filtering distribution over each target given the preceding targets.
    Training and density evaluation operate on complete sequence tensors, while
    sampling advances the decoder autoregressively using efficient caching.

    Parameters
    ----------
    inference_network : InferenceNetwork
        Network used to estimate the conditional target distribution.
    adapter : Adapter or None, optional
        Adapter used to transform input data.
        When densities use an ``inference_mask``, parameter transforms must act
        independently on each sequence position so padded Jacobians can be excluded.
        Adapter Jacobians are not feature-mask-aware, so partial fixed-target
        densities require transforms needing no featurewise Jacobian correction.
    encoder_network : keras.Layer or None, optional
        Network used to encode the complete conditions sequence. If `None`, a
        `TimeSeriesTransformer` with `return_sequences=True` is used.
        Use `keras.layers.Identity()` for already encoded `inference_conditions`.
        Global conditions of shape `(batch, features)` become one memory token.
    decoder_network : keras.Layer or None, optional
        Causal network used to combine encoded conditions with shifted targets.
        If `None`, a `TransformerDecoder` is used.
    standardize : str, sequence of str, or None, optional
        Variables to standardize. Defaults to `"inference_variables"`.
    eos_value : float, sequence of float, or None, optional
        Lets the estimator learn when to stop generating packets. Pad each
        adapted `inference_variables` sequence with at least one marker row.
        For example, with `eos_value=-999`, `[[1, 2], [-999, -999]]` ends after
        one packet. If you pass `inference_mask`, its first `False` marks the end.
    **kwargs
        Additional keyword arguments passed to `BasicEstimator`.
    """

    def __init__(
        self,
        *,
        inference_network: InferenceNetwork,
        adapter: Adapter | None = None,
        encoder_network: keras.Layer | None = None,
        decoder_network: keras.Layer | None = None,
        standardize: str | Sequence[str] | None = "inference_variables",
        eos_value: float | Sequence[float] | None = None,
        **kwargs,
    ):
        super().__init__(
            inference_network=inference_network,
            adapter=adapter,
            summary_network=None,
            standardize=standardize,
            **kwargs,
        )
        self.encoder_network = (
            encoder_network if encoder_network is not None else TimeSeriesTransformer(return_sequences=True)
        )
        self.eos_value = eos_value
        self.eos_head = keras.layers.Dense(1) if eos_value is not None else None
        self.decoder_network = decoder_network if decoder_network is not None else TransformerDecoder()
        self.condition_builder = AutoregressiveConditionBuilder()
        self.sampler = AutoregressiveSampler()

    def build(self, data_shapes: Mapping[str, tuple]):
        self._build_standardization_layers(data_shapes)

        inference_shape = tuple(data_shapes["inference_variables"])
        if self.eos_head is not None and (len(inference_shape) != 3 or inference_shape[1] == 0):
            raise ValueError("inference_variables must have shape (batch, sequence_length, packet_features).")
        summary_shape = data_shapes.get("summary_variables")
        encoder_input_shape = self.condition_builder.encoder_input_shape(
            summary_shape,
            data_shapes.get("inference_conditions"),
        )

        if not self.encoder_network.built:
            self.encoder_network.build(encoder_input_shape)
        encoder_output_shape = self.encoder_network.compute_output_shape(encoder_input_shape)

        if self.eos_head is not None:
            self._validate_decoder_horizon(inference_shape[1], encoder_output_shape[1])

        if not self.decoder_network.built:
            self.decoder_network.build(inference_shape, encoder_output_shape)
        decoder_output_shape = self.decoder_network.compute_output_shape(inference_shape, encoder_output_shape)

        if self.eos_head is not None and not self.eos_head.built:
            self.eos_head.build(decoder_output_shape)

        if not self.inference_network.built:
            self.inference_network.build(inference_shape, decoder_output_shape)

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
        inference_variables, inference_mask, eos_mask, complete = self.mask_handler.prepare_autoregressive_sequence(
            inference_variables,
            inference_mask,
            eos_value=self.eos_value,
        )

        inference_variables = self.standardizer.maybe_standardize(
            inference_variables,
            key="inference_variables",
            stage=stage,
            mask=inference_mask,
        )

        conditions, _ = self.condition_builder.resolve(
            standardizer=self.standardizer,
            encoder_network=self.encoder_network,
            decoder_network=self.decoder_network,
            inference_variables=inference_variables,
            inference_conditions=inference_conditions,
            summary_variables=summary_variables,
            stage=stage,
            use_encoder_time=self.eos_head is None,
            summary_attention_mask=summary_attention_mask,
            summary_mask=summary_mask,
            inference_attention_mask=inference_attention_mask,
            inference_mask=inference_mask,
        )

        inference_kwargs = self._prepare_step_inference_kwargs(kwargs, stage=stage)
        inference_weights = self._sequence_weights(inference_mask, sample_weight, inference_variables.dtype)
        inference_metrics = self.inference_network.compute_metrics(
            inference_variables,
            conditions=conditions,
            sample_weight=inference_weights,
            stage=stage,
            **inference_kwargs,
        )

        loss = inference_metrics.pop("loss")
        eos_metrics = {}
        if self.eos_head is not None:
            eos_nll = self.mask_handler.maybe_apply(
                -self._eos_step_log_prob(conditions, inference_mask),
                eos_mask,
            )
            eos_weights = self._sequence_weights(eos_mask, sample_weight, eos_nll.dtype)
            eos_loss = keras.ops.mean(keras.ops.sum(eos_nll * eos_weights, axis=1))
            # Inference networks average over the rectangular batch/step axes.
            # Restore a sequence sum so both terms have the joint NLL scale.
            loss = loss * keras.ops.cast(keras.ops.shape(inference_variables)[1], loss.dtype) + eos_loss
            loss = keras.ops.where(keras.ops.all(complete), loss, keras.ops.cast(float("inf"), loss.dtype))
            eos_metrics = {"eos_loss": eos_loss}

        inference_metrics = {
            f"{self.inference_network.__class__.__name__}/{key}": value for key, value in inference_metrics.items()
        }

        return self._with_layer_losses(loss) | inference_metrics | eos_metrics

    def sample(
        self,
        *,
        num_samples: int,
        conditions: Mapping[str, np.ndarray] | None = None,
        split: bool = False,
        batch_size: int | None = None,
        sample_shape: Literal["infer"] | Tuple[int] | int = "infer",
        max_horizon: int | None = None,
        return_summaries: bool = False,
        seed: int | keras.random.SeedGenerator | None = None,
        to_numpy: bool = True,
        **kwargs,
    ) -> dict[str, np.ndarray | Tensor]:
        """Sample packets in parallel across draws, sequentially across positions.

        For learned lengths, pass the conditions and a positive `max_horizon`
        or `sample_shape`. If you set both, `max_horizon` caps `sample_shape`.
        EOS samples include `_lengths`, `_mask`, and `_truncated`.

        For fixed lengths, `sample_shape="infer"` uses the encoder sequence length.
        Use `split=True` to get one entry per parameter feature.
        """
        if conditions is None:
            raise ValueError("Autoregressive sampling requires conditions.")
        if sample_shape == "infer":
            if max_horizon is not None:
                sample_shape = max_horizon
            elif self.eos_head is not None:
                raise ValueError("EOS sampling requires an explicit maximum horizon via sample_shape or max_horizon.")

        adapted = self.adapter(conditions, strict=False, stage="inference")

        encoder_outputs, decoder_time = self.condition_builder.resolve_encoder(
            standardizer=self.standardizer,
            encoder_network=self.encoder_network,
            inference_conditions=adapted.get("inference_conditions"),
            summary_variables=adapted.get("summary_variables"),
            stage="inference",
            use_encoder_time=self.eos_head is None,
            summary_attention_mask=adapted.get(MaskName.SUMMARY_ATTENTION),
            summary_mask=adapted.get(MaskName.SUMMARY),
        )

        kwargs = self._maybe_inject_guidance_unstandardize(kwargs)
        sequence_kwargs = MaskHandler.collect_inference_masks(adapted, kwargs)
        kwargs = self._prepare_step_inference_kwargs(kwargs, adapted=adapted)
        if self.eos_head is not None:
            sample_shape = self.sampler.infer_sample_shape(encoder_outputs, sample_shape)
            if len(sample_shape) == 1:
                if max_horizon is not None:
                    sample_shape = (min(sample_shape[0], max_horizon),)
                self._validate_decoder_horizon(sample_shape[0], encoder_outputs.shape[1], sampling=True)

        samples = self.sampler.sample(
            inference_network=self.inference_network,
            decoder_network=self.decoder_network,
            num_samples=num_samples,
            conditions=encoder_outputs,
            batch_size=batch_size,
            sample_shape=sample_shape,
            seed=resolve_seed(seed, self.seed_generator),
            time=decoder_time,
            encoder_mask=adapted.get(MaskName.SUMMARY),
            target_mask=sequence_kwargs.get(MaskName.MASK),
            target_attention_mask=sequence_kwargs.get(MaskName.ATTENTION_MASK),
            eos_head=self.eos_head,
            **kwargs,
        )

        metadata = {}
        if self.eos_head is not None:
            metadata = {key: value for key, value in samples.items() if key != "values"}
            samples = samples["values"]

        samples = keras.tree.map_structure(
            lambda value: self.standardizer.maybe_standardize(
                value,
                key="inference_variables",
                stage="inference",
                forward=False,
            ),
            samples,
        )
        if self.eos_head is not None:
            samples = self.mask_handler.maybe_apply(
                samples,
                metadata["_mask"][..., None],
                keras.ops.convert_to_tensor(self.eos_value, dtype=samples.dtype),
            )
        samples = keras.tree.map_structure(
            lambda value: self.adapter(
                {"inference_variables": value},
                inverse=True,
                strict=False,
            ),
            samples,
        )

        if split:
            samples = split_samples(samples)
        samples.update(metadata)

        if return_summaries:
            samples["_summaries"] = encoder_outputs
        if to_numpy:
            samples = keras.tree.map_structure(keras.ops.convert_to_numpy, samples)
        return samples

    def log_prob(
        self,
        data: Mapping[str, np.ndarray],
        to_numpy: bool = True,
        **kwargs,
    ) -> np.ndarray | Tensor:
        elementwise = all(transform.has_elementwise_jacobian for transform in self.adapter.transforms)
        if self.eos_head is None:
            adapted, adapter_log_det = self.adapter(
                data,
                strict=False,
                log_det_jac=True,
                reduce_log_det_jac=not elementwise,
                stage="inference",
            )
        else:
            adapted = self.adapter(data, strict=False, stage="inference")
            adapter_log_det = {}

        sequence_kwargs = MaskHandler.collect_inference_masks(adapted, kwargs)
        inference_kwargs = self._prepare_step_inference_kwargs(kwargs, adapted=adapted)
        inference_mask = sequence_kwargs.get(MaskName.MASK)
        raw_variables = adapted.get("inference_variables")
        raw_variables, inference_mask, eos_mask, complete = self.mask_handler.prepare_autoregressive_sequence(
            raw_variables,
            inference_mask,
            eos_value=self.eos_value,
        )

        masks = self.mask_handler.resolve(
            inference_kwargs,
            targets=raw_variables,
        )

        if masks.fixed_target_mask is not None and not elementwise:
            raise ValueError(
                "Target masks are not supported with adapter transforms that couple values, "
                "such as as_simplex, as_covariance_matrix or as_correlation_matrix."
            )

        inference_variables, standardizer_log_det = self.standardizer.maybe_standardize(
            raw_variables,
            key="inference_variables",
            stage="inference",
            log_det_jac=True,
            mask=inference_mask,
            log_det_jac_mask=masks.fixed_target_mask,
        )

        conditions, _ = self.condition_builder.resolve(
            standardizer=self.standardizer,
            encoder_network=self.encoder_network,
            decoder_network=self.decoder_network,
            inference_variables=inference_variables,
            inference_conditions=adapted.get("inference_conditions"),
            summary_variables=adapted.get("summary_variables"),
            stage="inference",
            use_encoder_time=self.eos_head is None,
            summary_attention_mask=adapted.get(MaskName.SUMMARY_ATTENTION),
            summary_mask=adapted.get(MaskName.SUMMARY),
            inference_attention_mask=sequence_kwargs.get(MaskName.ATTENTION_MASK),
            inference_mask=inference_mask,
        )

        inference_kwargs.pop("batch_size", None)
        step_log_prob = self.inference_network.log_prob(
            inference_variables,
            conditions=conditions,
            **inference_kwargs,
        )
        step_log_prob = step_log_prob + standardizer_log_det
        if inference_mask is None:
            adapter_log_det = adapter_log_det.get("inference_variables", 0.0)
            adapter_log_det = sum_except_batch(self.mask_handler.maybe_apply(adapter_log_det, masks.fixed_target_mask))
            adapter_log_det = keras.ops.cast(adapter_log_det, step_log_prob.dtype)
        else:
            adapter_log_det = keras.ops.cast(0.0, step_log_prob.dtype)
            packet_log_det = self._packetwise_adapter_log_det(raw_variables, masks.fixed_target_mask)
            if packet_log_det is not None:
                step_log_prob += packet_log_det

        step_log_prob = self.mask_handler.maybe_apply(step_log_prob, inference_mask)
        log_prob = keras.ops.sum(step_log_prob, axis=-1) + adapter_log_det

        if self.eos_head is not None:
            eos_log_prob = self._eos_step_log_prob(conditions, inference_mask)
            log_prob += keras.ops.sum(self.mask_handler.maybe_apply(eos_log_prob, eos_mask), axis=1)
            log_prob = keras.ops.where(complete, log_prob, keras.ops.cast(float("-inf"), log_prob.dtype))

        if to_numpy:
            log_prob = keras.ops.convert_to_numpy(log_prob)
        return log_prob

    def _prepare_step_inference_kwargs(
        self,
        kwargs: Mapping,
        adapted: Mapping | None = None,
        stage: str = "inference",
    ) -> dict:
        """Prepare kwargs for the inference network behind the AR decoder.

        The adapted ``inference_mask`` and ``inference_attention_mask`` describe
        the target sequence and belong to the decoder. Canonical ``mask`` and
        ``attention_mask`` values supplied directly by the caller, however,
        describe the inference subnet and are forwarded unchanged. Semantic
        masks are discovered in adapted data and can be overridden explicitly.
        """
        semantic = self.mask_handler.collect_semantic_masks(adapted or {}, kwargs)
        if self.mask_handler.requests_missing_target_mask(semantic, stage=stage):
            raise NotImplementedError("Target marginalization requires a feature-mask-aware decoder.")
        semantic = self._standardize_fixed_target_value(semantic)

        passthrough = self.mask_handler.without_semantic_kwargs(kwargs)
        passthrough.pop(MaskName.INFERENCE_ATTENTION, None)
        passthrough.pop(MaskName.INFERENCE, None)
        return passthrough | semantic

    @staticmethod
    def _sequence_weights(mask: Tensor | None, sample_weight: Tensor | None, dtype: str):
        if mask is None:
            return sample_weight
        if sample_weight is None:
            return keras.ops.cast(mask, dtype)

        sample_weight = keras.ops.cast(sample_weight, dtype)
        if keras.ops.ndim(sample_weight) == 1:
            sample_weight = sample_weight[:, None]
        return MaskHandler.maybe_apply(sample_weight, mask)

    def _eos_step_log_prob(self, conditions: Tensor, inference_mask: Tensor) -> Tensor:
        logits = self.eos_head(conditions)
        targets = keras.ops.cast(keras.ops.logical_not(inference_mask)[..., None], logits.dtype)
        step_nll = keras.ops.binary_crossentropy(targets, logits, from_logits=True)
        # Torch's MPS backend may squeeze the singleton output dimension.
        return -keras.ops.reshape(step_nll, keras.ops.shape(inference_mask))

    def _packetwise_adapter_log_det(
        self, inference_variables: Tensor, fixed_target_mask: Tensor | None = None
    ) -> Tensor | None:
        """Compute one adapter Jacobian correction per sequence position."""
        if not self.adapter.transforms:
            return None

        packet_shape = keras.ops.shape(inference_variables)[:-1]
        packets = keras.ops.reshape(inference_variables, (-1, 1, keras.ops.shape(inference_variables)[-1]))
        raw_packets = self.adapter({"inference_variables": packets}, inverse=True, strict=False)
        _, log_det = self.adapter(
            raw_packets,
            strict=False,
            log_det_jac=True,
            reduce_log_det_jac=fixed_target_mask is None,
            stage="inference",
        )
        if "inference_variables" not in log_det:
            return None

        if fixed_target_mask is not None:
            fixed_target_mask = keras.ops.reshape(fixed_target_mask, keras.ops.shape(packets))

        log_det = sum_except_batch(self.mask_handler.maybe_apply(log_det["inference_variables"], fixed_target_mask))
        return keras.ops.reshape(log_det, packet_shape)

    def _validate_decoder_horizon(self, horizon: int, memory_length: int, sampling: bool = False):
        aligned = isinstance(self.decoder_network, RecurrentDecoder) or getattr(
            self.decoder_network,
            "include_condition",
            False,
        )
        if aligned and horizon is not None and memory_length is not None:
            invalid = horizon > memory_length if sampling else horizon != memory_length
            if invalid:
                raise ValueError(
                    "This decoder requires time-aligned conditions. Use "
                    "TransformerDecoder(include_condition=False) for independent memory and packet lengths."
                )

    def get_config(self):
        config = super().get_config()
        config.pop("summary_network", None)
        return config | serialize(
            {
                "encoder_network": self.encoder_network,
                "decoder_network": self.decoder_network,
                "eos_value": self.eos_value,
            }
        )
