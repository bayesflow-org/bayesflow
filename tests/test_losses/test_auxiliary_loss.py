import keras
import numpy as np
import pytest

from bayesflow.losses import AuxiliaryLoss
from bayesflow.utils.serialization import serializable
from tests.utils import assert_models_equal

from .conftest import first_batch


@serializable("tests.losses")
class SummaryNorm(AuxiliaryLoss):
    def compute(self, context):
        return {"loss": keras.ops.mean(keras.ops.square(context.summary_outputs))}


class LossWithAttribute(SummaryNorm):
    def __init__(self, attribute):
        super().__init__()
        self.attribute = attribute


def test_weighted_loss_is_added_to_total(set_estimator, set_dataset):
    batch = first_batch(set_dataset)
    set_estimator.compile(auxiliary_losses=[SummaryNorm(weight=0.5)])
    set_estimator.build_from_data(batch)

    metrics = set_estimator.compute_metrics(**batch, stage="validation")

    outputs = set_estimator.summary_network(batch["summary_variables"])
    expected = keras.ops.mean(keras.ops.square(outputs))
    np.testing.assert_allclose(metrics["SummaryNorm/loss"], expected, rtol=1e-5)

    set_estimator.compile(auxiliary_losses=[])
    base_loss = set_estimator.compute_metrics(**batch, stage="validation")["loss"]
    np.testing.assert_allclose(metrics["loss"], base_loss + 0.5 * expected, rtol=1e-5)


def test_metrics_appear_in_history(set_estimator, set_dataset, set_validation_dataset):
    set_estimator.compile(optimizer="adam", auxiliary_losses=[SummaryNorm()])
    history = set_estimator.fit(dataset=set_dataset, validation_data=set_validation_dataset, epochs=1, verbose=0)

    assert "SummaryNorm/loss" in history.history
    assert "val_SummaryNorm/loss" in history.history


@pytest.mark.parametrize(
    "make_state",
    [
        lambda: keras.random.SeedGenerator(1),
        lambda: keras.layers.Dropout(0.5),
        lambda: keras.layers.Dense(1),
        lambda: [keras.layers.Dense(1)],
        lambda: keras.Variable(1.0),
    ],
    ids=["seed_generator", "dropout", "unbuilt_dense", "nested_dense", "variable"],
)
def test_loss_with_state_is_rejected(set_estimator, set_dataset, make_state):
    batch = first_batch(set_dataset)
    set_estimator.compile(auxiliary_losses=[LossWithAttribute(make_state())])
    with pytest.raises(ValueError, match="would not be updated"):
        set_estimator.build_from_data(batch)

    set_estimator.compile(auxiliary_losses=[])
    set_estimator.build_from_data(batch)
    with pytest.raises(ValueError, match="would not be updated"):
        set_estimator.compile(auxiliary_losses=[LossWithAttribute(make_state())])
    assert set_estimator.auxiliary_losses == []


def test_loss_with_frozen_layer_is_accepted(set_estimator, set_dataset):
    loss = LossWithAttribute(keras.layers.Dense(1, trainable=False))
    set_estimator.compile(auxiliary_losses=[loss])
    set_estimator.build_from_data(first_batch(set_dataset))

    assert set_estimator.auxiliary_losses == [loss]


def test_duplicate_names_are_rejected(set_estimator):
    with pytest.raises(ValueError, match="unique"):
        set_estimator.compile(auxiliary_losses=[SummaryNorm(), SummaryNorm()])

    set_estimator.compile(auxiliary_losses=[SummaryNorm(), SummaryNorm(name="norm")])
    assert [loss.name for loss in set_estimator.auxiliary_losses] == ["SummaryNorm", "norm"]


def test_compile_keeps_or_replaces_auxiliary_losses(set_estimator):
    set_estimator.compile(auxiliary_losses=[SummaryNorm()])
    set_estimator.compile(optimizer="adam")
    assert len(set_estimator.auxiliary_losses) == 1

    set_estimator.compile(optimizer="adam", auxiliary_losses=[])
    assert set_estimator.auxiliary_losses == []


def test_unsupported_estimator_rejects_auxiliary_losses():
    from bayesflow import RatioEstimator
    from bayesflow.networks import MLP

    estimator = RatioEstimator(inference_network=MLP())
    with pytest.raises(ValueError, match="does not support auxiliary losses"):
        estimator.compile(auxiliary_losses=[SummaryNorm()])


def test_save_and_load(tmp_path, set_estimator, set_dataset):
    set_estimator.compile(optimizer="adam", auxiliary_losses=[SummaryNorm(weight=0.5, name="norm")])
    set_estimator.fit(dataset=set_dataset, epochs=1, verbose=0)

    keras.saving.save_model(set_estimator, tmp_path / "model.keras")
    loaded = keras.saving.load_model(tmp_path / "model.keras")

    assert_models_equal(set_estimator, loaded)
    assert [loss.get_config() for loss in loaded.auxiliary_losses] == [{"weight": 0.5, "name": "norm"}]

    history = loaded.fit(dataset=set_dataset, epochs=1, verbose=0)
    assert np.all(np.isfinite(history.history["norm/loss"]))


def test_save_and_load_without_compile(tmp_path, set_estimator, set_dataset):
    set_estimator.compile(optimizer="adam", auxiliary_losses=[SummaryNorm()])
    set_estimator.build_from_data(first_batch(set_dataset))

    keras.saving.save_model(set_estimator, tmp_path / "model.keras")
    loaded = keras.saving.load_model(tmp_path / "model.keras", compile=False)

    assert loaded.auxiliary_losses == []
    assert_models_equal(set_estimator, loaded)


def test_context_data_holds_masks(set_dataset):
    from bayesflow import BasicEstimator
    from bayesflow.networks import CouplingFlow, SetTransformer

    received = {}

    class RecordKeys(AuxiliaryLoss):
        def compute(self, context):
            received.update(context.data)
            return {"loss": keras.ops.zeros(())}

    estimator = BasicEstimator(
        inference_network=CouplingFlow(depth=1),
        summary_network=SetTransformer(summary_dim=4, embed_dims=(8,), num_heads=(1,), num_seeds=1, dropout=0.0),
    )
    batch = first_batch(set_dataset)
    batch["summary_mask"] = np.ones(batch["summary_variables"].shape[:2], dtype=bool)
    estimator.compile(auxiliary_losses=[RecordKeys()])
    estimator.build_from_data(batch)
    estimator.compute_metrics(**batch, stage="validation")

    assert set(received) == {"inference_variables", "summary_variables", "summary_mask"}
