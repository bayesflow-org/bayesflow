import keras
import numpy as np
import pytest

from bayesflow.losses import PointSupervision
from bayesflow.scoring_rules import MeanScore, MedianScore, MvNormalScore, QuantileScore

from tests.utils import assert_models_equal

from .conftest import first_batch, make_set_estimator


def test_point_supervision_trains(set_estimator, set_dataset):
    loss = PointSupervision(scores=[MeanScore(), QuantileScore(q=[0.1, 0.5, 0.9])], indices=["all", [1]], weight=10.0)
    set_estimator.compile(optimizer=keras.optimizers.Adam(1e-2), auxiliary_losses=[loss])

    history = set_estimator.fit(dataset=set_dataset, epochs=8, verbose=0)

    point_loss = history.history["PointSupervision/loss"]
    assert point_loss[-1] < point_loss[0]


def test_point_supervision_value(set_adapter, set_dataset):
    estimator = make_set_estimator(set_adapter, summary_dim=6)
    loss = PointSupervision(scores=[MedianScore(), QuantileScore(q=[0.2, 0.8])], indices=[[0], "all"])
    estimator.compile(auxiliary_losses=[loss])

    batch = first_batch(set_dataset)
    estimator.build_from_data(batch)
    metrics = estimator.compute_metrics(**batch, stage="validation")

    outputs = estimator.summary_network(batch["summary_variables"])
    targets = batch["inference_variables"]
    median = MedianScore().score({"value": outputs[:, 0:1]}, targets[:, :1])
    quantiles = QuantileScore(q=[0.2, 0.8]).score({"value": keras.ops.reshape(outputs[:, 1:5], (-1, 2, 2))}, targets)

    np.testing.assert_allclose(metrics["PointSupervision/MedianScore_0"], median, rtol=1e-5)
    np.testing.assert_allclose(metrics["PointSupervision/QuantileScore_1"], quantiles, rtol=1e-5)
    np.testing.assert_allclose(metrics["PointSupervision/loss"], median + quantiles, rtol=1e-5)


def test_point_supervision_uses_sample_weight(set_estimator, set_dataset):
    set_estimator.compile(auxiliary_losses=[PointSupervision(scores=[MeanScore()])])
    batch = first_batch(set_dataset)
    set_estimator.build_from_data(batch)
    sample_weight = keras.ops.arange(16, dtype="float32")

    metrics = set_estimator.compute_metrics(**batch, sample_weight=sample_weight, stage="validation")

    estimates = {"value": set_estimator.summary_network(batch["summary_variables"])[:, :2]}
    targets = batch["inference_variables"]
    weighted = MeanScore().score(estimates, targets, sample_weight)
    unweighted = MeanScore().score(estimates, targets)
    assert not np.isclose(weighted, unweighted)
    np.testing.assert_allclose(metrics["PointSupervision/loss"], weighted, rtol=1e-5)


def test_point_supervision_validates_dimensions(set_adapter, set_dataset):
    estimator = make_set_estimator(set_adapter, summary_dim=4)
    estimator.build_from_data(first_batch(set_dataset))

    with pytest.raises(ValueError, match="summary dimensions"):
        estimator.compile(auxiliary_losses=[PointSupervision(scores=[MeanScore(), QuantileScore(q=[0.1, 0.9])])])

    with pytest.raises(ValueError, match="out of range"):
        estimator.compile(auxiliary_losses=[PointSupervision(scores=[MeanScore()], indices=[[2]])])

    with pytest.raises(ValueError, match="single-head scores"):
        estimator.compile(auxiliary_losses=[PointSupervision(scores=[MvNormalScore()])])


def test_point_supervision_requires_summary_network():
    from bayesflow import BasicEstimator
    from bayesflow.networks import CouplingFlow

    estimator = BasicEstimator(inference_network=CouplingFlow(depth=1))
    estimator.compile(auxiliary_losses=[PointSupervision(scores=[MeanScore()])])

    with pytest.raises(ValueError, match="needs a summary network"):
        estimator.build({"inference_variables": (None, 2), "inference_conditions": (None, 3)})


def test_save_and_load(tmp_path, set_estimator, set_dataset):
    loss = PointSupervision(scores=[MeanScore(), QuantileScore(q=[0.1, 0.9])], indices=[[0], "all"], weight=0.5)
    set_estimator.compile(optimizer="adam", auxiliary_losses=[loss])
    set_estimator.fit(dataset=set_dataset, epochs=1, verbose=0)

    keras.saving.save_model(set_estimator, tmp_path / "model.keras")
    loaded = keras.saving.load_model(tmp_path / "model.keras")

    assert_models_equal(set_estimator, loaded)
    assert loaded.auxiliary_losses[0].get_config() == loss.get_config()

    batch = first_batch(set_dataset)
    expected = set_estimator.compute_metrics(**batch, stage="validation")["PointSupervision/loss"]
    actual = loaded.compute_metrics(**batch, stage="validation")["PointSupervision/loss"]
    np.testing.assert_allclose(actual, expected, rtol=1e-5)
