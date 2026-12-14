import os

import pytest
import keras
import numpy as np

import bayesflow as bf
from tests.utils import assert_models_equal


def test_basic_workflow(tmp_path, inference_network, summary_network):
    workflow = bf.BasicWorkflow(
        inference_network=inference_network,
        summary_network=summary_network,
        inference_variables=["parameters"],
        summary_variables=["observables"],
        simulator=bf.simulators.SIR(subsample=None),
        checkpoint_filepath=str(tmp_path),
    )

    # Ensure metrics work fine batched
    history = workflow.fit_online(epochs=1, batch_size=3, num_batches_per_epoch=2, verbose=0)
    plots = workflow.plot_default_diagnostics(test_data=10, num_samples=5)
    metrics = workflow.compute_default_diagnostics(test_data=6, num_samples=10, variable_names=["p1", "p2"])

    assert "loss" in list(history.history.keys())
    assert len(history.history["loss"]) == 1
    assert list(plots.keys()) == ["losses", "recovery", "calibration_ecdf", "coverage", "z_score_contraction"]
    assert list(metrics.columns) == ["p1", "p2"]
    assert metrics.values.shape == (4, 2)

    # Ensure saving and loading from workflow works fine
    loaded_estimator = keras.saving.load_model(os.path.join(str(tmp_path), "model.keras"))
    assert_models_equal(workflow.estimator, loaded_estimator)

    # Get samples (non-batched and batched)
    test_conditions = workflow.simulate(5)
    samples = loaded_estimator.sample(conditions=test_conditions, num_samples=3)
    batched_samples = loaded_estimator.sample(conditions=test_conditions, num_samples=3, batch_size=2)
    assert samples["parameters"].shape == (5, 3, 2)
    assert batched_samples["parameters"].shape == samples["parameters"].shape


def test_basic_workflow_fusion(
    tmp_path, fusion_inference_network, fusion_summary_network, fusion_simulator, fusion_adapter
):
    workflow = bf.BasicWorkflow(
        adapter=fusion_adapter,
        inference_network=fusion_inference_network,
        summary_network=fusion_summary_network,
        simulator=fusion_simulator,
        checkpoint_filepath=str(tmp_path),
    )

    # Ensure metrics work fine
    history = workflow.fit_online(epochs=1, batch_size=4, num_batches_per_epoch=2, verbose=0)
    plots = workflow.plot_default_diagnostics(test_data=10, num_samples=5)
    metrics = workflow.compute_default_diagnostics(test_data=6, num_samples=10, variable_names=["p1", "p2"])

    assert "loss" in list(history.history.keys())
    assert len(history.history["loss"]) == 1
    assert list(plots.keys()) == ["losses", "recovery", "calibration_ecdf", "coverage", "z_score_contraction"]
    assert list(metrics.columns) == ["p1", "p2"]
    assert metrics.values.shape == (4, 2)

    # Ensure saving and loading from workflow works fine
    loaded_estimator = keras.saving.load_model(os.path.join(str(tmp_path), "model.keras"))
    assert_models_equal(workflow.estimator, loaded_estimator)

    # Get samples (non-batched and batched)
    test_conditions = workflow.simulate(3)
    samples = loaded_estimator.sample(conditions=test_conditions, num_samples=4)
    batched_samples = loaded_estimator.sample(conditions=test_conditions, num_samples=4, batch_size=2)
    assert samples["mean"].shape == (3, 4, 2)
    assert batched_samples["mean"].shape == samples["mean"].shape


def test_unconditional_sampling(inference_network):
    workflow = bf.BasicWorkflow(
        inference_network=inference_network,
        inference_variables=["parameters"],
        simulator=bf.simulators.TwoMoons(),
    )
    workflow.fit_online(epochs=1, batch_size=3, num_batches_per_epoch=2, verbose=0)

    # Get samples
    samples = workflow.sample(conditions=None, num_samples=3)
    assert samples["parameters"].shape == (3, 2)


def test_one_dimensional_coupling_flow():
    data = {
        "parameters": np.random.normal(size=(4, 1)),
        "observables": np.random.normal(size=(4, 2)),
    }
    workflow = bf.BasicWorkflow(
        inference_network=bf.networks.CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables="parameters",
        inference_conditions="observables",
    )

    history = workflow.fit_offline(data, epochs=1, batch_size=2, verbose=0)

    assert len(history.history["loss"]) == 1


def _mapped_source(num_samples):
    rng = np.random.default_rng(0)
    data = {
        "parameters": rng.normal(size=(num_samples, 2)).astype("float32"),
        "observables": rng.normal(size=(num_samples, 3)).astype("float32"),
    }
    return bf.datasets.MappedSource(np.arange(num_samples), lambda i: {k: v[i] for k, v in data.items()})


def _small_workflow():
    return bf.BasicWorkflow(
        inference_network=bf.networks.CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables="parameters",
        inference_conditions="observables",
    )


def test_fit_offline_with_sources():
    workflow = _small_workflow()

    history = workflow.fit_offline(
        _mapped_source(16), epochs=1, batch_size=4, validation_data=_mapped_source(8), verbose=0
    )

    assert "val_loss" in history.history


def test_fit_disk_is_deprecated(tmp_path, monkeypatch):
    for name in ["b.npy", "a.npy", "c.pkl"]:
        (tmp_path / name).touch()

    def load_fn(path):
        return {}

    calls = []
    workflow = _small_workflow()
    monkeypatch.setattr(workflow, "fit_offline", lambda data, **kwargs: calls.append((data, kwargs)))

    with pytest.warns(DeprecationWarning, match="FileSource"):
        workflow.fit_disk(tmp_path, pattern="*.npy", load_fn=load_fn, batch_size=4, epochs=3)

    [(source, kwargs)] = calls
    assert isinstance(source, bf.datasets.FileSource)
    assert [os.path.basename(path) for path in source.files] == ["a.npy", "b.npy"]
    assert source.load_fn is load_fn
    assert kwargs["batch_size"] == 4
    assert kwargs["epochs"] == 3


def test_ancestral_sampling():
    """
    Hierarchical scenario:
      global:  mu ~ N(0, 1)                      (shared across subjects)
      local:   beta_i ~ N(mu, 0.1),  x_i = beta_i + noise

    The local-level workflow approximates p(beta | mu, x).
    Global posterior samples are passed as ancestral_conditions; per-subject
    observations as conditions. The function should expand both and return
    samples of shape (n_test, n_subjects, num_samples, 1).
    """
    from bayesflow.networks import ConsistencyModel
    from bayesflow import BasicWorkflow
    from bayesflow.simulators import Simulator

    class LocalSimulator(Simulator):
        def sample(self, n, local_n=1, **kwargs):
            mu = np.random.randn(n, 1)
            beta = mu + 0.1 * np.random.randn(n, local_n)
            x = beta + 0.1 * np.random.randn(n, local_n)
            return {"mu": mu, "beta": beta, "x": x}

    workflow = BasicWorkflow(
        inference_network=ConsistencyModel(subnet_kwargs=dict(widths=(8,)), total_steps=10),
        inference_variables=["beta"],
        inference_conditions=["mu", "x"],
        simulator=LocalSimulator(),
    )
    workflow.fit_online(epochs=2, batch_size=4, num_batches_per_epoch=5, verbose=0)

    n_test = 3
    local_n = 4
    num_samples = 2

    # Global posterior samples from an upper-level estimator (pre-computed)
    ancestral_conditions = {"mu": np.random.randn(n_test, num_samples, 1)}
    # Per-subject local observations
    conditions = {"x": np.random.randn(n_test, local_n, 1)}

    samples = workflow.ancestral_sample(
        conditions=conditions,
        ancestral_conditions=ancestral_conditions,
    )

    assert "beta" in samples
    assert samples["beta"].shape == (n_test, local_n, num_samples, 1)


def test_load_estimator_full_model(tiny_workflow):
    """load_estimator() with no path restores a full .keras checkpoint."""
    from bayesflow.networks import CouplingFlow

    original = tiny_workflow.estimator
    workflow2 = bf.BasicWorkflow(
        inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables=["parameters"],
        checkpoint_filepath=tiny_workflow.checkpoint_filepath,
        checkpoint_name="model",
        save_weights_only=False,
    )
    workflow2.load_estimator()
    assert_models_equal(original, workflow2.estimator)


def test_load_estimator_weights_only(tiny_workflow_weights_only):
    """load_estimator() with no path restores a weights-only .weights.h5 checkpoint."""
    from bayesflow.networks import CouplingFlow

    workflow = tiny_workflow_weights_only
    original = workflow.estimator

    workflow2 = bf.BasicWorkflow(
        inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables=["parameters"],
        simulator=bf.simulators.TwoMoons(),
    )

    # For weights-only restore the adapter must be initialized via a full
    # forward pass (strict=True) before load_weights can be called.
    # A short fit run is the correct way to achieve this.
    workflow2.fit_online(epochs=1, batch_size=2, num_batches_per_epoch=1, verbose=0)
    # Point workflow2 at the original checkpoint and load it.
    workflow2.checkpoint_filepath = workflow.checkpoint_filepath
    workflow2.checkpoint_name = "model"
    workflow2.save_weights_only = True
    workflow2.load_estimator()
    assert_models_equal(original, workflow2.estimator)


def test_load_estimator_explicit_path(tiny_workflow):
    """load_estimator(path=...) accepts an explicit file path."""
    from bayesflow.networks import CouplingFlow

    explicit_path = os.path.join(tiny_workflow.checkpoint_filepath, "model.keras")
    workflow2 = bf.BasicWorkflow(
        inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables=["parameters"],
        simulator=bf.simulators.TwoMoons(),
    )
    workflow2.load_estimator(path=explicit_path)
    assert_models_equal(tiny_workflow.estimator, workflow2.estimator)


def test_load_estimator_pathlib_path(tiny_workflow):
    """load_estimator(path=...) accepts a pathlib.Path, not just str."""
    from pathlib import Path

    from bayesflow.networks import CouplingFlow

    explicit_path = Path(tiny_workflow.checkpoint_filepath) / "model.keras"
    workflow2 = bf.BasicWorkflow(
        inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables=["parameters"],
        simulator=bf.simulators.TwoMoons(),
    )
    workflow2.load_estimator(path=explicit_path)
    assert_models_equal(tiny_workflow.estimator, workflow2.estimator)


def test_load_estimator_restore_flag(tiny_workflow, caplog):
    """restore=True in the constructor automatically loads the checkpoint."""
    from bayesflow.networks import CouplingFlow

    workflow2 = bf.BasicWorkflow(
        inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables=["parameters"],
        simulator=bf.simulators.TwoMoons(),
        checkpoint_filepath=tiny_workflow.checkpoint_filepath,
        checkpoint_name="model",
        restore=True,
    )
    assert_models_equal(tiny_workflow.estimator, workflow2.estimator)
    warning = next(record.message for record in caplog.records if "Checkpoint file exists" in record.message)
    assert "To restore the estimator" not in warning


def test_load_estimator_no_path_no_checkpoint_raises():
    """load_estimator() raises ValueError when no path or checkpoint_filepath is set."""
    from bayesflow.networks import CouplingFlow

    workflow = bf.BasicWorkflow(
        inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables=["parameters"],
    )
    with pytest.raises(ValueError, match="No path provided"):
        workflow.load_estimator()


def test_load_estimator_missing_file_raises(tmp_path):
    """load_estimator() raises FileNotFoundError when the checkpoint file is absent."""
    from bayesflow.networks import CouplingFlow

    workflow = bf.BasicWorkflow(
        inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables=["parameters"],
        checkpoint_filepath=str(tmp_path),
        checkpoint_name="ghost",
    )
    with pytest.raises(FileNotFoundError, match="No checkpoint found"):
        workflow.load_estimator()


def test_save_best_only(tmp_path):
    """save_best_only=True is accepted and writes a checkpoint during training."""
    from bayesflow.networks import CouplingFlow

    workflow = bf.BasicWorkflow(
        inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables=["parameters"],
        simulator=bf.simulators.TwoMoons(),
        checkpoint_filepath=str(tmp_path),
        checkpoint_name="best",
        save_best_only=True,
    )
    workflow.fit_online(epochs=1, batch_size=4, num_batches_per_epoch=2, verbose=0)
    assert os.path.exists(os.path.join(str(tmp_path), "best.keras"))


def test_save_weights_only_checkpoint(tmp_path):
    """save_weights_only=True writes a .weights.h5 file, not a .keras file."""
    from bayesflow.networks import CouplingFlow

    workflow = bf.BasicWorkflow(
        inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
        inference_variables=["parameters"],
        simulator=bf.simulators.TwoMoons(),
        checkpoint_filepath=str(tmp_path),
        checkpoint_name="model",
        save_weights_only=True,
    )
    workflow.fit_online(epochs=1, batch_size=4, num_batches_per_epoch=2, verbose=0)
    assert os.path.exists(os.path.join(str(tmp_path), "model.weights.h5"))
    assert not os.path.exists(os.path.join(str(tmp_path), "model.keras"))


def test_checkpoint_exists_warning(tmp_path, caplog):
    """A warning is emitted when a checkpoint file already exists at init time."""
    import logging as stdlib_logging
    from bayesflow.networks import CouplingFlow

    # Plant a dummy checkpoint so the warning path is hit
    dummy = os.path.join(str(tmp_path), "model.keras")
    open(dummy, "w").close()

    with caplog.at_level(stdlib_logging.WARNING, logger="bayesflow"):
        bf.BasicWorkflow(
            inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))),
            inference_variables=["parameters"],
            checkpoint_filepath=str(tmp_path),
            checkpoint_name="model",
        )

    warning = next(record.message for record in caplog.records if "Checkpoint file exists" in record.message)
    assert "not automatically loaded" not in warning
    assert "Upon refitting, the checkpoint will be overwritten." in warning
    assert "To restore the estimator" in warning
