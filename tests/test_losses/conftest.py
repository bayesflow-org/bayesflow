import keras
import numpy as np
import pytest


@pytest.fixture()
def set_simulator():
    from bayesflow import make_simulator

    def simulate():
        theta = np.random.normal(size=2)
        x = theta + 0.5 * np.random.normal(size=(10, 2))
        return dict(theta=theta, x=x)

    return make_simulator(simulate)


@pytest.fixture()
def set_adapter():
    from bayesflow import BasicEstimator

    return BasicEstimator.build_adapter(inference_variables="theta", summary_variables="x")


@pytest.fixture()
def set_dataset(set_simulator, set_adapter):
    from bayesflow import OfflineDataset

    return OfflineDataset(data=set_simulator.sample(64), adapter=set_adapter, batch_size=16)


@pytest.fixture()
def set_validation_dataset(set_simulator, set_adapter):
    from bayesflow import OfflineDataset

    return OfflineDataset(data=set_simulator.sample(32), adapter=set_adapter, batch_size=16)


def make_set_estimator(adapter, summary_dim=8, **summary_kwargs):
    from bayesflow import BasicEstimator
    from bayesflow.networks import CouplingFlow, DeepSet

    return BasicEstimator(
        adapter=adapter,
        inference_network=CouplingFlow(depth=2, subnet_kwargs=dict(widths=(16, 16))),
        summary_network=DeepSet(summary_dim=summary_dim, embed_dim=16, mlp_widths=(16,), dropout=0.0, **summary_kwargs),
    )


@pytest.fixture()
def set_estimator(set_adapter):
    return make_set_estimator(set_adapter)


def first_batch(dataset):
    return keras.tree.map_structure(keras.ops.convert_to_tensor, dataset[0])
