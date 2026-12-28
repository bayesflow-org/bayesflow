import keras
import pytest

from bayesflow import BasicEstimator
from bayesflow.networks import CouplingFlow


@pytest.fixture()
def estimator():
    return BasicEstimator(inference_network=CouplingFlow(depth=1, subnet_kwargs=dict(widths=(8,))))


@pytest.fixture()
def dataset():
    class Dataset(keras.utils.PyDataset):
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return {"inference_variables": keras.random.normal((8, 2), seed=index)}

    return Dataset()


def test_compile_without_optimizer_keeps_optimizer(estimator, dataset):
    optimizer = keras.optimizers.Adam()
    estimator.compile(optimizer=optimizer)
    estimator.fit(dataset=dataset, epochs=1, verbose=0)

    estimator.compile()
    assert estimator.optimizer is optimizer

    estimator.fit(dataset=dataset, epochs=1, verbose=0)
    assert int(optimizer.iterations) == 4


def test_fit_without_optimizer_is_rejected(estimator, dataset):
    estimator.compile()
    with pytest.raises(ValueError, match="needs an optimizer"):
        estimator.fit(dataset=dataset, epochs=1, verbose=0)


def test_save_and_load_without_optimizer(tmp_path, estimator, dataset):
    estimator.compile()
    estimator.build_from_data(dataset[0])
    estimator.save(tmp_path / "model.keras")

    assert keras.saving.load_model(tmp_path / "model.keras").optimizer is None
