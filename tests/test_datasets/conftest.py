import functools
import pickle

import keras
import numpy as np
import pytest

from bayesflow.utils.decorators import allow_batch_size


@pytest.fixture()
def batch_size():
    return 16


@pytest.fixture()
def num_batches():
    return 4


@pytest.fixture()
def member_names():
    return ["m1", "m2", "m3"]


@pytest.fixture(params=[0.0, 0.5, 1.0])
def data_reuse(request):
    return request.param


@pytest.fixture(
    params=["online_dataset", "offline_dataset", "mapped_dataset", "file_dataset", "ensemble_offline_dataset"]
)
def any_dataset(request, online_dataset, offline_dataset, mapped_dataset, file_dataset, ensemble_offline_dataset):
    return request.getfixturevalue(request.param)


@pytest.fixture(params=["online_dataset", "offline_dataset", "mapped_dataset", "file_dataset"])
def individual_dataset(request, online_dataset, offline_dataset, mapped_dataset, file_dataset):
    return request.getfixturevalue(request.param)


@pytest.fixture()
def ensemble_dataset(individual_dataset, member_names, data_reuse):
    from bayesflow import EnsembleDataset

    return EnsembleDataset(individual_dataset, member_names=member_names, data_reuse=data_reuse)


@pytest.fixture()
def model():
    class Model(keras.Model):
        def call(self, *args, **kwargs):
            pass

        def compute_loss(self, *args, **kwargs):
            return keras.ops.zeros(())

    model = Model()
    model.compile()

    return model


@pytest.fixture()
def offline_dataset(simulator, batch_size, num_batches, workers, use_multiprocessing):
    from bayesflow import OfflineDataset

    # TODO: there is a bug in keras where if len(dataset) == 1 batch
    #  fit will error because no logs are generated
    #  the single batch is then skipped entirely
    data = simulator.sample((batch_size * num_batches,))
    return OfflineDataset(
        data, batch_size=batch_size, workers=workers, use_multiprocessing=use_multiprocessing, adapter=None
    )


@pytest.fixture()
def ensemble_offline_dataset(simulator, batch_size, num_batches, workers, use_multiprocessing, member_names):
    from bayesflow import OfflineDataset, EnsembleDataset

    # TODO: there is a bug in keras where if len(dataset) == 1 batch
    #  fit will error because no logs are generated
    #  the single batch is then skipped entirely
    ensemble_size = len(member_names)
    data = simulator.sample((batch_size * num_batches * ensemble_size,))
    return EnsembleDataset(
        OfflineDataset(
            data=data,
            batch_size=batch_size,
            workers=workers,
            use_multiprocessing=use_multiprocessing,
            adapter=None,
        ),
        member_names=member_names,
    )


@pytest.fixture()
def mapped_dataset(simulator, batch_size, num_batches, workers, use_multiprocessing):
    from bayesflow.datasets import MappedSource, OfflineDataset

    data = simulator.sample((batch_size * num_batches,))
    source = MappedSource(np.arange(batch_size * num_batches), functools.partial(take_sample, data))
    return OfflineDataset(
        source, batch_size=batch_size, workers=workers, use_multiprocessing=use_multiprocessing, adapter=None
    )


@pytest.fixture()
def file_dataset(tmp_path, simulator, batch_size, num_batches, workers, use_multiprocessing):
    from bayesflow.datasets import FileSource, OfflineDataset

    data = simulator.sample((batch_size * num_batches,))
    for i in range(batch_size * num_batches):
        with open(tmp_path / f"{i:03d}.pkl", "wb") as f:
            pickle.dump(take_sample(data, i), f)
    return OfflineDataset(
        FileSource(tmp_path), batch_size=batch_size, workers=workers, use_multiprocessing=use_multiprocessing
    )


@pytest.fixture()
def online_dataset(simulator, batch_size, num_batches, workers, use_multiprocessing):
    from bayesflow import OnlineDataset

    return OnlineDataset(
        simulator,
        batch_size=batch_size,
        num_batches=num_batches,
        workers=workers,
        use_multiprocessing=use_multiprocessing,
        adapter=None,
    )


# these need to be global for pickle


def take_sample(data, index):
    return {key: value[index] for key, value in data.items()}


class Simulator:
    @allow_batch_size
    def sample(self, batch_shape):
        return dict(x=np.random.standard_normal(size=batch_shape + (2,)).astype("float32"))


def sample_contexts_unbatched(**kwargs):
    return dict(
        r=np.float32(np.random.standard_normal()),
        alpha=np.float32(np.random.standard_normal()),
    )


def sample_parameters_unbatched(**kwargs):
    return dict(theta=np.random.standard_normal(size=2).astype(np.float32))


def sample_observables_unbatched(r, alpha, theta, **kwargs):
    return dict(x=np.random.standard_normal(size=2).astype(np.float32))


def sample_contexts_batched(shape, **kwargs):
    return dict(r=np.random.standard_normal(size=shape), alpha=np.random.standard_normal(size=shape))


def sample_parameters_batched(shape, **kwargs):
    return dict(theta=np.random.standard_normal(size=shape + (2,)))


def sample_observables_batched(shape, r, alpha, theta, **kwargs):
    return dict(x=np.random.standard_normal(size=shape + (2,)))


@pytest.fixture(params=["class", "unbatched_composite"])
def simulator(request):
    from bayesflow.simulators import make_simulator

    if request.param == "class":
        simulator = Simulator()
    elif request.param == "unbatched_composite":
        simulator = make_simulator(
            [sample_contexts_unbatched, sample_parameters_unbatched, sample_observables_unbatched]
        )
    else:
        raise NotImplementedError

    return simulator


@pytest.fixture(params=[False])
def use_multiprocessing(request):
    return request.param


@pytest.fixture(params=[1, 2])
def workers(request):
    return request.param
