import os
import pytest
import numpy as np
import keras
import pickle


def test_dataset_is_picklable(any_dataset):
    pickled = pickle.loads(pickle.dumps(any_dataset))

    assert type(pickled) is type(any_dataset)

    samples = any_dataset[0]  # dict of {param_name: param_value}
    pickled_samples = pickled[0]
    assert isinstance(samples, dict)
    assert isinstance(pickled_samples, dict)

    assert list(samples.keys()) == list(pickled_samples.keys())

    samples_shape = keras.tree.map_structure(keras.ops.shape, samples)
    pickled_samples_shape = keras.tree.map_structure(keras.ops.shape, pickled_samples)
    assert samples_shape == pickled_samples_shape


def test_dataset_works_in_fit(model, individual_dataset):
    print(next(iter(individual_dataset[0].values())).dtype)
    model.fit(individual_dataset, epochs=1, steps_per_epoch=1)


def test_dataset_returns_batch(individual_dataset, batch_size):
    samples = individual_dataset[0]  # dict of {param_name: param_value}
    samples = next(iter(samples.values()))  # first param value

    assert keras.ops.shape(samples)[0] == batch_size


def test_dataset_returns_batch_ensemble(ensemble_dataset, batch_size):
    samples = ensemble_dataset[0]  # dict of {param_name: {member_name: param_value_for_member}}
    samples = next(iter(samples.values()))  # first param
    samples = next(iter(samples.values()))  # first member

    assert keras.ops.shape(samples)[0] == batch_size


def test_ensemble_batch_shape_and_type(ensemble_dataset, member_names, batch_size):
    batch = ensemble_dataset[0]
    assert "x" in batch
    x = batch["x"]

    assert isinstance(x, dict)
    assert set(x.keys()) == set(member_names)

    x_individual = x[member_names[0]]
    assert x_individual.shape[0] == batch_size


def test_data_reuse_one_means_identical_members(ensemble_dataset, data_reuse, member_names):
    if data_reuse != 1.0:
        pytest.skip("Only checks the data_reuse=1 case.")
    x = ensemble_dataset[0]["x"]
    m1, m2 = member_names[:2]
    assert np.allclose(x[m1], x[m2])


def test_data_reuse_zero_means_not_identical_members(ensemble_dataset, data_reuse, member_names):
    if data_reuse != 0.0:
        pytest.skip("Only checks the data_reuse=0 case.")
    x = ensemble_dataset[0]["x"]
    m1, m2 = member_names[:2]
    assert not np.allclose(x[m1], x[m2])


def overlap(a, b):
    return len(set(a.tolist()).intersection(b.tolist())) / len(a)


def test_offline_overlap_monotonic(offline_dataset, member_names):
    from bayesflow import EnsembleDataset

    ds0 = EnsembleDataset(offline_dataset, member_names=member_names, data_reuse=0.0)
    ds05 = EnsembleDataset(offline_dataset, member_names=member_names, data_reuse=0.5)
    ds1 = EnsembleDataset(offline_dataset, member_names=member_names, data_reuse=1.0)

    # assuming wrapped dataset is indexed
    m1, m2 = member_names[:2]
    a0, b0 = ds0._wrapped.member_indices[m1], ds0._wrapped.member_indices[m2]
    a05, b05 = ds05._wrapped.member_indices[m1], ds05._wrapped.member_indices[m2]
    a1, b1 = ds1._wrapped.member_indices[m1], ds1._wrapped.member_indices[m2]

    assert overlap(a0, b0) <= overlap(a05, b05) <= overlap(a1, b1)

    assert len(ds0) < len(ds1)


def test_ensemble_value_error(individual_dataset):
    from bayesflow import EnsembleDataset

    with pytest.raises(ValueError):
        EnsembleDataset(individual_dataset, member_names=["just_one"])

    for data_reuse in [-0.5, 2]:
        with pytest.raises(ValueError):
            EnsembleDataset(individual_dataset, member_names=["a", "b"], data_reuse=data_reuse)

    ensemble_dataset = EnsembleDataset(individual_dataset, member_names=["a", "b"])
    with pytest.raises(TypeError):
        EnsembleDataset(ensemble_dataset, member_names=["a", "b"])

    dummy_object = "abc"
    with pytest.raises(TypeError):
        EnsembleDataset(dummy_object, member_names=["a", "b"])  # type: ignore


def test_negative_indexing(offline_dataset):
    num_batches = len(offline_dataset)

    for i in range(num_batches):
        assert np.allclose(offline_dataset[i - num_batches]["x"], offline_dataset[i]["x"])

    with pytest.raises(IndexError):
        offline_dataset[-num_batches - 1]


def test_negative_indexing_ensemble(ensemble_offline_dataset, member_names):
    num_steps = len(ensemble_offline_dataset)
    member = member_names[0]

    for i in range(num_steps):
        assert np.allclose(
            ensemble_offline_dataset[i - num_steps]["x"][member], ensemble_offline_dataset[i]["x"][member]
        )

    with pytest.raises(IndexError):
        ensemble_offline_dataset[-num_steps - 1]


@pytest.mark.parametrize("drop_last, num_batches, last_batch_size", [(True, 2, 4), (False, 3, 2)])
def test_drop_last(simulator, drop_last, num_batches, last_batch_size):
    from bayesflow import OfflineDataset

    data = simulator.sample((10,))
    dataset = OfflineDataset(data, batch_size=4, adapter=None, drop_last=drop_last)

    assert dataset.num_batches == num_batches
    assert len(dataset) == num_batches
    assert keras.ops.shape(dataset[-1]["x"])[0] == last_batch_size


def test_offline_dataset_reshuffles_each_epoch():
    from bayesflow import OfflineDataset

    data = {"x": np.arange(32, dtype="float32")[:, None]}

    def epoch(dataset):
        return np.concatenate([dataset[i]["x"][:, 0] for i in range(len(dataset))])

    dataset = OfflineDataset(data, batch_size=8)
    first = epoch(dataset)
    dataset.on_epoch_end()
    second = epoch(dataset)

    np.testing.assert_array_equal(np.sort(first), data["x"][:, 0])
    np.testing.assert_array_equal(np.sort(second), data["x"][:, 0])
    assert not np.array_equal(first, second)

    dataset = OfflineDataset(data, batch_size=8, shuffle=False)
    dataset.on_epoch_end()
    np.testing.assert_array_equal(epoch(dataset), data["x"][:, 0])


def test_offline_dataset_num_samples_with_non_array_values():
    from bayesflow import OfflineDataset

    data = {"x": np.arange(10, dtype="float32"), "label": "shared"}
    dataset = OfflineDataset(data, batch_size=4, num_samples=10, shuffle=False)

    assert len(dataset) == 3
    np.testing.assert_array_equal(dataset[0]["x"], [0, 1, 2, 3])
    np.testing.assert_array_equal(dataset[-1]["x"], [8, 9])
    assert dataset[0]["label"] == "shared"


def test_memory_source_slices_tensors():
    from bayesflow.datasets import MemorySource

    x = np.arange(20, dtype="float32").reshape(10, 2)
    source = MemorySource({"array": x, "tensor": keras.ops.convert_to_tensor(x)})

    batch = source.get_batch(np.array([3, 0, 7]))
    np.testing.assert_array_equal(batch["array"], x[[3, 0, 7]])
    np.testing.assert_array_equal(keras.ops.convert_to_numpy(batch["tensor"]), x[[3, 0, 7]])


def test_mapped_source_maps_pool_entries_in_order():
    from bayesflow.datasets import MappedSource, OfflineDataset

    pool = [(i, 2 * i) for i in range(10)]
    source = MappedSource(pool, lambda index: {"x": np.array(index, dtype="float32")})
    dataset = OfflineDataset(source, batch_size=4, shuffle=False)

    assert len(source) == 10
    assert len(dataset) == 3
    np.testing.assert_array_equal(dataset[0]["x"], np.array(pool[:4], dtype="float32"))
    np.testing.assert_array_equal(dataset[-1]["x"], np.array(pool[8:], dtype="float32"))


def test_file_source_sorts_files(tmp_path):
    from bayesflow.datasets import FileSource

    for i in reversed(range(5)):
        with open(tmp_path / f"{i}.pkl", "wb") as f:
            pickle.dump({"x": np.full(2, i, dtype="float32")}, f)
    (tmp_path / "ignored.txt").write_text("")

    source = FileSource(tmp_path)

    assert [os.path.basename(p) for p in source.files] == [f"{i}.pkl" for i in range(5)]
    np.testing.assert_array_equal(source.get_batch(np.array([4, 1]))["x"][:, 0], [4, 1])


def test_offline_dataset_rejects_invalid_data():
    from bayesflow import OfflineDataset
    from bayesflow.datasets import MappedSource

    source = MappedSource(np.arange(4), lambda i: {"x": np.zeros(2)})
    with pytest.raises(ValueError, match="num_samples"):
        OfflineDataset(source, batch_size=2, num_samples=4)

    dataset = OfflineDataset(source, batch_size=2)
    with pytest.raises(TypeError, match="Source"):
        OfflineDataset(dataset, batch_size=2)


def test_disk_dataset_is_deprecated(tmp_path):
    from bayesflow import DiskDataset, OfflineDataset
    from bayesflow.datasets import FileSource

    for i in range(6):
        with open(tmp_path / f"{i}.pkl", "wb") as f:
            pickle.dump({"x": np.full(2, i, dtype="float32")}, f)

    with pytest.warns(DeprecationWarning, match="FileSource"):
        dataset = DiskDataset(tmp_path, batch_size=4, adapter=None, shuffle=False)

    expected = OfflineDataset(FileSource(tmp_path), batch_size=4, shuffle=False)
    assert isinstance(dataset, OfflineDataset)
    assert dataset.files == expected.source.files
    np.testing.assert_array_equal(dataset[0]["x"], expected[0]["x"])


@pytest.mark.parametrize("drop_last", [True, False])
def test_ensemble_drop_last(simulator, member_names, drop_last):
    from bayesflow import OfflineDataset, EnsembleDataset

    data = simulator.sample((30,))
    dataset = OfflineDataset(data, batch_size=4, adapter=None, drop_last=drop_last)

    # by default, the setting is inherited from the wrapped dataset
    ensemble_dataset = EnsembleDataset(dataset, member_names=member_names, data_reuse=1.0)
    assert ensemble_dataset._wrapped.drop_last is drop_last
    assert len(ensemble_dataset) == (7 if drop_last else 8)

    # an explicit argument takes precedence
    ensemble_dataset = EnsembleDataset(dataset, member_names=member_names, data_reuse=1.0, drop_last=not drop_last)
    assert ensemble_dataset._wrapped.drop_last is (not drop_last)
    assert len(ensemble_dataset) == (8 if drop_last else 7)


def test_ensemble_indexed_dataset_is_deprecated(member_names):
    from bayesflow import OfflineDataset
    from bayesflow.datasets import EnsembleIndexedDataset, EnsembleOfflineDataset

    offline_dataset = OfflineDataset({"x": np.zeros((12, 2))}, batch_size=4)
    with pytest.warns(DeprecationWarning, match="EnsembleOfflineDataset"):
        dataset = EnsembleIndexedDataset(offline_dataset, member_names=member_names)

    assert isinstance(dataset, EnsembleOfflineDataset)
