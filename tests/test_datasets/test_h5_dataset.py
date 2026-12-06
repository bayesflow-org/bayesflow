import pickle

import numpy as np
import pytest

pytest.importorskip("h5py")

from bayesflow.datasets import H5Dataset, save_h5  # noqa: E402


@pytest.fixture()
def lengths():
    return [5, 8, 2, 7, 1, 3, 6]


@pytest.fixture()
def data(lengths):
    rng = np.random.default_rng(0)
    num_samples = len(lengths)
    return {
        "theta": rng.standard_normal((num_samples, 2)).astype("float32"),
        "x": [rng.standard_normal((n, 4)).astype("float32") for n in lengths],
    }


@pytest.fixture()
def h5_path(tmp_path, data):
    path = tmp_path / "simulations.h5"
    save_h5(path, data)
    return path


def test_save_h5_layout(h5_path, data, lengths):
    import h5py

    with h5py.File(h5_path, "r") as file:
        assert isinstance(file["theta"], h5py.Dataset)
        assert isinstance(file["x"], h5py.Group)
        np.testing.assert_array_equal(file["x/offsets"][:], np.concatenate([[0], np.cumsum(lengths)]))
        assert file["x/values"].shape == (sum(lengths), 4)


def test_batches_match_saved_data(h5_path, data, lengths):
    dataset = H5Dataset(h5_path, batch_size=3, adapter=None, shuffle=False)

    assert dataset.num_samples == len(lengths)
    assert len(dataset) == 3

    seen = 0
    for batch in dataset:
        batch_size = batch["theta"].shape[0]
        batch_lengths = lengths[seen : seen + batch_size]

        np.testing.assert_array_equal(batch["theta"], data["theta"][seen : seen + batch_size])
        np.testing.assert_array_equal(batch["x_lengths"], batch_lengths)
        assert batch["x"].shape == (batch_size, max(batch_lengths), 4)

        for i, n in enumerate(batch_lengths):
            np.testing.assert_array_equal(batch["x"][i, :n], data["x"][seen + i])
            np.testing.assert_array_equal(batch["x"][i, n:], 0.0)

        seen += batch_size

    assert seen == len(lengths)


def test_unsorted_indices_keep_their_order(h5_path, data, lengths):
    dataset = H5Dataset(h5_path, batch_size=3, adapter=None, shuffle=False, pad_value=-1.0)
    indices = np.array([4, 0, 6, 2])

    batch = dataset.get_batch_by_sample_indices(indices)

    np.testing.assert_array_equal(batch["theta"], data["theta"][indices])
    np.testing.assert_array_equal(batch["x_lengths"], np.array(lengths)[indices])
    for i, j in enumerate(indices):
        np.testing.assert_array_equal(batch["x"][i, : lengths[j]], data["x"][j])
        np.testing.assert_array_equal(batch["x"][i, lengths[j] :], -1.0)


def test_shuffle_covers_every_sample(h5_path, data):
    dataset = H5Dataset(h5_path, batch_size=2, adapter=None, shuffle=True)

    thetas = np.concatenate([batch["theta"] for batch in dataset])

    assert sorted(map(tuple, thetas)) == sorted(map(tuple, data["theta"]))


def test_drop_last(h5_path):
    dataset = H5Dataset(h5_path, batch_size=3, adapter=None, drop_last=True)

    assert len(dataset) == 2
    assert all(batch["theta"].shape[0] == 3 for batch in dataset)


def test_select_keys(h5_path):
    dataset = H5Dataset(h5_path, batch_size=3, adapter=None, keys=["theta"])

    assert set(dataset[0].keys()) == {"theta"}


def test_negative_and_out_of_bounds_index(h5_path):
    dataset = H5Dataset(h5_path, batch_size=3, adapter=None, shuffle=False)

    np.testing.assert_array_equal(dataset[-1]["theta"], dataset[2]["theta"])
    with pytest.raises(IndexError):
        dataset[3]


def test_adapter_and_augmentations_are_applied(h5_path, data):
    def double_theta(batch):
        return batch | {"theta": 2 * batch["theta"]}

    def adapter(batch):
        return {"inference_variables": batch["theta"]}

    dataset = H5Dataset(h5_path, batch_size=3, adapter=adapter, augmentations=double_theta, shuffle=False)

    np.testing.assert_allclose(dataset[0]["inference_variables"], 2 * data["theta"][:3])


def test_pickle_round_trip(h5_path):
    dataset = H5Dataset(h5_path, batch_size=3, adapter=None, shuffle=False)
    expected = dataset[0]["theta"]

    restored = pickle.loads(pickle.dumps(dataset))

    np.testing.assert_array_equal(restored[0]["theta"], expected)
    dataset.close()
    restored.close()


def test_fit_with_workers(h5_path):
    import keras

    class Model(keras.Model):
        def call(self, *args, **kwargs):
            pass

        def compute_loss(self, *args, **kwargs):
            return keras.ops.zeros(())

    model = Model()
    model.compile()

    dataset = H5Dataset(h5_path, batch_size=2, adapter=None, workers=2)
    model.fit(dataset, epochs=2, verbose=0)


def test_save_h5_rejects_mismatched_sizes(tmp_path):
    path = tmp_path / "bad.h5"

    with pytest.raises(ValueError, match="same number of simulations"):
        save_h5(path, {"theta": np.zeros((3, 2)), "x": np.zeros((4, 2))})

    assert not path.exists()


def test_save_h5_rejects_mismatched_trailing_shapes(tmp_path):
    with pytest.raises(ValueError, match="only differ in their first axis"):
        save_h5(tmp_path / "bad.h5", {"x": [np.zeros((2, 3)), np.zeros((2, 4))]})


def test_missing_key(h5_path):
    with pytest.raises(KeyError, match="missing"):
        H5Dataset(h5_path, batch_size=3, adapter=None, keys=["missing"])


def test_group_without_offsets_is_rejected(tmp_path):
    import h5py

    path = tmp_path / "bad.h5"
    with h5py.File(path, "w") as file:
        file.create_group("x").create_dataset("values", data=np.zeros((3, 2)))

    with pytest.raises(ValueError, match="offsets"):
        H5Dataset(path, batch_size=3, adapter=None)


def test_mismatched_sizes_in_file_are_rejected(tmp_path):
    import h5py

    path = tmp_path / "bad.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("theta", data=np.zeros((3, 2)))
        file.create_dataset("x", data=np.zeros((4, 2)))

    with pytest.raises(ValueError, match="same number of simulations"):
        H5Dataset(path, batch_size=3, adapter=None)
