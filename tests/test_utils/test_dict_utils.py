import keras
import numpy as np

from bayesflow.utils import split_samples


def test_split_samples_preserves_rank_one_tensors():
    samples = keras.ops.arange(3, dtype="float32")

    result = split_samples({"theta": samples})

    assert set(result) == {"theta"}
    assert result["theta"] is samples
    assert keras.ops.is_tensor(result["theta"])


def test_split_samples_squeezes_singleton_features():
    samples = keras.ops.reshape(keras.ops.arange(6, dtype="float32"), (2, 3, 1))

    result = split_samples({"theta": samples})

    assert set(result) == {"theta"}
    assert result["theta"].shape == (2, 3)
    assert keras.ops.is_tensor(result["theta"])


def test_split_samples_uses_zero_indexed_feature_names():
    samples = keras.ops.reshape(keras.ops.arange(12, dtype="float32"), (2, 3, 2))

    result = split_samples({"theta": samples})

    assert set(result) == {"theta_0", "theta_1"}
    assert all(keras.ops.is_tensor(value) for value in result.values())
    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(result["theta_0"]),
        keras.ops.convert_to_numpy(samples[..., 0]),
    )
    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(result["theta_1"]),
        keras.ops.convert_to_numpy(samples[..., 1]),
    )
