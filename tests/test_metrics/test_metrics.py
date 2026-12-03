from bayesflow.utils.serialization import serialize, deserialize
from bayesflow.metrics.functional import maximum_mean_discrepancy
import keras
import numpy as np
import pytest


def test_serialize_deserialize(metric):
    metric.update_state(keras.random.normal((2, 3)), keras.random.normal((2, 3)))

    serialized = serialize(metric)
    deserialized = deserialize(serialized)
    reserialized = serialize(deserialized)

    assert reserialized == serialized


def test_unbiased_mmd_excludes_self_pairs():
    x, y = np.array([0, 0, 3], dtype="float32"), np.array([1, 2], dtype="float32")

    def kernel(a, b):
        return 1 / (1 + (a - b) ** 2)

    expected = (
        np.mean([kernel(a, b) for i, a in enumerate(x) for j, b in enumerate(x) if i != j])
        + np.mean([kernel(a, b) for i, a in enumerate(y) for j, b in enumerate(y) if i != j])
        - 2 * np.mean([kernel(a, b) for a in x for b in y])
    )
    kwargs = dict(unbiased=True, scales=keras.ops.ones((1,)))
    assert float(maximum_mean_discrepancy(x[:, None], y[:, None], **kwargs)) == pytest.approx(expected, abs=1e-6)
    zeros = keras.ops.zeros((10, 1))
    assert float(maximum_mean_discrepancy(zeros, zeros, **kwargs)) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="two samples"):
        maximum_mean_discrepancy(zeros[:1], zeros, **kwargs)
