import importlib
import pickle

import keras
import numpy as np
import pytest

import bayesflow as bf
from bayesflow.utils.serialization import deserialize, serialize
from tests.utils import assert_allclose


def test_has_permutation_jacobian_property():
    from bayesflow.adapters.transforms import (
        Concatenate,
        ConvertDType,
        ElementwiseTransform,
        FilterTransform,
        Log,
        Rename,
        ToArray,
        Transform,
    )

    assert Transform.has_permutation_jacobian is False
    assert ElementwiseTransform.has_permutation_jacobian is False
    assert Rename.has_permutation_jacobian is True
    assert Concatenate.has_permutation_jacobian is True
    assert ToArray.has_permutation_jacobian is True
    assert ConvertDType.has_permutation_jacobian is True
    assert FilterTransform(transform_constructor=ToArray).has_permutation_jacobian is True
    assert FilterTransform(transform_constructor=Log).has_permutation_jacobian is False


def test_has_elementwise_jacobian_property():
    from bayesflow.adapters.transforms import (
        AsCorrelationMatrix,
        AsCovarianceMatrix,
        AsSimplex,
        Concatenate,
        ElementwiseTransform,
        FilterTransform,
        Log,
        MapTransform,
        Standardize,
    )

    assert ElementwiseTransform.has_elementwise_jacobian is True
    assert Concatenate.has_elementwise_jacobian is True
    assert AsSimplex.has_elementwise_jacobian is False
    assert AsCovarianceMatrix.has_elementwise_jacobian is False
    assert AsCorrelationMatrix.has_elementwise_jacobian is False
    assert not issubclass(AsSimplex, ElementwiseTransform)
    assert FilterTransform(transform_constructor=Standardize).has_elementwise_jacobian is True
    assert MapTransform({"a": Log(), "b": Log()}).has_elementwise_jacobian is True
    assert MapTransform({"a": Log(), "b": AsSimplex()}).has_elementwise_jacobian is False


def test_jit_compile_is_lazy_directional_and_picklable(monkeypatch):
    adapter_module = importlib.import_module("bayesflow.adapters.adapter")
    events = []

    def fake_jit(fn):
        events.append("compile")

        def compiled(data):
            events.append("execute")
            return fn(data)

        return compiled

    monkeypatch.setattr(adapter_module, "jit", fake_jit)
    adapter = bf.Adapter(differentiable=True, jit_compile=True).log("x")
    data = {"x": np.array([[1.0, 2.0]], dtype="float32")}

    expected = adapter(data)
    assert events == ["compile"]
    actual = adapter(data)
    assert events == ["compile", "execute"]
    assert_allclose(actual["x"], expected["x"])

    adapter(actual, inverse=True)
    assert events == ["compile", "execute", "compile"]
    restored = adapter(actual, inverse=True)
    assert events == ["compile", "execute", "compile", "execute"]
    assert_allclose(restored["x"], data["x"])

    pickled = pickle.loads(pickle.dumps(adapter))
    assert pickled.jit_compile is True
    assert pickled._compiled_transforms == {}
    assert_allclose(pickled(data)["x"], expected["x"])

    deserialized = deserialize(serialize(adapter))
    assert deserialized.jit_compile is True
    assert_allclose(deserialized(data)["x"], expected["x"])


def test_jit_compile_falls_back_after_compiler_error(monkeypatch):
    adapter_module = importlib.import_module("bayesflow.adapters.adapter")
    compile_attempts = 0

    def failing_jit(fn):
        def compiled(data):
            nonlocal compile_attempts
            compile_attempts += 1
            raise RuntimeError("compiler unavailable")

        return compiled

    monkeypatch.setattr(adapter_module, "jit", failing_jit)
    adapter = bf.Adapter(jit_compile=True).log("x")
    data = {"x": np.array([[1.0, 2.0]], dtype="float32")}

    expected = adapter(data)
    with pytest.warns(RuntimeWarning, match="falling back to eager"):
        actual = adapter(data)
    retried = adapter(data)

    assert compile_attempts == 1
    assert_allclose(actual["x"], expected["x"])
    assert_allclose(retried["x"], expected["x"])


@pytest.mark.cpu_fallback_on_mps
@pytest.mark.skipif(keras.config.backend() == "torch", reason="Torch adapter compilation is covered by fallback tests.")
def test_jit_compile_differentiable_forward_and_inverse():
    from bayesflow._backend import grad

    adapter = bf.Adapter(differentiable=True, jit_compile=True).log("x").standardize("x", mean=0.25, std=1.75)
    x = keras.ops.convert_to_tensor(np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"))

    adapter({"x": x}, log_det_jac=True)  # eager state warmup
    transformed, forward_ldj = adapter({"x": x}, log_det_jac=True)
    adapter(transformed, inverse=True, log_det_jac=True)  # eager inverse warmup
    restored, inverse_ldj = adapter(transformed, inverse=True, log_det_jac=True)

    def loss(value):
        transformed, _ = adapter({"x": value}, log_det_jac=True)
        return keras.ops.sum(transformed["x"])

    gradient = grad(loss)(x)

    assert adapter._compile_failures == set()
    assert_allclose(restored["x"], x)
    expected_ldj = keras.ops.sum(keras.ops.log(1.75 * x), axis=-1)
    assert_allclose(forward_ldj["x"], -expected_ldj)
    assert_allclose(inverse_ldj["x"], expected_ldj)
    assert_allclose(gradient, 1.0 / (1.75 * x))


@pytest.mark.cpu_fallback_on_mps
def test_cycle_consistency(adapter, random_data):
    processed = adapter(random_data)
    deprocessed = adapter(processed, inverse=True)

    for key, value in random_data.items():
        if key in ["d1", "d2", "p3", "n1", "u1"]:
            # dropped
            continue
        if key == "s3":
            # we subsampled this key, so it is expected for its shape to change
            continue
        if key == "t1":
            # broadcast does not have an inverse
            continue
        assert key in deprocessed
        assert_allclose(value, deprocessed[key], atol=1e-7)


@pytest.mark.cpu_fallback_on_mps
@pytest.mark.parametrize("differentiable", [False, True])
def test_differentiable(differentiable):
    from bayesflow._backend import grad

    adapter = bf.Adapter(differentiable=differentiable).log("x").scale("x", by=2.0)
    x = keras.ops.convert_to_tensor(np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"))

    def loss(x):
        return keras.ops.sum(adapter({"x": x})["x"])

    gradient = grad(loss)(x)

    if differentiable:
        # d/dx (2 * log(x)) = 2 / x
        assert np.allclose(gradient, 2.0 / x)
    else:
        assert np.allclose(gradient, 0.0)


@pytest.mark.cpu_fallback_on_mps
@pytest.mark.parametrize("differentiable", [False, True])
def test_identity_adapter_handoff_and_differentiability(differentiable):
    from bayesflow._backend import grad

    adapter = bf.Adapter(differentiable=differentiable)
    x = keras.ops.convert_to_tensor(np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"))

    def loss(x):
        return keras.ops.sum(adapter({"x": x})["x"])

    result = adapter({"x": x})
    inverse_result, log_det_jac = adapter({"x": x}, inverse=True, log_det_jac=True)
    gradient = grad(loss)(x)

    assert isinstance(result, dict)
    assert isinstance(result["x"], bf.types.tensor.BackendTensor)
    assert keras.ops.dtype(result["x"]) == keras.config.floatx()
    assert_allclose(result["x"], x)
    assert_allclose(inverse_result["x"], x)
    assert log_det_jac == {}
    if differentiable:
        assert_allclose(gradient, keras.ops.ones_like(gradient))
    else:
        assert_allclose(gradient, keras.ops.zeros_like(gradient))


@pytest.mark.cpu_fallback_on_mps
def test_identity_adapter_casts_and_does_not_mutate_input():
    adapter = bf.Adapter()
    data = {"x": np.array([[1.0, 2.0]], dtype="float64")}

    result = adapter(data)

    assert result is not data
    assert isinstance(data["x"], np.ndarray)
    assert data["x"].dtype == np.dtype("float64")
    assert isinstance(result["x"], bf.types.tensor.BackendTensor)
    assert keras.ops.dtype(result["x"]) == keras.config.floatx()
    assert_allclose(result["x"], data["x"])


@pytest.mark.cpu_fallback_on_mps
def test_default_adapter_handles_scalar_integer_without_to_array():
    adapter = bf.Adapter.create_default("model_index")

    result = adapter({"model_index": 1})
    restored = adapter(result, inverse=True)

    assert len(adapter) == 1
    assert isinstance(result["inference_variables"], bf.types.tensor.BackendTensor)
    assert keras.ops.dtype(result["inference_variables"]) == keras.config.floatx()
    assert_allclose(result["inference_variables"], 1.0)
    assert_allclose(restored["model_index"], 1.0)


@pytest.mark.cpu_fallback_on_mps
def test_serialize_deserialize(adapter, random_data):
    processed = adapter(random_data)
    serialized = serialize(adapter)
    deserialized = deserialize(serialized)
    reserialized = serialize(deserialized)

    assert keras.tree.lists_to_tuples(serialized) == keras.tree.lists_to_tuples(reserialized)

    random_data["foo"] = random_data["x1"]
    deserialized_processed = deserialized(random_data)
    for key, value in processed.items():
        if key == "s3":
            # skip this key because it is *randomly* subsampled
            continue

        assert np.allclose(value, deserialized_processed[key])


def test_constrain():
    # check if constraint-implied transforms are applied correctly
    import numpy as np
    import keras.ops as ops
    import warnings
    from bayesflow.adapters import Adapter

    data = {
        "x_lower_cont": np.random.exponential(1, size=(32, 1)),
        "x_upper_cont": -np.random.exponential(1, size=(32, 1)),
        "x_both_cont": np.random.beta(0.5, 0.5, size=(32, 1)),
        "x_lower_disc1": np.zeros(shape=(32, 1)),
        "x_lower_disc2": np.zeros(shape=(32, 1)),
        "x_upper_disc1": np.ones(shape=(32, 1)),
        "x_upper_disc2": np.ones(shape=(32, 1)),
        "x_both_disc1": np.vstack((np.zeros(shape=(16, 1)), np.ones(shape=(16, 1)))),
        "x_both_disc2": np.vstack((np.zeros(shape=(16, 1)), np.ones(shape=(16, 1)))),
    }

    ad = (
        Adapter()
        .to_array()
        .convert_dtype("float64", "float32")
        .constrain("x_lower_cont", lower=0)
        .constrain("x_upper_cont", upper=0)
        .constrain("x_both_cont", lower=0, upper=1)
        .constrain("x_lower_disc1", lower=0, inclusive="lower")
        .constrain("x_lower_disc2", lower=0, inclusive="none")
        .constrain("x_upper_disc1", upper=1, inclusive="upper")
        .constrain("x_upper_disc2", upper=1, inclusive="none")
        .constrain("x_both_disc1", lower=0, upper=1, inclusive="both")
        .constrain("x_both_disc2", lower=0, upper=1, inclusive="none")
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = ad(data)

    # continuous variables should not have boundary issues
    assert ops.min(result["x_lower_cont"]) < 0.0
    assert ops.max(result["x_upper_cont"]) > 0.0
    assert ops.min(result["x_both_cont"]) < 0.0
    assert ops.max(result["x_both_cont"]) > 1.0

    # discrete variables at the boundaries should not have issues
    # if inclusive is set properly
    assert ops.isfinite(ops.min(result["x_lower_disc1"]))
    assert ops.isfinite(ops.max(result["x_upper_disc1"]))
    assert ops.isfinite(ops.min(result["x_both_disc1"]))
    assert ops.isfinite(ops.max(result["x_both_disc1"]))

    # discrete variables at the boundaries should have issues
    # if inclusive is not set properly
    assert ops.isneginf(ops.min(result["x_lower_disc2"]))
    assert ops.isinf(ops.max(result["x_upper_disc2"]))
    assert ops.isneginf(ops.min(result["x_both_disc2"]))
    assert ops.isinf(ops.max(result["x_both_disc2"]))


@pytest.mark.cpu_fallback_on_mps
def test_simple_transforms(random_data):
    # check if simple transforms are applied correctly
    from bayesflow.adapters import Adapter

    ad = Adapter().log(["p2", "t2"]).log("t1", p1=True).sqrt("p1")

    result = ad(random_data)

    assert np.allclose(result["p2"], np.log(random_data["p2"]))
    assert np.allclose(result["t2"], np.log(random_data["t2"]))
    assert np.allclose(result["t1"], np.log1p(random_data["t1"]))
    assert np.allclose(result["p1"], np.sqrt(random_data["p1"]))

    # inverse results should match the original input
    inverse = ad(result, inverse=True)

    assert np.allclose(inverse["p2"], random_data["p2"])
    assert np.allclose(inverse["t2"], random_data["t2"])
    assert np.allclose(inverse["t1"], random_data["t1"])

    assert np.allclose(inverse["p1"], random_data["p1"])


@pytest.mark.cpu_fallback_on_mps
def test_standardize_broadcast_and_log_det_jac():
    data = {"x": np.array([[1.0, 2.0], [3.0, 6.0]], dtype="float32")}
    mean = np.array([1.0, 2.0], dtype="float32")
    std = np.array([2.0, 4.0], dtype="float32")
    adapter = bf.Adapter().standardize("x", mean=mean, std=std)

    transformed, log_det_jac = adapter(data, log_det_jac=True)
    restored = adapter(transformed, inverse=True)

    assert_allclose(transformed["x"], [[0.0, 0.0], [1.0, 1.0]])
    assert_allclose(restored["x"], data["x"])
    expected_log_det_jac = np.full(data["x"].shape[0], -np.sum(np.log(std)))
    assert_allclose(log_det_jac["x"], expected_log_det_jac)


def test_custom_transform():
    # test that transform raises errors in all relevant cases
    import keras
    from bayesflow.adapters.transforms import SerializableCustomTransform
    from copy import deepcopy

    class A:
        @classmethod
        def fn(cls, x):
            return x

    def not_registered_fn(x):
        return x

    @keras.saving.register_keras_serializable("custom")
    def registered_fn(x):
        return x

    @keras.saving.register_keras_serializable("custom")
    def registered_but_changed(x):
        return x

    def registered_but_changed(x):  # noqa: F811
        return 2 * x

    # method instead of function provided
    with pytest.raises(ValueError):
        SerializableCustomTransform(forward=A.fn, inverse=registered_fn)
    with pytest.raises(ValueError):
        SerializableCustomTransform(forward=registered_fn, inverse=A.fn)

    # lambda function provided
    with pytest.raises(ValueError):
        SerializableCustomTransform(forward=lambda x: x, inverse=registered_fn)
    with pytest.raises(ValueError):
        SerializableCustomTransform(forward=registered_fn, inverse=lambda x: x)

    # unregistered function provided
    with pytest.raises(ValueError):
        SerializableCustomTransform(forward=not_registered_fn, inverse=registered_fn)
    with pytest.raises(ValueError):
        SerializableCustomTransform(forward=registered_fn, inverse=not_registered_fn)

    # function does not match the registered function
    with pytest.raises(ValueError):
        SerializableCustomTransform(forward=registered_but_changed, inverse=registered_fn)
    with pytest.raises(ValueError):
        SerializableCustomTransform(forward=registered_fn, inverse=registered_but_changed)

    transform = SerializableCustomTransform(forward=registered_fn, inverse=registered_fn)
    serialized_transform = keras.saving.serialize_keras_object(transform)
    keras.saving.deserialize_keras_object(serialized_transform)

    # modify name of the forward function so that it cannot be found
    corrupt_serialized_transform = deepcopy(serialized_transform)
    corrupt_serialized_transform["config"]["forward"]["config"] = "nonexistent"
    with pytest.raises(TypeError):
        keras.saving.deserialize_keras_object(corrupt_serialized_transform)

    # modify the name of the inverse transform so that it cannot be found
    corrupt_serialized_transform = deepcopy(serialized_transform)
    corrupt_serialized_transform["config"]["inverse"]["config"] = "nonexistent"
    with pytest.raises(TypeError):
        keras.saving.deserialize_keras_object(corrupt_serialized_transform)


def test_split_transform(adapter, random_data):
    assert "key_to_split" in random_data

    shape = random_data["key_to_split"].shape
    target_shape = (*shape[:-1], shape[-1] // 2)

    processed = adapter(random_data)

    assert "split_1" in processed
    assert processed["split_1"].shape == target_shape

    assert "split_2" in processed
    assert processed["split_2"].shape == target_shape


def test_to_dict_transform():
    import pandas as pd
    import keras.ops as ops

    data = {
        "int32": [1, 2, 3, 4, 5],
        "int64": [1, 2, 3, 4, 5],
        "float32": [1.0, 2.0, 3.0, 4.0, 5.0],
        "float64": [1.0, 2.0, 3.0, 4.0, 5.0],
        "object": ["a", "b", "c", "d", "e"],
        "category": ["one", "two", "three", "four", "five"],
    }

    df = pd.DataFrame(data)
    df["int32"] = df["int32"].astype("int32")
    df["int64"] = df["int64"].astype("int64")
    df["float32"] = df["float32"].astype("float32")
    df["float64"] = df["float64"].astype("float64")
    df["object"] = df["object"].astype("object")
    df["category"] = df["category"].astype("category")

    ad = bf.Adapter().to_dict()

    # drop one element to simulate non-complete data
    batch = df.iloc[:-1]

    processed = ad(batch)

    assert isinstance(processed, dict)
    assert list(processed.keys()) == ["int32", "int64", "float32", "float64", "object", "category"]

    for key, value in processed.items():
        assert isinstance(value, bf.types.tensor.BackendTensor)
        assert ops.dtype(value) == "float32"

    # category should have 5 one-hot categories, even though it was only passed 4
    assert processed["category"].shape[-1] == 5


@pytest.mark.cpu_fallback_on_mps
def test_log_det_jac(adapter_log_det_jac, random_data):
    d, log_det_jac = adapter_log_det_jac(random_data, log_det_jac=True)
    log_det_jac = log_det_jac

    assert np.allclose(log_det_jac["x1"], np.log(2))

    p1 = -np.log1p(random_data["p1"])
    p2 = -0.5 * np.log(random_data["p2"]) - np.log(2)
    p3 = random_data["p3"] - np.log(np.exp(random_data["p3"]) - 1)
    p = np.sum(p1, axis=-1) + np.sum(p2, axis=-1) + np.sum(p3, axis=-1)

    assert np.allclose(log_det_jac["p"], p)

    n1 = -(random_data["n1"] - 1)
    n1 = n1 - np.log(np.exp(n1) - 1)
    n1 = np.sum(n1, axis=-1)

    assert np.allclose(log_det_jac["n1"], n1)

    u1 = random_data["u1"]
    u1 = (u1 + 1) / 3
    u1 = -np.log(u1) - np.log1p(-u1) - np.log(3)

    assert np.allclose(log_det_jac["u"], u1[:, 0])


@pytest.mark.cpu_fallback_on_mps
def test_log_det_jac_inverse(adapter_log_det_jac_inverse, random_data):
    d, forward_log_det_jac = adapter_log_det_jac_inverse(random_data, log_det_jac=True)
    d, inverse_log_det_jac = adapter_log_det_jac_inverse(d, inverse=True, log_det_jac=True)
    # forward_log_det_jac, inverse_log_det_jac = (forward_log_det_jac, inverse_log_det_jac)

    for key in forward_log_det_jac.keys():
        assert np.allclose(forward_log_det_jac[key], -inverse_log_det_jac[key])


@pytest.mark.cpu_fallback_on_mps
def test_log_det_jac_exceptions(random_data):
    # Test cannot compute inverse log_det_jac
    # e.g., when we apply a concat and then a transform that
    # we cannot "unconcatenate" the log_det_jac
    # (because the log_det_jac are summed, not concatenated)
    adapter = bf.Adapter().concatenate(["p1", "p2", "p3"], into="p").sqrt("p")
    transformed_data, log_det_jac = adapter(random_data, log_det_jac=True)
    log_det_jac = log_det_jac

    # test that inverse raises error
    with pytest.raises(ValueError):
        adapter(transformed_data, inverse=True, log_det_jac=True)

    # test resolvable order: first transform, then concatenate
    adapter = bf.Adapter().sqrt(["p1", "p2", "p3"]).concatenate(["p1", "p2", "p3"], into="p")

    transformed_data, forward_log_det_jac = adapter(random_data, log_det_jac=True)
    data, inverse_log_det_jac = adapter(transformed_data, inverse=True, log_det_jac=True)
    forward_log_det_jac = forward_log_det_jac
    inverse_log_det_jac = sum(inverse_log_det_jac.values())

    # forward is the same regardless
    assert np.allclose(forward_log_det_jac["p"], log_det_jac["p"])

    # inverse works when concatenation is used after transforms
    assert np.allclose(forward_log_det_jac["p"], -inverse_log_det_jac)


@pytest.mark.cpu_fallback_on_mps
def test_nan_to_num():
    arr = {"test": np.array([1.0, np.nan, 3.0])}
    # test without mask
    transform = (
        bf.Adapter()
        .to_array()
        .convert_dtype("float64", "float32")
        .nan_to_num(keys="test", default_value=-1.0, return_mask=False)
    )
    out = transform(arr)["test"]
    np.testing.assert_array_equal(out, np.array([1.0, -1.0, 3.0]))

    # inverse without mask must keep genuine default values
    arr_with_default = {"test": np.array([-1.0, np.nan, 3.0])}
    out = transform(arr_with_default)
    inv = transform(out, inverse=True)["test"]
    np.testing.assert_array_equal(inv, np.array([-1.0, -1.0, 3.0]))

    # test with mask
    arr = {"test": np.array([1.0, np.nan, 3.0]), "test-2d": np.array([[1.0, np.nan], [np.nan, 4.0]])}
    transform = (
        bf.Adapter()
        .to_array()
        .convert_dtype("float64", "float32")
        .nan_to_num(keys="test", default_value=0.0, return_mask=True)
    )
    out = transform(arr)
    np.testing.assert_array_equal(out["test"], np.array([1.0, 0.0, 3.0]))
    np.testing.assert_array_equal(out["mask_test"], np.array([1.0, 0.0, 1.0]))

    # test two-d array
    transform = (
        bf.Adapter()
        .to_array()
        .convert_dtype("float64", "float32")
        .nan_to_num(keys="test-2d", default_value=0.5, return_mask=True, mask_prefix="new_mask")
    )
    out = transform(arr)
    np.testing.assert_array_equal(out["test-2d"], np.array([[1.0, 0.5], [0.5, 4.0]]))
    np.testing.assert_array_equal(out["new_mask_test-2d"], np.array([[1, 0], [0, 1]]))


@pytest.mark.parametrize("fraction,n,expected", [(0.5, 10, 5), (0.25, 8, 2), (0.3, 7, 2)])
def test_random_subsample_fraction(fraction, n, expected):
    transform = bf.adapters.transforms.RandomSubsample(sample_size=fraction, axis=-1)
    out = keras.ops.convert_to_numpy(transform.forward(np.arange(n, dtype="float32")[None, :].repeat(3, axis=0)))
    assert out.shape == (3, expected)
    assert len(np.unique(out[0])) == expected


def test_random_subsample_fraction_via_adapter():
    adapter = bf.Adapter().random_subsample("x", sample_size=0.5, axis=0)
    out = adapter({"x": np.arange(10, dtype="float32")})
    assert out["x"].shape == (5,)


def test_elementwise_log_det_jac_follows_concatenation():
    a = np.asarray([[0.5, 2.0], [1.5, 0.25]], dtype=np.float32)
    b = np.asarray([[3, 4], [5, 6]], dtype=np.int32)
    c = np.asarray([[2.0], [8.0]], dtype=np.float32)
    data = {"a": a, "b": b, "c": c}
    adapter = bf.Adapter().sqrt("c").log("a").concatenate(["b", "a", "c"], into="inference_variables")
    adapter(data)

    _, log_det_jac = adapter(data, log_det_jac=True, reduce_log_det_jac=False)
    _, reduced = adapter(data, log_det_jac=True)

    zeros = np.zeros((2, 2), dtype=np.float32)
    expected = np.concatenate([zeros, -np.log(a), -0.5 * np.log(c) - np.log(np.float32(2.0))], axis=-1)
    assert_allclose(log_det_jac["inference_variables"], expected)
    assert_allclose(reduced["inference_variables"], np.sum(expected, axis=-1))

    _, partial = adapter({"b": b, "c": c}, strict=False, log_det_jac=True, reduce_log_det_jac=False)
    assert "inference_variables" not in partial


def test_elementwise_log_det_jac_follows_concatenation_axis():
    a = np.random.uniform(0.5, 2.0, size=(2, 2, 3)).astype(np.float32)
    b = np.random.uniform(0.5, 2.0, size=(2, 2, 3)).astype(np.float32)
    adapter = bf.Adapter().log("a").concatenate(["a", "b"], into="x", axis=1)
    adapter({"a": a, "b": b})

    _, log_det_jac = adapter({"a": a, "b": b}, log_det_jac=True, reduce_log_det_jac=False)

    assert_allclose(log_det_jac["x"], np.concatenate([-np.log(a), np.zeros_like(b)], axis=1))


def test_elementwise_log_det_jac_follows_expand_dims_and_squeeze():
    x = np.random.uniform(0.5, 2.0, size=(2, 3)).astype(np.float32)
    adapter = (
        bf.Adapter()
        .to_array()
        .log("x")
        .expand_dims("x", axis=-1)
        .standardize("x", mean=0.0, std=2.0)
        .squeeze("x", axis=-1)
        .scale("x", by=3.0)
    )

    transformed, forward = adapter({"x": x}, log_det_jac=True, reduce_log_det_jac=False)
    _, inverse = adapter(transformed, inverse=True, log_det_jac=True, reduce_log_det_jac=False)

    expected = -np.log(x) - np.log(np.float32(2.0)) + np.log(np.float32(3.0))
    assert_allclose(forward["x"], expected)
    assert_allclose(inverse["x"], -expected)


@pytest.mark.parametrize("method", ["as_set", "as_time_series"])
def test_elementwise_log_det_jac_follows_set_and_time_series_shapes(method):
    x = np.random.uniform(0.5, 2.0, size=(2, 5)).astype(np.float32)
    adapter = getattr(bf.Adapter().log("x"), method)("x").scale("x", by=2.0)

    transformed, forward = adapter({"x": x}, log_det_jac=True, reduce_log_det_jac=False)
    _, inverse = adapter(transformed, inverse=True, log_det_jac=True, reduce_log_det_jac=False)

    expected = -np.log(x) + np.log(np.float32(2.0))
    assert_allclose(forward["x"], expected[..., None])
    assert_allclose(inverse["x"], -expected)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_coupled_log_det_jac_is_only_summed(batch_size):
    from bayesflow.adapters.transforms import AsSimplex, FilterTransform

    w = np.random.dirichlet(np.ones(3), size=batch_size).astype(np.float32)
    s = np.random.uniform(0.5, 2.0, size=(batch_size, 2)).astype(np.float32)
    data = {"w": w, "s": s}
    adapter = bf.Adapter().as_simplex("w").log("s").concatenate(["w", "s"], into="inference_variables")
    adapter(data)

    _, reduced = adapter(data, log_det_jac=True)
    _, simplex_only = bf.Adapter().as_simplex("w")({"w": w}, log_det_jac=True)

    expected = keras.ops.convert_to_numpy(simplex_only["w"]) - np.sum(np.log(s), axis=-1)
    assert_allclose(reduced["inference_variables"], expected)

    with pytest.raises(ValueError, match="AsSimplex"):
        adapter(data, log_det_jac=True, reduce_log_det_jac=False)

    filtered = bf.Adapter([FilterTransform(include="w", transform_constructor=AsSimplex)])
    assert_allclose(filtered(filtered({"w": w}), inverse=True)["w"], w)
    with pytest.raises(ValueError, match="AsSimplex"):
        filtered({"w": w}, log_det_jac=True, reduce_log_det_jac=False)


def test_filter_transform_log_det_jac_uses_predicate_direction():
    x = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32)
    adapter = bf.Adapter().standardize(predicate=lambda key, value, inverse: inverse, mean=0.0, std=2.0)

    _, forward = adapter({"x": x}, log_det_jac=True)
    _, inverse = adapter({"x": x}, inverse=True, log_det_jac=True)

    assert forward == {}
    assert_allclose(inverse["x"], np.asarray([3 * np.log(2.0)], dtype=np.float32))
