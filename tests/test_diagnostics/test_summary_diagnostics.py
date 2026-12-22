from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import mahalanobis

import bayesflow.diagnostics as diag


def _samples():
    rng = np.random.default_rng(42)
    return rng.normal(size=(10, 3)), rng.normal(size=(32, 3)), rng.normal(size=(17, 3))


def test_mahalanobis_scores_match_scipy():
    observed, reference, _ = _samples()
    mean = reference.mean(axis=0)
    precision = np.linalg.inv(np.cov(reference, rowvar=False))
    expected = [mahalanobis(x, mean, precision) for x in observed]
    actual = diag.mahalanobis_scores(observed, reference)
    assert actual.shape == (10,)
    np.testing.assert_allclose(actual, expected)
    assert diag.mahalanobis_scores(observed[:1], reference).shape == (1,)


def test_legacy_mahalanobis_is_still_the_mean():
    observed, reference, _ = _samples()
    legacy = diag.mahalanobis_distance(observed, reference)
    assert np.shape(legacy) == ()
    np.testing.assert_allclose(legacy, diag.mahalanobis_scores(observed, reference).mean())


def test_mahalanobis_singular_and_one_dimensional():
    reference = np.array([[-1.0], [0.0], [1.0]])
    observed = np.array([[0.0], [2.0]])
    np.testing.assert_allclose(diag.mahalanobis_scores(observed, reference), [0, 2])
    reference = np.column_stack((reference, reference, np.ones(3)))
    observed = np.column_stack((observed, observed, np.zeros(2)))
    np.testing.assert_allclose(diag.mahalanobis_scores(observed, reference), [0, 2])
    with np.testing.assert_raises_regex(ValueError, "positive definite"):
        diag.mahalanobis_scores(observed, reference, norm="linf")


def test_mahalanobis_feature_rescaling():
    reference = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
    observed = 10.0 * np.eye(2)
    expected = 10.0 / np.sqrt(4.0 / 3.0)  # Each feature has sample variance 4/3.
    for scale in ([1e8, 1.0], [1e-8, 1.0]):
        for norm in ("l2", "linf"):
            scores = diag.mahalanobis_scores(observed * scale, reference * scale, norm=norm)
            np.testing.assert_allclose(scores, [expected, expected])


def test_linf_rejects_collinear_features():
    reference = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]])
    observed = np.array([[0.0, 1.0]])
    for scale in ([1.0, 1.0], [1.0, 10.0], [1.0, 1e8]):
        with np.testing.assert_raises_regex(ValueError, "positive definite"):
            diag.mahalanobis_scores(observed * scale, reference * scale, norm="linf")


def test_l2_preserves_singular_pseudoinverse():
    reference = np.array([[-1.0, -2.0], [0.0, 0.0], [1.0, 2.0]])
    # The covariance is v v.T for v = (1, 2). Its pseudoinverse is v v.T / 25.
    scores = diag.mahalanobis_scores(np.array([[1.0, 0.0]]), reference)
    np.testing.assert_allclose(scores, [0.2])


def test_legacy_mahalanobis_preserves_pseudoinverse():
    reference = np.array([[-1e8, -1], [-1e8, 1], [1e8, -1], [1e8, 1]])
    observed = np.array([[0.0, 10.0], [1e8, 0.0]])
    precision = np.linalg.pinv(np.cov(reference, rowvar=False), hermitian=True)
    expected = np.mean([mahalanobis(x, reference.mean(axis=0), precision) for x in observed])
    np.testing.assert_allclose(diag.mahalanobis_distance(observed, reference), expected)


def test_whitened_norms_follow_cholesky_coordinates():
    observed, reference, _ = _samples()
    chol = np.linalg.cholesky(np.cov(reference, rowvar=False))
    z = np.linalg.solve(chol, (observed - reference.mean(axis=0)).T).T
    for norm, order in [("l2", 2), ("linf", np.inf)]:
        scores = diag.mahalanobis_scores(observed, reference, norm=norm)
        np.testing.assert_allclose(scores, np.linalg.norm(z, ord=order, axis=1))


def test_ledoit_wolf_shrinkage():
    # A non-diagonal example with shrinkage strictly between zero and one.
    reference = np.array([[-2, 0], [-1, 0], [0, 1], [1, 0], [2, -1]], dtype=float)
    observed = np.eye(2)
    outer = reference[:, :, None] * reference[:, None, :]
    empirical = outer.mean(axis=0)
    target = np.trace(empirical) * np.eye(2) / 2
    beta = np.sum((outer - empirical) ** 2) / len(reference) ** 2
    weight = beta / np.sum((empirical - target) ** 2)
    assert 0 < weight < 1
    chol = np.linalg.cholesky((1 - weight) * empirical + weight * target)
    z = np.linalg.solve(chol, observed.T).T
    for norm, order in [("l2", 2), ("linf", np.inf)]:
        scores = diag.mahalanobis_scores(observed, reference, norm=norm, covariance="ledoit_wolf")
        np.testing.assert_allclose(scores, np.linalg.norm(z, ord=order, axis=1))


def test_fitted_diagnostic_reuses_fixed_reference():
    observed, reference, _ = _samples()
    score = diag.fit_summary_diagnostic(reference, method="mahalanobis")
    expected = diag.mahalanobis_scores(observed, reference)
    reference[:] = 0
    np.testing.assert_allclose(np.concatenate([score(observed[:3]), score(observed[3:])]), expected)


def test_invalid_summary_inputs():
    from unittest.mock import patch

    from bayesflow.diagnostics.metrics import model_misspecification

    observed, reference, _ = _samples()
    for bad in (reference[:0], reference[:1], reference[:, :0], reference[:, 0], reference * np.nan):
        with np.testing.assert_raises(ValueError):
            diag.fit_summary_diagnostic(bad)
    for dtype in (bool, complex, object, "U1", "V2", [("x", "f4")]):
        with np.testing.assert_raises_regex(ValueError, "real numeric"):
            diag.fit_summary_diagnostic(np.zeros((2, 2), dtype=dtype))
    with patch.object(model_misspecification, "fit_summary_diagnostic", side_effect=AssertionError("Unexpected fit.")):
        for score in (diag.mahalanobis_scores, diag.mmd_scores, diag.density_scores):
            for bad in (observed[:, :1], observed[0], observed[:0], observed * np.inf):
                with np.testing.assert_raises(ValueError):
                    score(bad, reference)
    for options in ({"method": "other"}, {"norm": "l1"}, {"covariance": "unknown"}):
        with np.testing.assert_raises(ValueError):
            diag.fit_summary_diagnostic(reference, **options)


def test_independent_calibration_uses_all_supplied_rows():
    observed, reference, calibration = _samples()
    result = diag.summary_space_diagnostics(
        observed, reference, calibration, norm="linf", num_null_samples=2, quantiles=(0.9, 0.1)
    )
    expected = diag.mahalanobis_scores(calibration, reference, norm="linf")
    np.testing.assert_allclose(result["scores"], diag.mahalanobis_scores(observed, reference, norm="linf"))
    np.testing.assert_allclose(result["calibration_scores"], expected)
    np.testing.assert_allclose(result["quantiles"], np.quantile(expected, [0.9, 0.1]))
    assert result["calibration_method"] == "independent"


def test_bootstrap_calibration_samples_single_rows_with_replacement():
    observed, reference, _ = _samples()
    result = diag.summary_space_diagnostics(observed, reference, num_null_samples=80, seed=3)
    indices = np.random.default_rng(3).integers(len(reference), size=80)
    expected = diag.mahalanobis_scores(reference[indices], reference)
    assert result["scores"].shape == (10,)
    assert result["calibration_scores"].shape == (80,)
    assert result["calibration_method"] == "bootstrap"
    np.testing.assert_allclose(result["calibration_scores"], expected)
    np.testing.assert_allclose(result["quantiles"], np.quantile(expected, [0.05, 0.95]))
    single = diag.summary_space_diagnostics(observed[:1], reference, num_null_samples=80, seed=3)
    np.testing.assert_array_equal(single["calibration_scores"], result["calibration_scores"])
    np.testing.assert_allclose(single["scores"], result["scores"][:1])


def test_calibration_has_no_observation_leakage():
    observed, reference, calibration = _samples()
    result = diag.summary_space_diagnostics(observed, reference, calibration, center=True)
    shifted = diag.summary_space_diagnostics(1e4 * observed, reference, calibration, center=True)
    np.testing.assert_array_equal(result["quantiles"], shifted["quantiles"])
    expected = diag.mahalanobis_scores(calibration, reference)
    np.testing.assert_allclose(result["offset"], expected.mean())
    np.testing.assert_allclose(result["calibration_scores"], expected - expected.mean(), atol=1e-14)
    np.testing.assert_allclose(result["scores"], diag.mahalanobis_scores(observed, reference) - expected.mean())
    assert diag.summary_space_diagnostics(observed, reference, calibration, quantiles=None)["quantiles"] is None


def test_invalid_summary_estimator():
    observed, reference, _ = _samples()
    for estimator in (object(), SimpleNamespace(summarize=None)):
        with np.testing.assert_raises_regex(ValueError, "estimator.*callable.*summarize"):
            diag.summary_space_diagnostics({"x": observed}, {"x": reference}, estimator=estimator)


def test_summary_estimator_input_mismatch():
    observed, reference, calibration = _samples()
    with np.testing.assert_raises_regex(ValueError, "reference_samples.*estimator"):
        diag.summary_space_diagnostics({"x": observed}, {"x": reference})

    estimator = SimpleNamespace(summarize=lambda data: data["x"])
    with np.testing.assert_raises_regex(ValueError, "calibration_samples.*mapping"):
        diag.summary_space_diagnostics({"x": observed}, {"x": reference}, calibration, estimator=estimator)


def test_bayesflow_estimator_without_summary_network():
    from bayesflow.estimators import BasicEstimator

    observed, reference, _ = _samples()
    estimator = BasicEstimator(inference_network=None, summary_network=None)
    with np.testing.assert_raises_regex(ValueError, "Summary network"):
        diag.summary_space_diagnostics({"x": observed}, {"x": reference}, estimator=estimator)


def test_summarize_each_provided_split_once():
    observed, reference, calibration = _samples()

    class Estimator:
        def __init__(self):
            self.calls = []

        def summarize(self, data):
            self.calls.append(len(data["x"]))
            return data["x"]

    estimator = Estimator()
    actual = diag.summary_space_diagnostics({"x": observed}, {"x": reference}, {"x": calibration}, estimator=estimator)
    assert sorted(estimator.calls) == sorted([len(observed), len(reference), len(calibration)])
    expected = diag.summary_space_diagnostics(observed, reference, calibration)
    for key in ("scores", "calibration_scores", "quantiles"):
        np.testing.assert_allclose(actual[key], expected[key])


def test_invalid_calibration_options():
    observed, reference, calibration = _samples()
    for bad in (-1, 0, 1.5, True):
        with np.testing.assert_raises_regex(ValueError, "num_null_samples"):
            diag.summary_space_diagnostics(observed, reference, num_null_samples=bad)
    for bad in ((), (-0.1,), (1.01,), (np.nan,), [[0.1]]):
        with np.testing.assert_raises_regex(ValueError, "quantiles"):
            diag.summary_space_diagnostics(observed, reference, quantiles=bad)
    with np.testing.assert_raises_regex(ValueError, "calibration_samples"):
        diag.summary_space_diagnostics(observed, reference, calibration[:, :1])


def test_mmd_singletons_differ_from_batch_mmd():
    reference = np.array([[-1.0], [1.0]])
    # Median squared distance = 4. The batch comparison would yield zero.
    expected = np.sqrt((1 - np.exp(-0.5)) / 2)
    scores = diag.mmd_scores(reference, reference, kernel="rbf")
    np.testing.assert_allclose(scores, [expected, expected])


def test_mmd_preserves_small_positive_distances():
    reference = np.zeros((3, 1))
    distances = np.array([0.0, 1e-12, 1e-9, 1e-8])
    observed = distances[:, None]
    rbf = diag.mmd_scores(observed, reference, bandwidth=1.0)
    imq = diag.mmd_scores(observed, reference, kernel="imq", scales=(1.0,))
    # Against a point mass, the leading terms have relative errors of order distance squared.
    expected = [distances, np.sqrt(2.0) * distances]
    np.testing.assert_allclose([rbf, imq], expected, rtol=1e-12, atol=0.0)


def test_mmd_handles_overflowing_squared_distances():
    reference = np.zeros((2, 1))
    observed = np.array([[1e200]])
    # The cross-kernel vanishes even when the squared distance exceeds float64 range.
    scores = diag.mmd_scores(observed, reference, kernel="imq", scales=(0.25, 4.0))
    np.testing.assert_allclose(scores, [2.0])


def test_mmd_matches_dense_kernel_for_both_kernels():
    observed, reference, _ = _samples()
    all_samples = np.concatenate((reference, observed))
    dist2 = ((all_samples[:, None, :] - all_samples[None, :, :]) ** 2).sum(axis=-1)
    n = len(reference)
    for kernel, options, matrix in [
        ("rbf", {"bandwidth": 1.7}, np.exp(-dist2 / (2 * 1.7**2))),
        ("imq", {"scales": (0.25, 4.0)}, 0.25 / (0.25 + dist2) + 4.0 / (4.0 + dist2)),
    ]:
        expected = np.sqrt(matrix.diagonal()[n:] + matrix[:n, :n].mean() - 2 * matrix[n:, :n].mean(axis=1))
        for chunk_size in (1, 7, 128):
            actual = diag.mmd_scores(observed, reference, kernel=kernel, chunk_size=chunk_size, **options)
            np.testing.assert_allclose(actual, expected)


def test_mmd_fixed_bandwidth_and_reference_are_reused():
    observed, reference, calibration = _samples()
    score = diag.fit_summary_diagnostic(reference, method="mmd", max_pairs=19, bandwidth_seed=13)
    expected = diag.summary_space_diagnostics(
        observed, reference, calibration, method="mmd", max_pairs=19, bandwidth_seed=13
    )
    reference[:] = 0
    np.testing.assert_allclose(score(observed), expected["scores"])
    np.testing.assert_allclose(score(calibration), expected["calibration_scores"])


def test_mmd_duplicate_and_constant_references():
    reference = np.array([[0.0], [0.0], [2.0]])
    observed = np.array([[0.0], [1.0]])
    np.testing.assert_allclose(
        diag.mmd_scores(observed, reference), diag.mmd_scores(observed, reference, bandwidth=2.0)
    )
    for kernel in ("rbf", "imq"):
        scores = diag.mmd_scores(observed, np.zeros_like(reference), kernel=kernel)
        assert scores[0] == 0
        assert scores[1] > 0


def test_mmd_invalid_options():
    observed, reference, _ = _samples()
    for options in [
        {"kernel": "unknown"},
        {"kernel": "rbf", "scales": [1.0]},
        {"bandwidth": 0.0},
        {"bandwidth": np.inf},
        {"kernel": "imq", "bandwidth": 1.5},
        {"kernel": "imq", "scales": []},
        {"kernel": "imq", "scales": [-1, 3]},
        {"chunk_size": 0},
        {"max_pairs": -1},
    ]:
        with np.testing.assert_raises(ValueError):
            diag.mmd_scores(observed, reference, **options)


def _fitted_flow_nll(model, samples, reference):
    import keras

    centered = samples - reference.mean(axis=0, dtype=np.float64)
    data = {"inference_variables": centered.astype(keras.config.floatx())}
    return -np.asarray(model.log_prob(data), dtype=np.float64)


def test_density_validates_inputs_before_training():
    from unittest.mock import patch

    from bayesflow.estimators import BasicEstimator

    observed, reference, _ = _samples()
    with patch.object(BasicEstimator, "fit", side_effect=AssertionError("Unexpected training.")):
        with np.testing.assert_raises_regex(ValueError, "features"):
            diag.density_scores(observed[:, :1], reference)
        with np.testing.assert_raises_regex(ValueError, "at least two features"):
            diag.fit_summary_diagnostic(reference[:, :1], method="density")
        with np.testing.assert_raises_regex(ValueError, "log_prob"):
            diag.fit_summary_diagnostic(reference, method="density", network=object())
        for option in ("epochs", "batch_size"):
            with np.testing.assert_raises_regex(ValueError, option):
                diag.fit_summary_diagnostic(reference, method="density", **{option: 0})


def test_density_preserves_large_translation(random_seed):
    import keras

    from bayesflow.networks import CouplingFlow

    reference = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    observed = np.array([[0.0, 0.0], [2.0, 0.0], [3.0, -1.0]])
    calibration = np.array([[0.5, -0.5], [1.0, 1.0], [2.0, -1.0]])

    def diagnose(shift):
        # Match initialization and use a single batch to isolate the effect of translation.
        keras.utils.set_random_seed(random_seed)
        return diag.summary_space_diagnostics(
            observed + shift,
            reference + shift,
            calibration + shift,
            method="density",
            network=CouplingFlow(depth=1, subnet_kwargs={"widths": (8,)}),
            epochs=1,
            batch_size=len(reference),
        )

    baseline = diagnose(0.0)
    shifted = diagnose(np.array([1e8, -1e8]))
    assert np.ptp(baseline["scores"]) > 0
    for key in ("scores", "calibration_scores", "quantiles"):
        np.testing.assert_allclose(shifted[key], baseline[key], rtol=1e-5, atol=1e-6)


def test_density_scores_default_network():
    import keras

    from bayesflow.networks import CouplingFlow

    observed, reference, _ = _samples()
    history = keras.callbacks.History()
    scores = diag.density_scores(observed, reference, epochs=1, callbacks=[history])
    assert isinstance(history.model.inference_network, CouplingFlow)
    expected = _fitted_flow_nll(history.model, observed, reference)
    np.testing.assert_allclose(scores, expected, rtol=1e-5, atol=1e-6)


def test_density_fits_once_and_centers_on_calibration():
    import keras

    from bayesflow.networks import CouplingFlow

    observed, reference, calibration = _samples()
    network = CouplingFlow(depth=1, subnet_kwargs={"widths": (8,)})
    starts = []
    counter = keras.callbacks.LambdaCallback(on_train_begin=lambda logs: starts.append(1))
    result = diag.summary_space_diagnostics(
        observed,
        reference,
        calibration,
        method="density",
        network=network,
        epochs=1,
        batch_size=16,
        callbacks=[counter],
        center=True,
    )
    assert len(starts) == 1
    assert counter.model.inference_network is network

    cal = _fitted_flow_nll(counter.model, calibration, reference)
    scores = _fitted_flow_nll(counter.model, observed, reference)
    offset = cal.mean()
    np.testing.assert_allclose(result["offset"], offset)
    np.testing.assert_allclose(result["scores"], scores - offset, atol=1e-6)
    np.testing.assert_allclose(result["calibration_scores"], cal - offset, atol=1e-6)
    np.testing.assert_allclose(result["quantiles"], np.quantile(cal - offset, [0.05, 0.95]), atol=1e-6)


def test_bayesflow_flow_trains_and_scores_single_datasets():
    from bayesflow.networks import CouplingFlow

    observed, reference, _ = _samples()
    score = diag.fit_summary_diagnostic(
        reference[:, :2],
        method="density",
        network=CouplingFlow(depth=1, subnet_kwargs={"widths": (8,)}),
        epochs=1,
        batch_size=16,
    )
    scores = score(observed[:, :2])
    singletons = [score(row[None, :2]) for row in observed]
    assert scores.shape == (len(observed),)
    assert all(single.shape == (1,) for single in singletons)
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(np.concatenate(singletons), scores, rtol=1e-4, atol=1e-5)


def test_bayesflow_learned_and_precomputed_summaries_match(summary_network, adapter):
    from bayesflow.estimators import BasicEstimator

    estimator = BasicEstimator(adapter=adapter, inference_network=None, summary_network=summary_network)
    rng = np.random.default_rng(42)
    splits = [{"observables": rng.normal(size=(size, 5))} for size in (3, 32, 7)]
    raw = diag.summary_space_diagnostics(*splits, estimator=estimator, method="mmd")
    summaries = [estimator.summarize(split) for split in splits]
    precomputed = diag.summary_space_diagnostics(*summaries, method="mmd")
    for key in ("scores", "calibration_scores", "quantiles"):
        np.testing.assert_allclose(raw[key], precomputed[key])


def test_bfloat16_summaries_are_supported(adapter):
    from bayesflow.estimators import BasicEstimator
    from tests.utils import MeanStdSummaryNetwork

    network = MeanStdSummaryNetwork(dtype="mixed_bfloat16")
    estimator = BasicEstimator(adapter=adapter, inference_network=None, summary_network=network)
    splits = [{"observables": x} for x in _samples()]
    summaries = [estimator.summarize(split) for split in splits]
    assert all(x.dtype.name == "bfloat16" for x in summaries)

    expected = diag.summary_space_diagnostics(*(x.astype(np.float64) for x in summaries))
    learned = diag.summary_space_diagnostics(*splits, estimator=estimator)
    precomputed = diag.summary_space_diagnostics(*summaries)
    for key in ("scores", "calibration_scores", "quantiles"):
        np.testing.assert_allclose(learned[key], expected[key])
        np.testing.assert_allclose(precomputed[key], expected[key])

    for value in (np.nan, np.inf):
        with np.testing.assert_raises_regex(ValueError, "finite"):
            diag.fit_summary_diagnostic(np.full_like(summaries[1], value))


def test_scoring_one_dataset_at_a_time_matches_joint_scoring():
    observed, reference, _ = _samples()
    for method, options in [
        ("mahalanobis", {"norm": "l2"}),
        ("mahalanobis", {"norm": "linf", "covariance": "ledoit_wolf"}),
        ("mmd", {"kernel": "imq"}),
        ("mmd", {"kernel": "rbf"}),
    ]:
        score = diag.fit_summary_diagnostic(reference, method=method, **options)
        singletons = np.concatenate([score(row[None, :]) for row in observed])
        np.testing.assert_allclose(score(observed), singletons)
        result = diag.summary_space_diagnostics(observed, reference, method=method, seed=3, **options)
        np.testing.assert_allclose(result["scores"], singletons)
        assert result["calibration_scores"].shape == (100,)


def test_invalid_bandwidth():
    observed, reference, _ = _samples()
    for bandwidth in ("bad", True, False, 0.0, -1.0, 1j, [1.0], 1e-200, 1e200, np.nan, np.inf):
        with np.testing.assert_raises_regex(ValueError, "bandwidth"):
            diag.mmd_scores(observed, reference, bandwidth=bandwidth)


def test_density_bootstrap_reuses_fitted_network(summary_network, adapter):
    import keras

    from bayesflow.estimators import BasicEstimator
    from bayesflow.networks import CouplingFlow

    observed, reference, _ = _samples()
    estimator = BasicEstimator(adapter=adapter, inference_network=None, summary_network=summary_network)
    network = CouplingFlow(depth=1, subnet_kwargs={"widths": (8,)})
    history = keras.callbacks.History()
    result = diag.summary_space_diagnostics(
        {"observables": observed},
        {"observables": reference},
        estimator=estimator,
        method="density",
        network=network,
        epochs=1,
        batch_size=16,
        callbacks=[history],
        num_null_samples=40,
        seed=3,
    )
    assert result["calibration_method"] == "bootstrap"
    assert history.model.inference_network is network

    # Evaluate precomputed summaries with the same model to avoid a second random fit.
    indices = np.random.default_rng(3).integers(len(reference), size=40)
    ref = estimator.summarize({"observables": reference})
    obs = estimator.summarize({"observables": observed})
    for key, samples in (("calibration_scores", ref[indices]), ("scores", obs)):
        expected = _fitted_flow_nll(history.model, samples, ref)
        np.testing.assert_allclose(result[key], expected, rtol=1e-5, atol=1e-6)
