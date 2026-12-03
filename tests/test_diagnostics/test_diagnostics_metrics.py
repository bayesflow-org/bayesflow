import keras
import numpy as np
import pytest
from scipy.spatial.distance import mahalanobis
from scipy.special import expit
from scipy.stats import binom

import bayesflow as bf
from bayesflow.utils.exceptions import ShapeError


def num_variables(x: dict):
    return sum(arr.shape[-1] for arr in x.values())


def test_metric_calibration_error(random_estimates, random_targets, var_names):
    # basic functionality: automatic variable names
    out = bf.diagnostics.metrics.calibration_error(random_estimates, random_targets)
    assert list(out.keys()) == ["values", "metric_name", "variable_names"]
    assert out["values"].shape == (num_variables(random_estimates),)
    assert out["metric_name"] == "Calibration Error"
    assert out["variable_names"] == ["beta_0", "beta_1", "sigma"]

    # user specified variable names
    out = bf.diagnostics.metrics.calibration_error(
        estimates=random_estimates,
        targets=random_targets,
        variable_names=var_names,
    )
    assert out["variable_names"] == var_names

    # user-specifed keys and scalar variable
    out = bf.diagnostics.metrics.calibration_error(
        estimates=random_estimates,
        targets=random_targets,
        variable_keys="sigma",
    )
    assert out["values"].shape == (random_estimates["sigma"].shape[-1],)
    assert out["variable_names"] == ["sigma"]

    # test without aggregation
    out = bf.diagnostics.metrics.calibration_error(random_estimates, random_targets, resolution=20, aggregation=None)
    assert out["values"].shape == (20, num_variables(random_estimates))

    # test quantities
    test_quantities = {
        r"$\beta_1 + \beta_2$": lambda data: np.sum(data["beta"], axis=-1),
        r"$\beta_1 \cdot \beta_2$": lambda data: np.prod(data["beta"], axis=-1),
    }
    out = bf.diagnostics.metrics.calibration_error(random_estimates, random_targets, test_quantities=test_quantities)
    assert out["values"].shape[0] == len(test_quantities) + num_variables(random_estimates)


def test_posterior_contraction(random_estimates, random_targets):
    # basic functionality: automatic variable names
    out = bf.diagnostics.metrics.posterior_contraction(random_estimates, random_targets)
    assert list(out.keys()) == ["values", "metric_name", "variable_names"]
    assert out["values"].shape == (num_variables(random_estimates),)
    assert out["metric_name"] == "Posterior Contraction"
    assert out["variable_names"] == ["beta_0", "beta_1", "sigma"]
    # test without aggregation
    out = bf.diagnostics.metrics.posterior_contraction(random_estimates, random_targets, aggregation=None)
    assert out["values"].shape == (random_estimates["sigma"].shape[0], num_variables(random_estimates))

    # test quantities
    test_quantities = {
        r"$\beta_1 + \beta_2$": lambda data: np.sum(data["beta"], axis=-1),
        r"$\beta_1 \cdot \beta_2$": lambda data: np.prod(data["beta"], axis=-1),
    }
    out = bf.diagnostics.metrics.posterior_contraction(
        random_estimates, random_targets, test_quantities=test_quantities
    )
    assert out["values"].shape[0] == len(test_quantities) + num_variables(random_estimates)


def test_posterior_z_score(random_estimates, random_targets):
    # basic functionality: automatic variable names
    out = bf.diagnostics.metrics.posterior_z_score(random_estimates, random_targets)
    assert list(out.keys()) == ["values", "metric_name", "variable_names"]
    assert out["values"].shape == (num_variables(random_estimates),)
    assert out["metric_name"] == "Posterior z-score"
    assert out["variable_names"] == ["beta_0", "beta_1", "sigma"]
    # test without aggregation
    out = bf.diagnostics.metrics.posterior_z_score(random_estimates, random_targets, aggregation=None)
    assert out["values"].shape == (random_estimates["sigma"].shape[0], num_variables(random_estimates))

    # test quantities
    test_quantities = {
        r"$\beta_1 + \beta_2$": lambda data: np.sum(data["beta"], axis=-1),
        r"$\beta_1 \cdot \beta_2$": lambda data: np.prod(data["beta"], axis=-1),
    }
    out = bf.diagnostics.metrics.posterior_z_score(random_estimates, random_targets, test_quantities=test_quantities)
    assert out["values"].shape[0] == len(test_quantities) + num_variables(random_estimates)


def test_root_mean_squared_error(random_estimates, random_targets):
    # basic functionality: automatic variable names
    out = bf.diagnostics.metrics.root_mean_squared_error(random_estimates, random_targets)
    assert list(out.keys()) == ["values", "metric_name", "variable_names"]
    assert out["values"].shape == (num_variables(random_estimates),)
    assert out["metric_name"] == "NRMSE"
    assert out["variable_names"] == ["beta_0", "beta_1", "sigma"]

    # test quantities
    test_quantities = {
        r"$\beta_1 + \beta_2$": lambda data: np.sum(data["beta"], axis=-1),
        r"$\beta_1 \cdot \beta_2$": lambda data: np.prod(data["beta"], axis=-1),
    }
    out = bf.diagnostics.metrics.root_mean_squared_error(
        random_estimates, random_targets, test_quantities=test_quantities
    )
    assert out["values"].shape[0] == len(test_quantities) + num_variables(random_estimates)


def test_canonical_correlation_metric_with_dict_inputs():
    summaries = {
        "summary": np.array(
            [
                [0.0, 1.0],
                [1.0, 0.0],
                [2.0, 1.0],
                [3.0, 2.0],
            ]
        )
    }
    sims = {"x": summaries["summary"][:, None, :]}

    out = bf.diagnostics.metrics.canonical_correlation_metric(
        summaries,
        sims,
        summary_keys="summary",
        target_keys="x",
    )

    assert list(out.keys()) == [
        "values",
        "metric_name",
        "variable_names",
    ]
    assert np.allclose(out["values"], [1.0, 1.0])
    assert out["metric_name"] == "Canonical Correlation Metric"
    assert out["variable_names"] == ["canonical_correlation_1", "canonical_correlation_2"]


def test_classifier_two_sample_test(random_samples_a, random_samples_b):
    c2st = bf.diagnostics.metrics.classifier_two_sample_test

    # a single number is returned, which is 0.5 for identical and larger for differing distributions
    metric = c2st(estimates=random_samples_a[:2000], targets=random_samples_a[2000:4000], cross_validation_splits=1)
    assert 0.55 > metric > 0.45

    metric = c2st(estimates=random_samples_a[:2000], targets=random_samples_b[:2000], cross_validation_splits=1)
    assert metric > 0.55

    # all statistics of all splits are returned; the conformal test is included automatically whenever
    # a dictionary is returned, and detects the difference
    metrics = c2st(
        estimates=random_samples_a[:2000],
        targets=random_samples_b[:2000],
        cross_validation_splits=3,
        return_metric_only=False,
    )
    assert len(metrics["scores"]) == len(metrics["conformal_p_values"]) == 3
    assert (np.array(metrics["scores"]) > 0.55).all()
    assert metrics["auc"] > 0.55
    assert metrics["regression_statistic"] > 0
    assert len(metrics["classifiers"]) == len(metrics["histories"]) == 3
    assert metrics["conformal_p_value"] < 0.01

    # unequal sample sizes: the classifier is trained with class weights and both the conformal test and
    # the rank-based statistics stay calibrated for samples from the same distribution
    metrics = c2st(
        estimates=random_samples_a[:3000],
        targets=random_samples_a[3000:4000],
        cross_validation_splits=1,
        conformal=True,
    )
    assert 0.4 < metrics["auc"] < 0.6
    assert metrics["conformal_p_value"] > 0.001
    assert "classifiers" not in metrics

    # the permutation p-values are resolved up to 1 / (num_permutations + 1). The two distributions differ
    # clearly, so the rank-based statistic attains the smallest possible p-value.
    num_permutations = 3
    metrics = c2st(
        estimates=random_samples_a[:1000],
        targets=random_samples_b[:1000],
        cross_validation_splits=1,
        max_epochs=20,
        num_permutations=num_permutations,
    )
    p_values = metrics["permutation_p_values"]
    assert set(p_values) == {"score", "regression_statistic", "auc"}
    assert all(1 / (num_permutations + 1) <= p <= 1 for p in p_values.values())
    assert p_values["auc"] == pytest.approx(1 / (num_permutations + 1))

    # a compiled model, an uncompiled model and a callable returning one are all accepted as classifiers
    def build_classifier():
        return keras.Sequential(
            [
                keras.layers.Dense(16, activation="relu"),
                keras.layers.Dense(1, activation="sigmoid"),
            ]
        )

    compiled = build_classifier()
    compiled.build((None, random_samples_a.shape[-1]))
    compiled.compile(
        optimizer=keras.optimizers.SGD(learning_rate=0.05), loss="binary_crossentropy", metrics=["accuracy"]
    )
    weights = [w.copy() for w in compiled.get_weights()]

    for classifier in (compiled, build_classifier(), build_classifier):
        metric = c2st(
            estimates=random_samples_a[:500],
            targets=random_samples_b[:500],
            classifier=classifier,
            cross_validation_splits=1,
            max_epochs=5,
        )
        assert 0 <= metric <= 1

    # the classifier that was passed in is cloned, not trained
    assert all(np.array_equal(before, after) for before, after in zip(weights, compiled.get_weights()))

    with pytest.raises(TypeError):
        c2st(estimates=random_samples_a, targets=random_samples_b, classifier="not-a-model", max_epochs=1)

    # the seed makes the splits, the conformal tie-breaking and the permutations reproducible
    kwargs = dict(
        estimates=random_samples_a[:400],
        targets=random_samples_b[:400],
        cross_validation_splits=1,
        max_epochs=5,
        conformal=True,
        num_permutations=2,
    )
    first, second, other = [c2st(**kwargs, seed=seed) for seed in (42, 42, 7)]
    keys = ("score", "auc", "regression_statistic", "conformal_p_value")
    assert all(first[key] == second[key] for key in keys)
    assert any(first[key] != other[key] for key in keys)


def test_local_classifier_two_sample_test():
    c2st = bf.diagnostics.metrics.classifier_two_sample_test
    rng = np.random.default_rng(2026)
    n = 1000

    # true pairs (theta, x) against approximate pairs whose parameters ignore the observation
    theta = rng.normal(size=(n, 2))
    x = theta + 0.1 * rng.normal(size=(n, 2))
    theta_approx = rng.normal(size=(n, 2))

    # flat conditions are appended as columns; the marginals of theta agree, so only the local test detects it
    metric = c2st(estimates=theta_approx, targets=theta, conditions=x, cross_validation_splits=1, max_epochs=30)
    assert metric > 0.7

    # set-valued conditions are summarized by a summary network trained jointly with the classifier
    x_set = theta[:, None, :] + 0.1 * rng.normal(size=(n, 10, 2))
    results = c2st(
        estimates=theta_approx,
        targets=theta,
        conditions=x_set,
        summary_network=bf.networks.DeepSet(summary_dim=4),
        cross_validation_splits=1,
        max_epochs=30,
        return_metric_only=False,
    )
    assert results["score"] > 0.7
    assert len(results["classifiers"][0].inputs) == 2


def test_classifier_two_sample_test_sklearn(random_samples_a, random_samples_b):
    ensemble = pytest.importorskip("sklearn.ensemble")
    c2st = bf.diagnostics.metrics.classifier_two_sample_test
    forest = ensemble.RandomForestClassifier(n_estimators=5, random_state=0)

    # a scikit-learn style instance (cloned, not fit) and a class or callable building one are accepted
    for classifier in (forest, ensemble.RandomForestClassifier):
        results = c2st(
            estimates=random_samples_a[:1000],
            targets=random_samples_b[:1000],
            classifier=classifier,
            cross_validation_splits=2,
            return_metric_only=False,
        )
        assert results["score"] > 0.55 and results["auc"] > 0.55 and results["conformal_p_value"] < 0.01
        assert all(isinstance(c, ensemble.RandomForestClassifier) for c in results["classifiers"])
    assert not hasattr(forest, "estimators_")

    # local C2ST with flat conditions; the marginals of theta agree, so only the observations reveal the difference
    rng = np.random.default_rng(2026)
    theta = rng.normal(size=(1000, 2))
    x = theta + 0.1 * rng.normal(size=(1000, 2))
    metric = c2st(estimates=rng.normal(size=(1000, 2)), targets=theta, conditions=x, classifier=forest)
    assert metric > 0.7


def test_classifier_two_sample_test_statistics():
    """Unit tests for the test statistics, using synthetic classifier scores."""
    from bayesflow.diagnostics.metrics.classifier_two_sample_test import (
        _make_splits,
        _predict_scores,
        area_under_the_curve,
        conformal_test,
        regression_statistic,
    )

    rng = np.random.default_rng(2026)

    # the AUC matches its definition, including the treatment of ties
    scores_a = rng.integers(0, 5, size=50).astype(float)
    scores_b = rng.integers(0, 5, size=70).astype(float)
    pairwise = (scores_a[:, None] > scores_b[None, :]) + 0.5 * (scores_a[:, None] == scores_b[None, :])
    assert area_under_the_curve(scores_a, scores_b) == pytest.approx(np.mean(pairwise))

    # the regression statistic is zero for an uninformative and maximal for a perfect classifier
    labels = np.r_[np.zeros(500), np.ones(500)]
    assert regression_statistic(np.full(1000, 0.5), labels) == pytest.approx(0.0)
    assert regression_statistic(labels, labels) == pytest.approx(0.25)

    # a classifier trained with balancing class weights predicts 0.5 under the null, whatever the class sizes
    unbalanced = np.r_[np.zeros(750), np.ones(250)]
    assert regression_statistic(np.full(1000, 0.5), unbalanced, prior=0.5) == pytest.approx(0.0)
    assert regression_statistic(np.full(1000, 0.25), unbalanced) == pytest.approx(0.0)

    # the ranking scores are the pre-sigmoid log-odds when the classifier ends in a dense sigmoid unit,
    # so they stay distinct where the float32 probabilities saturate to 1
    model = keras.Sequential([keras.layers.Dense(1, activation="sigmoid")])
    model.build((None, 1))
    model.layers[-1].set_weights([np.array([[20.0]]), np.array([0.0])])
    x = np.array([[1.0], [2.0], [3.0], [4.0]], dtype="float32")
    ranking_scores = _predict_scores(model, x)
    assert len(np.unique(np.asarray(model.predict(x, verbose=0)))) == 1
    assert np.allclose(ranking_scores, [20.0, 40.0, 60.0, 80.0])

    # away from saturation, the probabilities match the model output
    model.layers[-1].set_weights([np.array([[0.5]]), np.array([0.1])])
    ranking_scores = _predict_scores(model, x)
    probabilities = np.asarray(model.predict(x, verbose=0)).reshape(-1)
    assert np.allclose(expit(ranking_scores), probabilities, atol=1e-6)
    assert np.allclose(ranking_scores, 0.5 * x.reshape(-1) + 0.1)

    # models that do not end in a dense sigmoid unit fall back to the log-odds of their probabilities
    fallback = keras.Sequential([keras.layers.Dense(1), keras.layers.Activation("sigmoid")])
    fallback.build((None, 1))
    ranking_scores = _predict_scores(fallback, x)
    probabilities = np.asarray(fallback.predict(x, verbose=0)).reshape(-1)
    assert np.allclose(expit(ranking_scores), probabilities)

    # the splits are stratified, disjoint from the training data and cover all samples
    labels = np.r_[np.zeros(97), np.ones(103)]
    for splits in (_make_splits(labels, 1, 0.5, rng), _make_splits(labels, 4, 0.5, rng)):
        for train_idx, val_idx in splits:
            assert len(np.intersect1d(train_idx, val_idx)) == 0
            assert len(train_idx) + len(val_idx) == len(labels)
            assert labels[val_idx].mean() == pytest.approx(labels.mean(), abs=0.05)
    all_val = np.concatenate([val_idx for _, val_idx in _make_splits(labels, 4, 0.5, rng)])
    assert len(np.unique(all_val)) == len(labels)

    def rejection_rate(shift, num_reps):
        rejected = 0
        for _ in range(num_reps):
            reference = rng.normal(shift, 1, size=200)
            estimates = rng.normal(0, 1, size=100)
            rejected += conformal_test(reference, estimates, rng)[1] < 0.05
        return rejected / num_reps

    # the conformal test is calibrated if the scores of both samples follow the same distribution ...
    assert rejection_rate(0.0, 200) < 0.12
    # ... and powerful if they do not
    assert rejection_rate(1.0, 20) > 0.8

    def paired_rejection_rate(shift, num_reps, paired=True, n=200, rho=0.8):
        # scores of a pair share a condition, which correlates them
        shared = np.sqrt(rho) * rng.normal(size=(num_reps, n))
        reference = shared + shift + np.sqrt(1 - rho) * rng.normal(size=(num_reps, n))
        estimates = shared + np.sqrt(1 - rho) * rng.normal(size=(num_reps, n))
        return np.mean([conformal_test(r, e, rng, paired=paired)[1] < 0.05 for r, e in zip(reference, estimates)])

    # the paired variance keeps the level for dependent scores, where the unpaired one is conservative
    lower, upper = binom.ppf((0.0005, 0.9995), 1000, 0.05) / 1000
    assert lower <= paired_rejection_rate(0.0, 1000) <= upper
    assert paired_rejection_rate(0.0, 1000, paired=False) < lower
    assert paired_rejection_rate(0.15, 200) > paired_rejection_rate(0.15, 200, paired=False) + 0.2


def test_model_comparison_accuracy():
    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.9, 0.0], [0.2, 0.3, 0.5]])
    one_hot = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    # PMP mode: predictions shape (N, M)
    assert bf.diagnostics.metrics.accuracy(probs, one_hot, per_model=False) == 1.0

    # partial accuracy
    probs_wrong = np.array([[0.1, 0.8, 0.1], [0.1, 0.9, 0.0], [0.2, 0.3, 0.5]])
    acc = bf.diagnostics.metrics.accuracy(probs_wrong, one_hot, per_model=False)
    assert abs(acc - 2 / 3) < 1e-6


def test_expected_calibration_error(pred_models, true_models, model_names):
    out = bf.diagnostics.metrics.expected_calibration_error(pred_models, true_models, model_names=model_names)
    assert list(out.keys()) == ["values", "metric_name", "model_names"]
    assert out["values"].shape == (pred_models.shape[-1],)
    assert out["metric_name"] == "Expected Calibration Error"
    assert out["model_names"] == [r"$\mathcal{M}_0$", r"$\mathcal{M}_1$", r"$\mathcal{M}_2$"]

    # returns probs?
    out = bf.diagnostics.metrics.expected_calibration_error(pred_models, true_models, return_probs=True)
    assert list(out.keys()) == ["values", "metric_name", "model_names", "probs_true", "probs_pred"]
    assert len(out["probs_true"]) == pred_models.shape[-1]
    assert len(out["probs_pred"]) == pred_models.shape[-1]
    # default: auto model names
    assert out["model_names"] == ["M_1", "M_2", "M_3"]

    # handles incorrect input?
    with pytest.raises(Exception):
        out = bf.diagnostics.metrics.expected_calibration_error(pred_models, true_models, model_names=["a"])

    with pytest.raises(Exception):
        out = bf.diagnostics.metrics.expected_calibration_error(pred_models, true_models.transpose)


def test_model_comparison_brier_score(pred_models, true_models, model_names):
    out = bf.diagnostics.metrics.brier_score(pred_models, true_models, model_names=model_names)
    assert list(out.keys()) == ["values", "aggregate", "metric_name", "model_names"]
    assert out["values"].shape == (pred_models.shape[-1],)
    assert out["metric_name"] == "Brier Score"
    assert out["model_names"] == [r"$\mathcal{M}_0$", r"$\mathcal{M}_1$", r"$\mathcal{M}_2$"]
    assert abs(out["aggregate"] - out["values"].sum()) < 1e-6

    # default: auto model names
    out = bf.diagnostics.metrics.brier_score(pred_models, true_models)
    assert out["model_names"] == ["M_1", "M_2", "M_3"]

    # perfect predictions score 0, maximally wrong confident predictions score 2
    one_hot = np.eye(3)[np.array([0, 1, 2])]
    out = bf.diagnostics.metrics.brier_score(one_hot, one_hot)
    assert np.allclose(out["values"], 0.0)
    wrong = np.eye(3)[np.array([1, 2, 0])]
    out = bf.diagnostics.metrics.brier_score(wrong, one_hot)
    assert abs(out["aggregate"] - 2.0) < 1e-6


def test_calibration_log_gamma(random_estimates, random_targets):
    out = bf.diagnostics.metrics.calibration_log_gamma(random_estimates, random_targets)
    assert list(out.keys()) == ["values", "p_values", "metric_name", "variable_names"]
    assert out["values"].shape == (num_variables(random_estimates),)
    assert out["p_values"].shape == (num_variables(random_estimates),)
    assert out["metric_name"] == "Log Gamma"
    assert out["variable_names"] == ["beta_0", "beta_1", "sigma"]

    # test quantities
    test_quantities = {
        r"$\beta_1 + \beta_2$": lambda data: np.sum(data["beta"], axis=-1),
        r"$\beta_1 \cdot \beta_2$": lambda data: np.prod(data["beta"], axis=-1),
    }
    out = bf.diagnostics.metrics.calibration_log_gamma(
        random_estimates, random_targets, test_quantities=test_quantities
    )
    assert out["values"].shape[0] == len(test_quantities) + num_variables(random_estimates)


def test_calibration_log_gamma_end_to_end():
    # This is a function test for simulation-based calibration.
    # First, we sample from a known generative process and then run SBC.
    # If the log gamma statistic is correctly implemented, a 95% interval should exclude
    # the true value 5% of the time.

    N = 30  # number of samples
    S = 1000  # number of posterior draws
    D = 1000  # number of datasets

    gamma_null = bf.diagnostics.metrics.gamma_null_distribution(D, S, num_null_draws=10000)

    def run_sbc(N=N, S=S, D=D, bias=0):
        rng = np.random.default_rng()
        prior_draws = rng.beta(2, 2, size=D)
        successes = rng.binomial(N, prior_draws)

        # Analytical posterior:
        # if theta ~ Beta(2, 2), then p(theta|successes) is Beta(2 + successes | 2 + N - successes).
        posterior_draws = rng.beta(2 + successes + bias, 2 + N - successes, size=(S, D))

        # these ranks are uniform if bias=0
        ranks = np.sum(posterior_draws < prior_draws, axis=0)

        # this is the distribution of gamma under uniform ranks
        lower, upper = np.quantile(gamma_null, (0.025, 0.975))

        # this is the empirical gamma
        observed_gamma = bf.diagnostics.metrics.gamma_discrepancy(ranks, num_post_draws=S)

        in_interval = lower <= observed_gamma < upper

        return in_interval

    sbc_calibration = [run_sbc(N=N, S=S, D=D) for _ in range(100)]
    lower_expected, upper_expected = binom.ppf((0.00005, 0.99995), 100, 0.95)

    # this test should fail with a probability of 0.01%
    assert lower_expected <= np.sum(sbc_calibration) <= upper_expected

    # sbc should almost always fail for slightly biased posterior draws
    sbc_calibration = [run_sbc(N=N, S=S, D=D, bias=2) for _ in range(100)]
    assert not lower_expected <= np.sum(sbc_calibration) <= upper_expected


def test_accuracy_random_points():
    # overdispersed posterior should have a higher atc than underdispersed
    rng = np.random.default_rng(0)
    N, S, D = 500, 300, 3
    thetas = rng.normal(size=(N, D))
    wide = thetas[:, None, :] + rng.normal(scale=5.0, size=(N, S, D))
    narrow = thetas[:, None, :] + rng.normal(scale=0.01, size=(N, S, D))
    atc_wide = bf.diagnostics.metrics.accuracy_random_points(wide, thetas)["values"]
    atc_narrow = bf.diagnostics.metrics.accuracy_random_points(narrow, thetas)["values"]
    assert atc_wide > atc_narrow


def _rejection_rate_bounds(repetitions, alpha=0.05):
    # the rate of a valid test leaves these bounds with probability 0.1%
    return binom.ppf((0.0005, 0.9995), repetitions, alpha) / repetitions


def test_gamma_pvalue_rejection_rate():
    # iid uniform ranks on {0..S} are H0; the p-value formula is the one used by
    # calibration_log_gamma and accuracy_random_points
    rng = np.random.default_rng(0)
    N, S, repetitions = 100, 50, 1000
    null = bf.diagnostics.metrics.gamma_null_distribution(N, S, num_null_draws=2000, rng=rng)

    def rejection_rate(ranks):
        gammas = np.array([bf.diagnostics.metrics.gamma_discrepancy(r, num_post_draws=S) for r in ranks])
        p_values = (1 + np.sum(null <= gammas[:, None], axis=1)) / (1 + len(null))
        return np.mean(p_values < 0.05)

    lower, upper = _rejection_rate_bounds(repetitions)
    rate = rejection_rate(rng.integers(0, S + 1, size=(repetitions, N)))
    assert lower <= rate <= upper

    # overdispersed posterior: ranks concentrate around S / 2
    assert rejection_rate(rng.binomial(S, 0.5, size=(100, N))) > 0.5


def test_calibration_log_gamma_pvalue():
    rng = np.random.default_rng(0)
    N, S, D = 200, 100, 2
    targets = rng.normal(size=(N, D))
    calibrated = rng.normal(size=(N, S, D))
    overdispersed = rng.normal(scale=3.0, size=(N, S, D))

    out = bf.diagnostics.metrics.calibration_log_gamma(calibrated, targets, rng=1)
    again = bf.diagnostics.metrics.calibration_log_gamma(calibrated, targets, rng=1)
    np.testing.assert_array_equal(out["p_values"], again["p_values"])

    out = bf.diagnostics.metrics.calibration_log_gamma(overdispersed, targets, rng=1)
    assert np.all(out["p_values"] < 0.01)
    assert np.all(out["values"] < 0)


def test_accuracy_random_points_gamma_pvalue(monkeypatch):
    # conjugate Gaussian: theta ~ N(0, 1), x ~ N(theta, s^2) gives an exact posterior
    import sys

    rng = np.random.default_rng(0)
    N, S, D, s, repetitions = 100, 50, 2, 0.5, 1000

    # the null depends only on (N, S): simulate it once instead of once per repetition
    null = bf.diagnostics.metrics.gamma_null_distribution(N, S, num_null_draws=2000, rng=rng)
    module = sys.modules["bayesflow.diagnostics.metrics.accuracy_random_points"]
    monkeypatch.setattr(module, "gamma_null_distribution", lambda *args, **kwargs: null)

    def rejection_rate(scale, repetitions):
        rejections = []
        for _ in range(repetitions):
            thetas = rng.normal(size=(N, D))
            x = thetas + rng.normal(scale=s, size=(N, D))
            post_mean, post_std = x / (1 + s**2), s / np.sqrt(1 + s**2)
            draws = post_mean[:, None, :] + scale * post_std * rng.normal(size=(N, S, D))
            out = bf.diagnostics.metrics.accuracy_random_points(draws, thetas, rng=rng)
            rejections.append(out["gamma_pvalue"] < 0.05)
        return np.mean(rejections)

    lower, upper = _rejection_rate_bounds(repetitions)
    rate = rejection_rate(1.0, repetitions)
    assert lower <= rate <= upper

    # over- and underdispersed posteriors
    assert rejection_rate(3.0, 50) > 0.5
    assert rejection_rate(0.3, 50) > 0.5


def test_bootstrap_comparison_shapes():
    """Test the bootstrap_comparison output shapes."""
    observed_samples = np.random.rand(10, 5)
    reference_samples = np.random.rand(100, 5)
    num_null_samples = 50

    distance_observed, distance_null = bf.diagnostics.metrics.bootstrap_comparison(
        observed_samples,
        reference_samples,
        lambda x, y: keras.ops.abs(keras.ops.mean(x) - keras.ops.mean(y)),
        num_null_samples,
    )

    assert distance_observed.shape == ()
    assert distance_null.shape == (num_null_samples,)


def test_bootstrap_comparison_same_distribution():
    """Test bootstrap_comparison on same distributions."""
    observed_samples = np.random.normal(loc=0.5, scale=0.1, size=(10, 5))
    reference_samples = observed_samples.copy()
    num_null_samples = 5

    distance_observed, distance_null = bf.diagnostics.metrics.bootstrap_comparison(
        observed_samples,
        reference_samples,
        lambda x, y: keras.ops.abs(keras.ops.mean(x) - keras.ops.mean(y)),
        num_null_samples,
    )

    assert distance_observed <= np.quantile(distance_null, 0.99)


def test_bootstrap_comparison_different_distributions():
    """Test bootstrap_comparison on different distributions."""
    observed_samples = np.random.normal(loc=-5, scale=0.1, size=(10, 5))
    reference_samples = np.random.normal(loc=5, scale=0.1, size=(100, 5))
    num_null_samples = 50

    distance_observed, distance_null = bf.diagnostics.metrics.bootstrap_comparison(
        observed_samples,
        reference_samples,
        lambda x, y: keras.ops.abs(keras.ops.mean(x) - keras.ops.mean(y)),
        num_null_samples,
    )

    assert distance_observed >= np.quantile(distance_null, 0.68)


def test_bootstrap_comparison_mismatched_shapes():
    """Test bootstrap_comparison raises ValueError for mismatched shapes."""
    observed_samples = np.random.rand(10, 5)
    reference_samples = np.random.rand(20, 4)
    num_null_samples = 10

    with pytest.raises(ValueError):
        bf.diagnostics.metrics.bootstrap_comparison(
            observed_samples,
            reference_samples,
            lambda x, y: keras.ops.abs(keras.ops.mean(x) - keras.ops.mean(y)),
            num_null_samples,
        )


def test_mmd_comparison_from_summaries_shapes():
    """Test the mmd_comparison_from_summaries output shapes."""
    observed_summaries = np.random.rand(10, 5)
    reference_summaries = np.random.rand(100, 5)
    num_null_samples = 50

    mmd_observed, mmd_null = bf.diagnostics.metrics.bootstrap_comparison(
        observed_summaries,
        reference_summaries,
        comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
        num_null_samples=num_null_samples,
    )

    assert mmd_observed.shape == ()
    assert mmd_null.shape == (num_null_samples,)


def test_mmd_comparison_from_summaries_positive():
    """Test MMD output values of mmd_comparison_from_summaries are positive."""
    observed_summaries = np.random.rand(10, 5)
    reference_summaries = np.random.rand(100, 5)
    num_null_samples = 50

    mmd_observed, mmd_null = bf.diagnostics.metrics.bootstrap_comparison(
        observed_summaries,
        reference_summaries,
        comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
        num_null_samples=num_null_samples,
    )

    assert mmd_observed >= 0
    assert np.all(mmd_null >= 0)


def test_mmd_comparison_from_summaries_same_distribution():
    """Test mmd_comparison_from_summaries on same distributions."""
    observed_summaries = np.random.rand(10, 5)
    reference_summaries = observed_summaries.copy()
    num_null_samples = 5

    mmd_observed, mmd_null = bf.diagnostics.metrics.bootstrap_comparison(
        observed_summaries,
        reference_summaries,
        comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
        num_null_samples=num_null_samples,
    )

    assert mmd_observed <= np.quantile(mmd_null, 0.99)


def test_mmd_comparison_from_summaries_different_distributions():
    """Test mmd_comparison_from_summaries on different distributions."""
    observed_summaries = np.random.rand(10, 5)
    reference_summaries = np.random.normal(loc=0.5, scale=0.1, size=(100, 5))
    num_null_samples = 50

    mmd_observed, mmd_null = bf.diagnostics.metrics.bootstrap_comparison(
        observed_summaries,
        reference_summaries,
        comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
        num_null_samples=num_null_samples,
    )

    assert mmd_observed >= np.quantile(mmd_null, 0.68)


def test_mmd_comparison_shapes(summary_network, adapter):
    """Test the mmd_comparison output shapes."""
    observed_data = dict(observables=np.random.rand(10, 5))
    reference_data = dict(observables=np.random.rand(100, 5))
    num_null_samples = 50

    mock_estimator = bf.estimators.BasicEstimator(
        adapter=adapter,
        inference_network=None,
        summary_network=summary_network,
    )

    mmd_observed, mmd_null = bf.diagnostics.metrics.summary_space_comparison(
        observed_data=observed_data,
        reference_data=reference_data,
        estimator=mock_estimator,
        num_null_samples=num_null_samples,
        comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
    )

    assert mmd_observed.shape == ()
    assert mmd_null.shape == (num_null_samples,)


def test_mmd_comparison_positive(summary_network, adapter):
    """Test MMD output values of mmd_comparison are positive."""
    observed_data = dict(observables=np.random.rand(10, 5))
    reference_data = dict(observables=np.random.rand(100, 5))
    num_null_samples = 50

    mock_estimator = bf.estimators.BasicEstimator(
        adapter=adapter,
        inference_network=None,
        summary_network=summary_network,
    )

    mmd_observed, mmd_null = bf.diagnostics.metrics.summary_space_comparison(
        observed_data=observed_data,
        reference_data=reference_data,
        estimator=mock_estimator,
        num_null_samples=num_null_samples,
        comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
    )

    assert mmd_observed >= 0
    assert np.all(mmd_null >= 0)


def test_mmd_comparison_same_distribution(summary_network, adapter):
    """Test mmd_comparison on same distributions."""
    observed_data = dict(observables=np.random.rand(10, 5))
    reference_data = observed_data
    num_null_samples = 5

    mock_estimator = bf.estimators.BasicEstimator(
        adapter=adapter,
        inference_network=None,
        summary_network=summary_network,
    )

    mmd_observed, mmd_null = bf.diagnostics.metrics.summary_space_comparison(
        observed_data=observed_data,
        reference_data=reference_data,
        estimator=mock_estimator,
        num_null_samples=num_null_samples,
        comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
    )

    assert mmd_observed <= np.quantile(mmd_null, 0.99)


def test_mmd_comparison_different_distributions(summary_network, adapter):
    """Test mmd_comparison on different distributions."""
    observed_data = dict(observables=np.random.rand(10, 5))
    reference_data = dict(observables=np.random.normal(loc=0.5, scale=0.1, size=(100, 5)))
    num_null_samples = 50

    mock_estimator = bf.estimators.BasicEstimator(
        adapter=adapter,
        inference_network=None,
        summary_network=summary_network,
    )

    mmd_observed, mmd_null = bf.diagnostics.metrics.summary_space_comparison(
        observed_data=observed_data,
        reference_data=reference_data,
        estimator=mock_estimator,
        num_null_samples=num_null_samples,
        comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
    )

    assert mmd_observed >= np.quantile(mmd_null, 0.68)


def test_mmd_comparison_no_summary_network(adapter):
    observed_data = dict(observables=np.random.rand(10, 5))
    reference_data = dict(observables=np.random.rand(100, 5))
    num_null_samples = 50

    mock_estimator = bf.estimators.BasicEstimator(
        adapter=adapter,
        inference_network=None,
        summary_network=None,
    )

    with pytest.raises(ValueError):
        bf.diagnostics.metrics.summary_space_comparison(
            observed_data=observed_data,
            reference_data=reference_data,
            estimator=mock_estimator,
            num_null_samples=num_null_samples,
            comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
        )


def test_mmd_comparison_estimator_incorrect_instance():
    """Test mmd_comparison raises ValueError for incorrect estimator instance."""
    observed_data = dict(observables=np.random.rand(10, 5))
    reference_data = dict(observables=np.random.rand(100, 5))
    num_null_samples = 50

    class IncorrectEstimator:
        pass

    mock_estimator = IncorrectEstimator()

    with pytest.raises(ValueError):
        bf.diagnostics.metrics.summary_space_comparison(
            observed_data=observed_data,
            reference_data=reference_data,
            estimator=mock_estimator,
            num_null_samples=num_null_samples,
            comparison_fn=bf.metrics.functional.maximum_mean_discrepancy,
        )


def test_mahalanobis_distance_matches_scipy():
    """Test mahalanobis_distance against scipy."""
    reference_samples = np.random.normal(size=(200, 3)) @ np.random.normal(size=(3, 3))
    observed_samples = np.random.normal(size=(10, 3))

    distance = bf.diagnostics.metrics.mahalanobis_distance(observed_samples, reference_samples)

    inverse_covariance = np.linalg.inv(np.cov(reference_samples, rowvar=False))
    expected = [mahalanobis(x, reference_samples.mean(axis=0), inverse_covariance) for x in observed_samples]

    assert distance.shape == ()
    np.testing.assert_allclose(distance, np.mean(expected), rtol=1e-6)


def test_mahalanobis_distance_flattens_trailing_dims():
    """Test that mahalanobis_distance flattens trailing dimensions."""
    observed_samples = np.random.normal(size=(10, 2, 3))
    reference_samples = np.random.normal(size=(100, 2, 3))

    distance = bf.diagnostics.metrics.mahalanobis_distance(observed_samples, reference_samples)
    expected = bf.diagnostics.metrics.mahalanobis_distance(
        observed_samples.reshape(10, 6), reference_samples.reshape(100, 6)
    )

    np.testing.assert_allclose(distance, expected)


def test_mahalanobis_distance_collinear_dimensions():
    """Test that mahalanobis_distance ignores collinear and constant dimensions."""
    reference_samples = np.random.normal(size=(100, 2))
    observed_samples = np.random.normal(size=(10, 2))

    def extend(x):
        return np.concatenate([x, x[:, :1], np.ones((len(x), 1))], axis=-1)

    distance = bf.diagnostics.metrics.mahalanobis_distance(observed_samples, reference_samples)
    extended = bf.diagnostics.metrics.mahalanobis_distance(extend(observed_samples), extend(reference_samples))

    np.testing.assert_allclose(extended, distance, rtol=1e-6)


def test_mahalanobis_distance_mismatched_shapes():
    """Test that mahalanobis_distance raises on mismatched shapes."""
    with pytest.raises(ValueError):
        bf.diagnostics.metrics.mahalanobis_distance(np.random.rand(10, 4), np.random.rand(100, 5))


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_mahalanobis_bootstrap_comparison_false_positive_rate():
    """Test that bootstrap_comparison with mahalanobis_distance rejects about alpha of in-distribution data sets."""
    reference_samples = np.random.normal(size=(1000, 4))

    rejections = []
    for _ in range(100):
        distance_observed, distance_null = bf.diagnostics.metrics.bootstrap_comparison(
            np.random.normal(size=(1, 4)), reference_samples, bf.diagnostics.metrics.mahalanobis_distance
        )
        rejections.append(distance_observed > np.quantile(distance_null, 0.9))

    np.testing.assert_allclose(np.mean(rejections), 0.1, atol=0.06)


def test_mahalanobis_summary_space_comparison_detects_shift(summary_network, adapter):
    """Test that summary_space_comparison with mahalanobis_distance detects shifted data."""
    observed_data = dict(observables=np.random.normal(loc=5.0, size=(10, 5)))
    reference_data = dict(observables=np.random.normal(size=(100, 5)))

    estimator = bf.estimators.BasicEstimator(adapter=adapter, inference_network=None, summary_network=summary_network)

    distance_observed, distance_null = bf.diagnostics.metrics.summary_space_comparison(
        observed_data=observed_data,
        reference_data=reference_data,
        estimator=estimator,
        comparison_fn=bf.diagnostics.metrics.mahalanobis_distance,
    )

    assert distance_observed.shape == ()
    assert distance_observed > np.max(distance_null)
