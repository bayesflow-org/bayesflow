from typing import Sequence, Mapping, Any, Callable, Literal

import numpy as np

import keras
from scipy.special import expit, logit

from bayesflow.utils import logging
from bayesflow.utils.exceptions import ShapeError
from bayesflow.networks import MLP

from bayesflow.utils.ecdf.gamma import log_gamma_test
from bayesflow.utils.classification.two_sample_statistics import (
    area_under_the_curve,
    combine_p_values,
    conformal_test,
    regression_statistic,
    sbc_ranks,
    witness_test,
)


def classifier_two_sample_test(
    estimates: np.ndarray,
    targets: np.ndarray,
    conditions: np.ndarray | None = None,
    summary_network: keras.Layer | None = None,
    metric: str = "accuracy",
    patience: int = 5,
    min_epochs: int = 20,
    max_epochs: int = 100,
    batch_size: int = 128,
    initial_learning_rate: float = 5e-4,
    cross_validation_splits: int = 5,
    validation_split: float = 0.5,
    early_stopping_split: float = 0.2,
    standardize: bool = True,
    mlp_widths: Sequence | Literal["auto"] = "auto",
    classifier: keras.Model | Callable[[], keras.Model] | None = None,
    num_training_draws: int | None = 1,
    num_permutations: int = 0,
    seed: int | None = None,
    **kwargs,
) -> dict[str, Any]:
    """
    C2ST metric [1, 4, 5] between samples from two distributions, computed with a neural classifier.
    Can be expensive in a loop, since each call trains at least one classifier.

    Besides the classification metric, two statistics are computed from the held-out classifier scores:
    the global regression statistic ``mean((m(x) - pi)^2)`` of [2], and the AUC, which is rank-based and
    therefore robust to weak, miscalibrated or overfit classifiers [3]. P-values are available from a
    label permutation test (``num_permutations``) and, for the AUC, from the conformal test of [3],
    which calibrates the ranks of the held-out scores without re-training, and from the witness test of [7].
    With several posterior draws per condition, the held-out classifier scores also give an SBC rank test [8].

    [1] Lopez-Paz, D., & Oquab, M. (2016). Revisiting classifier two-sample tests. arXiv:1610.06545.

    [2] Kim, I., Lee, A. B., & Lei, J. (2019). Global and local two-sample tests via regression.
    arXiv:1812.08927.

    [3] Bansal, V., Chen, T., & Scott, J. G. (2026). Conformal C2ST: Turning weak classifiers into strong
    two-sample tests. ICML 2026. arXiv:2507.17026.

    [4] Yao, Y., & Domke, J. (2023). Discriminative calibration: Check Bayesian computation from simulations
    and flexible classifier. NeurIPS 2023. arXiv:2305.14593.

    [5] Linhart, J., Gramfort, A., & Rodrigues, P. (2023). L-C2ST: Local Diagnostics for Posterior
    Approximations in Simulation-Based Inference. NeurIPS 2023.

    [6] Modrák, M., Moon, A. H., Kim, S., Bürkner, P., Huurre, N., Faltejsková, K., Gelman, A., & Vehtari, A.
    (2025). Simulation-based calibration checking for Bayesian computation: The choice of test quantities
    shapes sensitivity. Bayesian Analysis, 20(2), 461-488. https://doi.org/10.1214/23-BA1404

    [7] Kübler, J. M., Stimper, V., Buchholz, S., Muandet, K., & Schölkopf, B. (2022). AutoML two-sample test.
    NeurIPS 2022. arXiv:2206.08843.

    [8] Arruda, J., & Acerbi, L. (2027). In-context classifier two-sample tests for simulation-based inference.

    Parameters
    ----------
    estimates : np.ndarray
        Array of shape (num_samples_est, num_variables), e.g., approximate posterior samples. With ``conditions``,
        also of shape (num_conditions, num_draws_est, num_variables) for several posterior draws per condition.
    targets : np.ndarray
        Array of shape (num_samples_tar, num_variables), e.g., samples from a reference posterior.
    conditions : np.ndarray, optional
        Observations of shape (num_conditions, ...) for C2ST on the joint [4, 5]. The classifier distinguishes true
        pairs ``(theta_i, x_i)`` from approximate pairs ``(theta~_i, x_i)`` with ``theta~_i ~ q(theta | x_i)``.
        Estimates need one or several draws for every condition. Default is None.
    summary_network : keras.Layer, optional
        A summary network (e.g., from :py:mod:`bayesflow.networks`) applied only to the ``conditions``.
        Its outputs, which must be flat vectors, are appended to the parameters and fed to the classifier,
        and both are trained jointly. Default is None.
    metric : str
        Classifier metric in [0, 1] where larger is better; mapped to >= 0.5. Default is "accuracy".
    patience : int
        Number of epochs without improvement after which training stops. Default is 5.
    min_epochs : int
        Number of warm-up epochs during which early stopping is disabled. Default is 20.
    max_epochs : int
        Maximum number of epochs to train the classifier. Default is 100.
    batch_size : int
        Number of samples per batch during training. Default is 128.
    initial_learning_rate : float
        Peak learning rate of the default AdamW optimizer. Ignored if ``classifier`` is an already compiled model.
        Default is 5e-4.
    cross_validation_splits : int
        Number of cross-validation splits. Default is 5.
    validation_split : float
        Fraction of the data used as validation data for a single hold-out split
        (``cross_validation_splits=1``). Default is 0.5.
    early_stopping_split : float
        Fraction of the training data held out for early stopping. Set to 0 to disable early
        stopping. Default is 0.2.
    standardize : bool
        If True, the pooled samples are standardized. Default is True.
    mlp_widths : Sequence[int] or "auto"
        Hidden layer widths of the default MLP. 'auto' uses two layers of the smallest power of two above
        10 times the number of variables. Ignored if ``classifier`` is passed. Default is 'auto'.
    classifier : keras.Model, scikit-learn classifier, class or callable, optional
        Classifier to use instead of the default MLP (see [8]). For example:
        - ``keras.Sequential([keras.layers.Dense(64, activation="relu"), keras.layers.Dense(1, "sigmoid")])``.
        - ``sklearn.ensemble.RandomForestClassifier`` or an instance with your settings,
        e.g. ``RandomForestClassifier(n_estimators=500)``.
        - ``tabpfn.TabPFNClassifier()``.
        - Any other scikit-learn classifier, e.g. ``sklearn.neural_network.MLPClassifier(max_iter=1000)``.

        Scikit-learn like classifiers are trained on all training samples without early stopping
        or class weights and cannot be combined with a ``summary_network``. Default is None.
    num_training_draws : int, optional
        With several draws per condition, the number of draws per condition the classifier is trained on.
        The held-out conditions are always evaluated with all draws. Default is 1, so that the classifier is
        trained on balanced classes. None trains on all draws. Ignored without ``conditions``.
    num_permutations : int
        Number of label permutations for permutation p-values of the classification metric, the regression
        statistic and the AUC, with resolution ``1 / (num_permutations + 1)``. Default is 0 (no test).
    seed : int, optional
        Seed for reproducibility. Default is None (non-deterministic).
    **kwargs
        Additional keyword arguments. Recognized keyword:
            mlp_kwargs : dict
                Dictionary of additional parameters to pass to the MLP constructor. The default MLP is
                regularized with ``dropout=0.1``.

    Returns
    -------
    results : dict
        Singular keys are combined over the cross-validation splits (statistics by their mean, p-values by
        twice their mean), plural keys hold one value per split.

        - ``score``, ``scores``: the classification metric, mapped to >= 0.5.
        - ``auc``: the area under the ROC curve of the held-out scores.
        - ``regression_statistic``: the global regression statistic of [2].
        - ``classifiers``, ``histories``: the trained classifiers and their training histories.
        - ``conformal_statistic(s)``, ``conformal_p_value(s)``: the conformal test of [3].
        - ``witness_statistic(s)``, ``witness_p_value(s)``: the witness test of [7].
        - ``sbc_log_gamma(s)``, ``sbc_p_value(s)``: with several draws per condition, the SBC rank test on the
          classifier scores. Use ``sbc_p_value`` for the overall test. The mean log gamma summarizes the folds.
        - ``permutation_p_values``: permutation p-values of ``score``, ``regression_statistic`` and ``auc``,
          if ``num_permutations > 0``.
    """
    params, labels, groups, conditions, num_draws, input_dims = _prepare_data(
        estimates, targets, conditions, summary_network, standardize
    )
    if conditions is None:
        num_training_draws = None  # no draws per condition to select from
    if num_training_draws is not None and not 1 <= num_training_draws <= num_draws:
        raise ValueError(
            f"num_training_draws must be between 1 and the number of draws per condition ({num_draws}), "
            f"but found num_training_draws={num_training_draws}."
        )

    if mlp_widths == "auto":
        widths = 2 ** int(np.ceil(np.log2(10 * input_dims)))
        mlp_widths = [widths, widths]

    for name, fraction in (("validation_split", validation_split), ("early_stopping_split", early_stopping_split)):
        if not 0 <= fraction < 1:
            raise ValueError(f"{name} must be in [0, 1), but found {fraction}.")
    skip_validation = cross_validation_splits <= 1 and validation_split == 0

    rng = np.random.default_rng(seed)
    split_kwargs = {
        # With conditions, the classifier gets the index of the condition of every sample and looks it up
        "data": params if conditions is None else (params, groups.astype("int32")),
        "conditions": conditions,
        "groups": groups,
        "num_training_draws": num_training_draws,
        "classifier": classifier,
        "summary_network": summary_network,
        "mlp_widths": mlp_widths,
        "mlp_kwargs": kwargs.get("mlp_kwargs", {}),
        "metric": metric,
        "patience": patience,
        "min_epochs": min_epochs,
        "max_epochs": max_epochs,
        "batch_size": batch_size,
        "initial_learning_rate": initial_learning_rate,
        "cross_validation_splits": cross_validation_splits,
        "validation_split": validation_split,
        "early_stopping_split": early_stopping_split,
        "rng": rng,
        "seed_generator": keras.random.SeedGenerator(seed),
    }

    folds = fit_splits(split_labels=labels, **split_kwargs)
    results = {}
    if not skip_validation:
        results = summarize(folds)
        results |= _conformal_results(folds, rng)
        results |= _witness_results(folds, rng)
        if num_draws > 1:
            results |= _sbc_results(folds, num_draws, rng)
        if num_permutations > 0:
            results["permutation_p_values"] = _permutation_p_values(results, labels, num_permutations, split_kwargs)

    results["classifiers"] = [fold["classifier"] for fold in folds]
    results["histories"] = [fold["history"] for fold in folds]
    return results


def _prepare_data(
    estimates: np.ndarray,
    targets: np.ndarray,
    conditions: np.ndarray | None,
    summary_network: keras.Layer | None,
    standardize: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, int, int]:
    """
    Validate the inputs and pool the samples. Returns the (standardized) parameters, their labels, the index of the
    condition of every sample, the (standardized) conditions, the number of draws per condition and the number of
    classifier inputs.
    """
    num_dims = estimates.shape[-1]
    if not num_dims == targets.shape[-1]:
        raise ShapeError(
            f"estimates and targets can have a different number of samples, "
            f"but must have the same dimensionality (last dim). "
            f"Found: estimates shape {estimates.shape}, targets shape {targets.shape}"
        )

    if conditions is None and summary_network is not None:
        raise ValueError("A summary_network can only be passed together with conditions.")

    groups, num_draws, input_dims = None, 1, num_dims
    if conditions is not None:
        # One draw per condition becomes a single draw of shape (num_conditions, 1, num_variables)
        if estimates.ndim == 2:
            estimates = estimates[:, None]
        if targets.ndim != 2 or not estimates.shape[0] == targets.shape[0] == conditions.shape[0]:
            raise ShapeError(
                f"The joint C2ST appends conditions[i] to the draws estimates[i] and the true parameters targets[i], "
                f"so targets must have shape (num_conditions, num_variables) and all three the same number of "
                f"conditions (1st dim). Found: estimates shape {estimates.shape}, targets shape {targets.shape}, "
                f"conditions shape {conditions.shape}."
            )

        if summary_network is None:
            if conditions.ndim != 2:
                raise ShapeError(
                    f"Without a summary_network, every condition must be a flat vector, i.e. conditions must have "
                    f"shape (num_conditions, num_condition_variables), but found shape {conditions.shape}."
                )
            input_dims += conditions.shape[1]
            if standardize:
                # Every condition appears once per sample, equally often, so this equals pooled standardization
                conditions = _standardize(conditions)
        else:
            summary_shape = summary_network.compute_output_shape((1, *conditions.shape[1:]))
            if len(summary_shape) != 2:
                raise ShapeError(
                    f"The summary_network must output a flat vector for every condition, but its output for a "
                    f"batch of shape (1, *{conditions.shape[1:]}) has shape {tuple(summary_shape)}."
                )
            input_dims += summary_shape[-1]

        num_draws = estimates.shape[1]
        condition_ids = np.arange(conditions.shape[0])
        groups = np.r_[np.repeat(condition_ids, num_draws), condition_ids]
        estimates = estimates.reshape(-1, num_dims)
        conditions = np.asarray(conditions, dtype=keras.config.floatx())
    elif estimates.shape[0] != targets.shape[0]:
        logging.warning(
            f"Found {estimates.shape[0]} estimates but {targets.shape[0]} targets. The classifier is trained with "
            "class weights to compensate, but the classification metric is still dominated by the ratio of the two "
            "sample sizes. Prefer the AUC and the conformal test, which account for unequal sample sizes.",
        )

    params = np.r_[estimates, targets]
    labels = np.r_[np.zeros((estimates.shape[0],)), np.ones((targets.shape[0],))]
    if standardize:
        params = _standardize(params)
    return params, labels, groups, conditions, num_draws, input_dims


def _standardize(data: np.ndarray) -> np.ndarray:
    """Standardize every column, leaving constant columns unscaled."""
    std = np.std(data, axis=0)
    return (data - np.mean(data, axis=0)) / np.where(std == 0, 1.0, std)


def _conformal_results(folds: list[dict], rng: np.random.Generator) -> dict:
    """
    Conformal test of every split, with the p-values combined over the splits. Skipped with a warning if a split
    holds out too few samples or conditions.
    """
    statistics, p_values, held_out_sizes = [], [], []
    for fold in folds:
        target_scores, estimate_scores = _split_by_label(fold)
        score_groups = None if fold["groups"] is None else _split_by_label(fold, "groups")
        try:
            statistic, p_value = conformal_test(target_scores, estimate_scores, rng, groups=score_groups)
        except ValueError as error:
            logging.warning(f"Skipping the conformal test: {error} Consider reducing cross_validation_splits.")
            return {}
        statistics.append(statistic)
        p_values.append(p_value)
        held_out_sizes.append(min(len(target_scores), len(estimate_scores)))

    if min(held_out_sizes) < 30:
        logging.warning(
            f"The conformal test is only asymptotically valid and its normal approximation needs many "
            f"held-out samples from both distributions, but only {min(held_out_sizes)} samples of one "
            f"distribution are used. Consider passing more samples or reducing cross_validation_splits.",
        )

    return {
        "conformal_statistic": np.mean(statistics),
        "conformal_statistics": statistics,
        "conformal_p_value": combine_p_values(p_values),
        "conformal_p_values": p_values,
    }


def _witness_results(folds: list[dict], rng: np.random.Generator) -> dict:
    """Witness test of every split, with the p-values combined over the splits."""
    statistics, p_values = [], []
    for fold in folds:
        score_groups = None if fold["groups"] is None else _split_by_label(fold, "groups")
        statistic, p_value = witness_test(*_split_by_label(fold, "predictions"), rng, groups=score_groups)
        statistics.append(statistic)
        p_values.append(p_value)
    return {
        "witness_statistic": np.mean(statistics),
        "witness_statistics": statistics,
        "witness_p_value": combine_p_values(p_values),
        "witness_p_values": p_values,
    }


def _sbc_results(folds: list[dict], num_draws: int, rng: np.random.Generator) -> dict:
    """
    SBC with the classifier as test quantity. Ranks are uniform under the null within a split,
    but may depend on each other across splits, so the p-values of the splits are combined.
    """
    ranks_by_size = {}
    for index, fold in enumerate(folds):
        ranks = sbc_ranks(*_split_by_label(fold), *_split_by_label(fold, "groups"), rng)
        ranks_by_size.setdefault(len(ranks), []).append((index, ranks))

    log_gammas, p_values = np.empty(len(folds)), np.empty(len(folds))
    for group in ranks_by_size.values():
        indices, ranks = zip(*group)
        log_gammas[list(indices)], p_values[list(indices)] = log_gamma_test(np.column_stack(ranks), num_draws, rng=rng)

    return {
        "sbc_log_gamma": np.mean(log_gammas),
        "sbc_log_gammas": log_gammas,
        "sbc_p_value": combine_p_values(p_values),
        "sbc_p_values": p_values,
    }


def _permutation_p_values(results: dict, labels: np.ndarray, num_permutations: int, split_kwargs: dict) -> dict:
    """
    Permutation p-values of the classification metric, the regression statistic and the AUC. Under the null,
    the pooled labels are exchangeable (within each condition), so re-running the whole procedure on permuted
    labels samples from the null distribution of the statistics.
    """
    # Statistics of interest, mapped such that larger values indicate a larger discrepancy
    test_statistics = {
        "score": lambda summary: summary["score"],
        "regression_statistic": lambda summary: summary["regression_statistic"],
        "auc": lambda summary: abs(summary["auc"] - 0.5),
    }

    null_statistics = {key: [] for key in test_statistics}
    for _ in range(num_permutations):
        permuted = _permute_labels(labels, split_kwargs["groups"], split_kwargs["rng"])
        summary = summarize(fit_splits(split_labels=permuted, **split_kwargs))
        for key, statistic in test_statistics.items():
            null_statistics[key].append(statistic(summary))

    return {
        key: (1 + np.sum(np.array(null_statistics[key]) >= statistic(results))) / (num_permutations + 1)
        for key, statistic in test_statistics.items()
    }


def build_classifier(
    classifier: keras.Model | Callable[[], keras.Model] | None,
    mlp_widths: Sequence[int],
    mlp_kwargs: Mapping[str, Any],
    metric: str,
    learning_rate: float | keras.optimizers.schedules.LearningRateSchedule,
    seed_generator: keras.random.SeedGenerator,
    summary_network: keras.Layer | None = None,
    conditions: np.ndarray | None = None,
    num_parameters: int | None = None,
) -> keras.Model:
    """
    Build a freshly initialized classifier. With conditions, it takes the parameters and the index of their condition,
    looks the condition up and optionally summarizes it with a copy of the summary network.
    """
    if classifier is None:
        mlp_kwargs = dict(mlp_kwargs)
        initializer = mlp_kwargs.pop("kernel_initializer", "he_normal")
        mlp_kwargs["kernel_initializer"] = _seed_initializer(initializer, seed_generator)
        mlp_kwargs.setdefault("dropout", 0.1)
        layers = [
            MLP(widths=mlp_widths, **mlp_kwargs),
            keras.layers.Dense(
                units=1,
                activation="sigmoid",
                kernel_initializer=keras.initializers.GlorotUniform(seed=seed_generator),
            ),
        ]
        model = keras.Sequential(layers) if conditions is None else layers
    elif isinstance(classifier, keras.Model):
        # Cloning keeps the compile configuration, but re-initializes the weights
        model = keras.models.clone_model(classifier)
    elif _is_sklearn_classifier(classifier):
        try:
            from sklearn.base import clone
        except ModuleNotFoundError as error:
            if error.name != "sklearn":
                raise
            from copy import deepcopy

            model = type(classifier)(**deepcopy(classifier.get_params(deep=False)))
        else:
            model = clone(classifier)
    elif callable(classifier):
        model = classifier()
    else:
        raise TypeError(
            f"classifier must be a keras.Model, a scikit-learn style classifier or a callable returning one, "
            f"but found: {classifier}"
        )

    if _is_sklearn_classifier(model):
        if summary_network is not None:
            raise ValueError("A summary_network can only be trained jointly with a Keras classifier.")
        return model

    if conditions is not None:
        parameters, indices = keras.Input((num_parameters,)), keras.Input((), dtype="int32")
        observations = _ConditionLookup(conditions)(indices)
        if summary_network is not None:
            # Copy of the summary network, trained jointly with the classifier on (theta, summary(x))
            summary_network = summary_network.__class__.from_config(summary_network.get_config())
            observations = summary_network(observations)
        outputs = keras.layers.Concatenate(axis=-1)([parameters, observations])
        # The default layers are applied one by one, so the final sigmoid unit stays visible to _predict_scores
        for layer in model if isinstance(model, list) else [model]:
            outputs = layer(outputs)
        conditional_model = keras.Model([parameters, indices], outputs)
        if isinstance(model, keras.Model) and model.compiled:
            # Losses and metrics can be keyed by the original classifier's output name.
            conditional_model.output_names = getattr(model, "output_names", conditional_model.output_names)
            conditional_model.compile_from_config(model.get_compile_config())
        model = conditional_model

    if not model.compiled:
        model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate, weight_decay=5e-3, clipnorm=1.5),
            loss="binary_crossentropy",
            metrics=[metric],
        )
    _seed_random_layers(model, seed_generator)
    return model


def fit_splits(
    *,
    data: np.ndarray | tuple[np.ndarray, np.ndarray],
    split_labels: np.ndarray,
    conditions: np.ndarray | None,
    classifier: keras.Model | Callable[[], keras.Model] | None,
    summary_network: keras.Layer | None,
    mlp_widths: Sequence[int],
    mlp_kwargs: Mapping[str, Any],
    metric: str,
    patience: int,
    min_epochs: int,
    max_epochs: int,
    batch_size: int,
    initial_learning_rate: float,
    cross_validation_splits: int,
    validation_split: float,
    early_stopping_split: float,
    rng: np.random.Generator,
    seed_generator: keras.random.SeedGenerator,
    groups: np.ndarray | None = None,
    num_training_draws: int | None = None,
) -> list[dict]:
    """
    Train one classifier per split and collect its held-out scores. With conditions, ``data`` holds the parameters
    and the index of the condition of every sample, which the classifier looks up in ``conditions``.
    """
    folds = []
    trainable = None if num_training_draws is None else _training_rows(split_labels, groups, num_training_draws)
    splits = _make_splits(
        split_labels, cross_validation_splits, validation_split, rng, groups, early_stopping_split, trainable
    )
    for train_idx, stop_idx, val_idx in splits:
        # Held-out rows in random order, so no classifier sees all estimates before the targets
        val_idx = rng.permutation(val_idx)
        data_train, data_stop, data_val = (
            keras.tree.map_structure(lambda array: array[idx], data) for idx in (train_idx, stop_idx, val_idx)
        )
        labels_train, labels_stop, labels_val = (split_labels[idx] for idx in (train_idx, stop_idx, val_idx))

        # Weight the loss inversely to the class sizes, so that unequal sample sizes do not bias
        counts = np.bincount(labels_train.astype(int), minlength=2)
        class_weight = {label: len(labels_train) / (2 * max(count, 1)) for label, count in enumerate(counts)}

        num_batches = int(np.ceil(len(train_idx) / batch_size))
        total_steps = num_batches * max_epochs
        warmup_steps = int(0.05 * max_epochs * num_batches)
        decay_steps = total_steps - warmup_steps
        learning_rate = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.1 * initial_learning_rate,
            warmup_target=initial_learning_rate,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            alpha=0.0,
        )

        num_parameters = data[0].shape[1] if conditions is not None else None
        model = build_classifier(
            classifier,
            mlp_widths,
            mlp_kwargs,
            metric,
            learning_rate,
            seed_generator,
            summary_network,
            conditions,
            num_parameters,
        )
        if _is_sklearn_classifier(model):
            # No early stopping, so the early stopping rows are trained on as well
            data_train = keras.tree.map_structure(lambda train, stop: np.r_[train, stop], data_train, data_stop)
            labels_train = np.r_[labels_train, labels_stop]
            if conditions is not None:
                # scikit-learn needs flat inputs, so every sample gets a copy of its condition;
                data_train, data_val = (np.c_[params, conditions[index]] for params, index in (data_train, data_val))
            # Training rows in random order
            order = rng.permutation(len(labels_train))
            model.fit(data_train[order], labels_train[order])
            if len(val_idx) == 0:
                folds.append({"history": None, "classifier": model})
                continue
            # Column of the target class (label 1)
            predictions = model.predict_proba(data_val)[:, list(model.classes_).index(1)]
            evaluation = keras.metrics.get("binary_accuracy" if metric == "accuracy" else metric)
            evaluation.update_state(labels_val.astype("float32"), predictions.astype("float32"))
            folds.append(
                {
                    "score": float(evaluation.result()),
                    "predictions": predictions,
                    "ranking_scores": predictions,
                    "labels": labels_val,
                    "groups": None if groups is None else groups[val_idx],
                    "history": None,
                    "classifier": model,
                }
            )
            continue

        callbacks = []
        if len(stop_idx) > 0:
            callbacks.append(
                keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=patience,
                    restore_best_weights=True,
                    start_from_epoch=min_epochs,
                )
            )
        fit_kwargs = dict(
            x=data_train,
            y=labels_train,
            epochs=max_epochs,
            batch_size=batch_size,
            verbose=0,
            callbacks=callbacks,
            validation_data=(data_stop, labels_stop) if len(stop_idx) > 0 else None,
            class_weight=class_weight,
            shuffle=False,
        )

        # Gradients are disabled by default, so they need to be enabled for training
        if keras.config.backend() == "torch":
            import torch

            with torch.enable_grad():
                history = model.fit(**fit_kwargs)
        else:
            history = model.fit(**fit_kwargs)

        if len(val_idx) == 0:
            folds.append({"history": history.history, "classifier": model})
            continue

        # Metric and classifier scores on the held-out fold
        evaluation = model.evaluate(data_val, labels_val, verbose=0, return_dict=True)
        if metric not in evaluation:
            raise ValueError(
                f"The metric '{metric}' was not found in the evaluation results {sorted(evaluation)}. "
                f"Please pass a metric that Keras exposes under this name."
            )
        ranking_scores = _predict_scores(model, data_val)
        folds.append(
            {
                "score": evaluation[metric],
                "predictions": expit(ranking_scores),
                "ranking_scores": ranking_scores,
                "labels": labels_val,
                "groups": None if groups is None else groups[val_idx],
                "prior": 0.5,
                "history": history.history,
                "classifier": model,
            }
        )
    return folds


def summarize(folds: list[dict]) -> dict:
    """Aggregate the test statistics of all splits."""
    scores = np.array([fold["score"] for fold in folds])
    mean_score = np.mean(scores)
    return {
        "score": max(mean_score, 1 - mean_score),
        "scores": scores,
        "regression_statistic": np.mean(
            [regression_statistic(fold["predictions"], fold["labels"], fold.get("prior")) for fold in folds]
        ),
        "auc": np.mean([area_under_the_curve(*_split_by_label(fold)) for fold in folds]),
    }


def _training_rows(labels: np.ndarray, groups: np.ndarray, num_training_draws: int) -> np.ndarray:
    """
    Mask of the targets and the first ``num_training_draws`` estimates of every condition. It depends on the labels
    only, not on which rows held the estimates originally, so that it stays valid for permuted labels.
    """
    estimates = np.where(labels == 0)[0]
    estimates = estimates[np.argsort(groups[estimates], kind="stable")]
    # position of every estimate among the estimates of its condition, in row order
    sorted_groups = groups[estimates]
    position = np.arange(len(estimates)) - np.searchsorted(sorted_groups, sorted_groups, side="left")
    mask = labels == 1
    mask[estimates[position < num_training_draws]] = True
    return mask


def _permute_labels(labels: np.ndarray, groups: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Labels under the null: a permutation, or a permutation within the samples that share a condition."""
    if groups is None:
        return rng.permutation(labels)
    # Both orders list the samples group by group, so labels[shuffled] only moves labels within a group
    order = np.argsort(groups, kind="stable")
    shuffled = np.lexsort((rng.random(len(labels)), groups))
    permuted = np.empty_like(labels)
    permuted[order] = labels[shuffled]
    return permuted


def _make_splits(
    labels: np.ndarray,
    cross_validation_splits: int,
    validation_split: float,
    rng: np.random.Generator,
    groups: np.ndarray | None = None,
    early_stopping_split: float = 0.0,
    trainable: np.ndarray | None = None,
) -> list[tuple]:
    """
    Stratified cross-validation or hold-out splits of the pooled samples into training, early stopping and held-out
    rows, keeping groups together. With groups, only rows in the ``trainable`` mask are used for training.
    """
    # Every split needs held-out samples of both distributions, so of at least one condition
    if groups is not None:
        num_units, unit = len(np.unique(groups)), "conditions"
    else:
        num_units, unit = int(np.min(np.bincount(labels.astype(int), minlength=2))), "samples of each distribution"
    if num_units < max(2, cross_validation_splits):
        raise ValueError(
            f"cross_validation_splits={cross_validation_splits} needs at least {max(2, cross_validation_splits)} "
            f"{unit}, but found {num_units}. Pass more samples or reduce cross_validation_splits."
        )

    if groups is not None:
        # Samples sharing a condition are split as a whole. Splitting them apart leaks the held-out labels.
        group_ids = rng.permutation(np.unique(groups))
        if cross_validation_splits > 1:
            validation_groups = np.array_split(group_ids, cross_validation_splits)
        else:
            validation_groups = [group_ids[: _num_validation(len(group_ids), validation_split)]]

        splits = []
        for val_groups in validation_groups:
            is_val = np.isin(groups, val_groups)
            train_idx = np.where(~is_val if trainable is None else ~is_val & trainable)[0]
            # Early stopping holds out whole groups as well
            train_groups = rng.permutation(np.unique(groups[train_idx]))
            stop_groups = train_groups[: _num_validation(len(train_groups), early_stopping_split)]
            is_stop = np.isin(groups[train_idx], stop_groups)
            # keras is called with shuffle=False, so the training rows are shuffled here to mix conditions in batches
            splits.append((rng.permutation(train_idx[~is_stop]), train_idx[is_stop], np.where(is_val)[0]))
        return splits

    # Permute indices of each class separately to ensure stratification
    class_indices = [rng.permutation(np.where(labels == label)[0]) for label in (0, 1)]

    if cross_validation_splits > 1:
        class_folds = [np.array_split(indices, cross_validation_splits) for indices in class_indices]
        validation_indices = [
            np.concatenate([folds[i] for folds in class_folds]) for i in range(cross_validation_splits)
        ]
    else:
        num_validation = [_num_validation(len(indices), validation_split) for indices in class_indices]
        validation_indices = [np.concatenate([indices[:num] for indices, num in zip(class_indices, num_validation)])]

    splits = []
    for val_idx in validation_indices:
        mask = np.ones(len(labels), dtype=bool)
        mask[val_idx] = False
        # Early stopping rows, stratified by label
        train_classes = [rng.permutation(np.where(mask & (labels == label))[0]) for label in (0, 1)]
        stop_idx = np.concatenate([idx[: _num_validation(len(idx), early_stopping_split)] for idx in train_classes])
        mask[stop_idx] = False
        # keras is called with shuffle=False, so the training rows are shuffled here
        splits.append((rng.permutation(np.where(mask)[0]), stop_idx, val_idx))
    return splits


def _num_validation(num: int, validation_split: float) -> int:
    """Number of held-out units: none for ``validation_split=0``, else at least one."""
    return 0 if validation_split == 0 else max(1, int(round(num * validation_split)))


class _ConditionLookup(keras.layers.Layer):
    """Look up the conditions of a batch by index, so every condition is stored once, not once per sample."""

    def __init__(self, conditions: np.ndarray, **kwargs):
        super().__init__(**kwargs)
        self.conditions = self.add_weight(
            shape=conditions.shape,
            initializer=lambda shape, dtype=None: conditions,
            trainable=False,
            name="conditions",
        )

    def call(self, indices):
        return keras.ops.take(self.conditions, indices, axis=0)

    def compute_output_shape(self, input_shape):
        return (*input_shape, *self.conditions.shape[1:])


def _seed_initializer(
    initializer: str | keras.Initializer,
    seed_generator: keras.random.SeedGenerator,
) -> keras.Initializer:
    """Clone a random initializer with a call-local seed generator."""
    initializer = keras.initializers.get(initializer)
    config = initializer.get_config()
    if "seed" in config:
        config["seed"] = seed_generator
        initializer = initializer.__class__.from_config(config)
    return initializer


def _seed_random_layers(model: keras.Model, seed_generator: keras.random.SeedGenerator) -> None:
    """Seed stochastic layers without modifying Keras' global random state."""
    for layer in model._flatten_layers(include_self=False, recursive=True):
        layer_seed_generator = getattr(layer, "seed_generator", None)
        if layer_seed_generator is not None:
            # Keras' Torch backend only uses the generator path when the layer was created with an explicit seed.
            layer_seed_generator._initial_seed = True
            layer_seed_generator.state.assign(seed_generator.next())


def _is_sklearn_classifier(classifier: Any) -> bool:
    """Duck-typed check for scikit-learn style classifiers, so that scikit-learn is not a dependency."""
    # Classes (e.g. RandomForestClassifier itself) are callables that build a classifier, not classifiers
    return not isinstance(classifier, (keras.Model, type)) and all(
        hasattr(classifier, name) for name in ("fit", "predict_proba", "get_params")
    )


def _predict_scores(model: keras.Model, inputs: np.ndarray) -> np.ndarray:
    """
    Predict monotone ranking scores for the given samples. If the final layer is a dense sigmoid unit,
    its pre-sigmoid log-odds serve as ranking scores (Bansal et al., 2026). Otherwise, predicted
    probabilities are mapped to log-odds.
    """
    last = model.layers[-1] if getattr(model, "layers", None) else None
    if isinstance(last, keras.layers.Dense) and last.units == 1 and last.activation is keras.activations.sigmoid:
        try:
            feature_model = keras.Model(model.inputs, last.input)
        except (AttributeError, ValueError):
            # The model does not expose a symbolic graph, e.g. a subclassed model
            feature_model = None
        if feature_model is not None:
            features = np.asarray(feature_model.predict(inputs, verbose=0))
            weights = last.get_weights()
            return (features @ weights[0] + (weights[1] if len(weights) > 1 else 0.0)).reshape(-1)

    probabilities = np.asarray(model.predict(inputs, verbose=0)).reshape(-1)
    return logit(probabilities)


def _split_by_label(fold: Mapping[str, np.ndarray], key: str = "ranking_scores") -> tuple[np.ndarray, np.ndarray]:
    """Held-out values (by default ranking scores) of the target samples (label 1) and of the estimates (label 0)."""
    return fold[key][fold["labels"] == 1], fold[key][fold["labels"] == 0]
