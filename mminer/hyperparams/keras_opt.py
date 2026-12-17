"""
Keras hyperparameter optimization and TensorFlow-free Optuna pruning utilities.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import json
import math
from typing import Any
import warnings

import numpy as np
import optuna
from optuna.samplers import TPESampler
import pandas as pd
from sklearn.metrics import r2_score

from mminer._backend import (
    as_float32_array,
    clear_backend_memory,
    get_device,
    get_keras_backend,
    import_keras,
    set_seed,
)
from mminer.hyperparams.optimization import Optimization
from mminer.models.split import CrossVal

keras = import_keras()

__all__ = ["Keras_opt", "KerasPruningCallback"]

_SUPPORTED_TASKS: tuple[str, ...] = ("classification", "regression")
_DEFAULT_ACTIVATIONS: tuple[str, ...] = ("relu", "tanh", "sigmoid", "selu", "elu")
_DEFAULT_OPTIMIZERS: tuple[str, ...] = (
    "SGD",
    "RMSprop",
    "Adam",
    "Adadelta",
    "Adagrad",
    "Nadam",
    "Ftrl",
)
_DEFAULT_REGULARIZERS: tuple[str, ...] = ("l1", "l2", "l1l2")

_OPTIMIZERS: dict[str, type[keras.optimizers.Optimizer]] = {
    "adam": keras.optimizers.Adam,
    "sgd": keras.optimizers.SGD,
    "rmsprop": keras.optimizers.RMSprop,
    "adagrad": keras.optimizers.Adagrad,
    "nadam": keras.optimizers.Nadam,
    "adadelta": keras.optimizers.Adadelta,
    "ftrl": keras.optimizers.Ftrl,
}


def _build_optimizer(
    name: str | None,
    learning_rate: float | None,
    momentum: float | None = None,
) -> keras.optimizers.Optimizer:
    """Support function to instantiate a Keras optimizer from trial parameters."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Unsupported optimizer: {name!r}. Choose from: {list(_OPTIMIZERS)}")
    if learning_rate is None:
        raise ValueError("Optimizer learning rate ('lr') must be provided.")
    key = name.strip().lower()
    opt_cls = _OPTIMIZERS.get(key)
    if opt_cls is None:
        raise ValueError(f"Unsupported optimizer: {name!r}. Choose from: {list(_OPTIMIZERS)}")
    if key == "sgd":
        return opt_cls(
            learning_rate=float(learning_rate),
            momentum=0.0 if momentum is None else float(momentum),
        )
    return opt_cls(learning_rate=float(learning_rate))


def _build_regularizer(
    reg_type: str | None,
    l1_lambda: float | None,
    l2_lambda: float | None,
) -> keras.regularizers.Regularizer | None:
    """Support function to instantiate a Keras kernel regularizer from trial parameters."""
    if reg_type is None:
        return None
    if not isinstance(reg_type, str) or not reg_type.strip():
        raise ValueError(f"Unsupported regularizer: {reg_type!r}. Choose from: {list(_DEFAULT_REGULARIZERS)}")
    key = reg_type.strip().lower()
    builders: dict[str, Callable[[], keras.regularizers.Regularizer]] = {
        "l1": lambda: keras.regularizers.L1(0.01 if l1_lambda is None else l1_lambda),
        "l2": lambda: keras.regularizers.L2(0.01 if l2_lambda is None else l2_lambda),
        "l1l2": lambda: keras.regularizers.L1L2(
            l1=0.0 if l1_lambda is None else l1_lambda,
            l2=0.0 if l2_lambda is None else l2_lambda,
        ),
    }
    builder = builders.get(key)
    if builder is None:
        raise ValueError(f"Unsupported regularizer: {reg_type!r}. Choose from: {list(builders)}")
    return builder()


def _is_nonfinite_training_error(exc: Exception) -> bool:
    """Support function to detect diverged NaN/Inf numeric errors raised during a trial."""
    msg = str(exc).lower()
    return any(token in msg for token in ("nan", "infinity", "inf ", "too large for dtype"))


class KerasPruningCallback(keras.callbacks.Callback):
    """
    Lightweight, TensorFlow-free Optuna pruning callback for Keras 3 backends.

    Reports a monitored epoch metric to an Optuna trial after every epoch and
    raises :class:`optuna.TrialPruned` when the study pruner decides to stop
    the trial early. Works natively on both ``torch`` and ``mlx`` backends
    without importing TensorFlow.
    """

    def __init__(
        self,
        trial: optuna.Trial,
        monitor: str = "val_loss",
        negate: bool = False,
    ) -> None:
        """
        Initialize the Keras 3 Optuna pruning callback.

        :param trial: optuna.Trial
            Active Optuna trial to report intermediate epoch values to.
        :param monitor: str
            Metric key in Keras ``logs`` to monitor. Defaults to ``"val_loss"``.
        :param negate: bool
            If ``True``, report ``-float(score)`` to Optuna so lower-is-better
            metrics such as ``"val_loss"`` align with ``direction="maximize"``
            studies. Defaults to ``False``.
        """
        super().__init__()
        self._trial = trial
        self._monitor = monitor
        self._negate = negate

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        """
        Report the monitored metric at the end of an epoch and prune if requested.

        :param epoch: int
            Zero-based epoch index reported as the Optuna step.
        :param logs: dict[str, float] | None
            Metric dictionary emitted by Keras at the end of the epoch.
        :return: None
        :raises optuna.TrialPruned: If ``trial.should_prune()`` returns ``True``.
        """
        logs = logs or {}
        score = logs.get(self._monitor)
        if score is None:
            warnings.warn(
                f"Metric {self._monitor!r} is missing from epoch {epoch} logs "
                f"(available: {sorted(logs)}); skipping Optuna pruning report.",
                stacklevel=2,
            )
            return

        value = float(score)
        reported = -value if self._negate else value
        self._trial.report(reported, step=epoch)
        if self._trial.should_prune():
            raise optuna.TrialPruned(
                f"Trial pruned at epoch {epoch} ({self._monitor}={value:.6g})."
            )


class Keras_opt(Optimization):
    """
    Optuna hyperparameter optimizer for Keras 3 MLP classification and regression models.
    """

    def __init__(
        self,
        x_train: np.ndarray | pd.DataFrame | None = None,
        x_test: np.ndarray | pd.DataFrame | None = None,
        y_train: np.ndarray | pd.DataFrame | None = None,
        y_test: np.ndarray | pd.DataFrame | None = None,
        features: np.ndarray | pd.DataFrame | None = None,
        labels: np.ndarray | pd.DataFrame | None = None,
        feat_cols: list[str] | str | None = None,
        activity_cols: list[str] | str | None = None,
        model: keras.Model | None = None,
        cv: int | None = None,
        precision_weight: float = 0,
        loss_weight: float = 1.0,
        task: str = "classification",
    ) -> None:
        """
        Initialize Keras hyperparameter optimization.

        :param x_train: np.ndarray | pd.DataFrame | None
            Training feature matrix for single-split optimization.
        :param x_test: np.ndarray | pd.DataFrame | None
            Validation feature matrix for single-split optimization.
        :param y_train: np.ndarray | pd.DataFrame | None
            Training labels for single-split optimization.
        :param y_test: np.ndarray | pd.DataFrame | None
            Validation labels for single-split optimization.
        :param features: np.ndarray | pd.DataFrame | None
            Full dataset features (with cross-validation fold columns when ``cv`` is set).
        :param labels: np.ndarray | pd.DataFrame | None
            Full dataset labels (with cross-validation fold columns when ``cv`` is set).
        :param feat_cols: list[str] | str | None
            Feature column prefix or prefixes used to infer model input shape from CV tables.
        :param activity_cols: list[str] | str | None
            Target column name or names.
        :param model: keras.Model | None
            Optional pre-built Keras model associated with this optimizer.
        :param cv: int | None
            Number of cross-validation folds present in ``features`` and ``labels``.
        :param precision_weight: float
            Weight in ``[0.0, 1.0]`` assigned to validation precision relative to accuracy
            after accounting for ``loss_weight``. Defaults to ``0``.
        :param loss_weight: float
            Weight in ``[0.0, 1.0]`` assigned to normalized validation loss ``1 / (1 + val_loss)``
            in the classification objective. Defaults to ``1.0``.
        :param task: str
            Task type: ``"classification"`` (sigmoid output, ``binary_crossentropy``) or
            ``"regression"`` (linear output, ``mse``, scored by ``R2``). Defaults to
            ``"classification"``.
        :raises ValueError: If ``task`` is unsupported or weights lie outside ``[0.0, 1.0]``.
        """
        if task not in _SUPPORTED_TASKS:
            raise ValueError(f"Task {task!r} is not supported. Choose from: {list(_SUPPORTED_TASKS)}")
        if not 0.0 <= precision_weight <= 1.0:
            raise ValueError(f"precision_weight must be between 0.0 and 1.0, got {precision_weight}.")
        if not 0.0 <= loss_weight <= 1.0:
            raise ValueError(f"loss_weight must be between 0.0 and 1.0, got {loss_weight}.")

        self.task = task
        super().__init__(x_train, x_test, y_train, y_test, features, labels, model, cv)
        self.feat_cols = feat_cols
        self.activity_cols = activity_cols
        self.precision_w = precision_weight
        self.loss_w = loss_weight

    def opt_model(
        self,
        n_trials: int = 10,
        direction: str = "maximize",
        patience: int = 30,
        max_layer: int = 3,
        units: tuple[int, int] = (10, 100),
        unit_decay: tuple[float, float] = (0.0, 0.5),
        batch_size: tuple[int, int] = (10, 50),
        epochs: tuple[int, int] = (25, 50),
        activation: Sequence[str] | None = None,
        optimizers: Sequence[str] | None = None,
        learning_rate: tuple[float, float] = (0.00001, 0.01),
        regularizer: Sequence[str] | None = None,
        max_dropout: float = 0.5,
        progress: bool = True,
        callbacks: Iterable[Callable[[optuna.Study, optuna.trial.FrozenTrial], None]] | None = None,
        timeout: int | None = None,
        n_jobs: int = 1,
        seed: int = 42,
        pruning: bool = True,
        pruner: optuna.pruners.BasePruner | None = None,
    ) -> optuna.Study:
        """
        Optimize a Keras MLP architecture and hyperparameters using Optuna.

        Each trial clears the Keras session and backend cache in a ``finally`` block.
        On the ``"mlx"`` backend, ``n_jobs`` must stay ``1`` because MLX arrays have strict
        thread affinity; for very large sweeps across varied model shapes on Apple Silicon,
        consider setting ``mx.set_cache_limit()`` / ``mx.set_memory_limit()`` or isolating
        chunks in ``"spawn"`` subprocesses because ``mx.clear_cache()`` does not evict
        compiled graph trace caches.

        :param n_trials: int
            Number of Optuna trials to evaluate.
        :param direction: str
            Optimization direction, either ``"maximize"`` or ``"minimize"``. Both
            classification and regression objectives are higher-is-better, so keep
            ``"maximize"`` unless using a custom objective.
        :param patience: int
            Epoch patience for Keras ``EarlyStopping`` monitored on ``"val_loss"``.
        :param max_layer: int
            Maximum number of hidden ``Dense`` layers to search.
        :param units: tuple[int, int]
            Inclusive ``(min_units, max_units)`` search range for the first hidden layer.
        :param unit_decay: tuple[float, float]
            ``(low, high)`` range for multiplicative per-layer unit decay.
        :param batch_size: tuple[int, int]
            Inclusive ``(min_batch, max_batch)`` search range for training batch size.
        :param epochs: tuple[int, int]
            Inclusive ``(min_epochs, max_epochs)`` search range for training epochs.
        :param activation: Sequence[str] | None
            Candidate activation functions. Defaults to
            ``["relu", "tanh", "sigmoid", "selu", "elu"]`` when ``None``.
        :param optimizers: Sequence[str] | None
            Candidate Keras optimizer names. Defaults to
            ``["SGD", "RMSprop", "Adam", "Adadelta", "Adagrad", "Nadam", "Ftrl"]`` when ``None``.
        :param learning_rate: tuple[float, float]
            Log-uniform ``(low, high)`` learning-rate search range.
        :param regularizer: Sequence[str] | None
            Candidate kernel regularizer types. Defaults to ``["l1", "l2", "l1l2"]`` when ``None``.
        :param max_dropout: float
            Upper bound for per-layer dropout rate sampled in ``[0.0, max_dropout]``.
        :param progress: bool
            Whether to display Optuna's progress bar.
        :param callbacks: Iterable[Callable[[optuna.Study, optuna.trial.FrozenTrial], None]] | None
            Optional Optuna study-level callbacks (such as ``mminer.hyperparams.EarlyStopping``).
        :param timeout: int | None
            Optional optimization wall-clock timeout in seconds.
        :param n_jobs: int
            Number of parallel Optuna worker threads. Defaults to ``1``. Must be ``1`` on
            the ``"mlx"`` backend; values other than ``1`` emit a warning on GPU PyTorch.
        :param seed: int
            Random seed applied to Python, NumPy, Keras/backend RNG, and Optuna ``TPESampler``.
        :param pruning: bool
            If ``True`` and ``self.cv is None``, attach :class:`KerasPruningCallback` to
            prune unpromising epochs via Optuna's pruner. Skipped during cross-validation so
            fold epochs do not collide. Defaults to ``True``.
        :param pruner: optuna.pruners.BasePruner | None
            Optional custom Optuna pruner passed to ``optuna.create_study()``. Uses Optuna's
            default ``MedianPruner`` when ``pruning=True`` and ``pruner is None``.
        :return: optuna.Study
            Completed Optuna study containing all trials and best parameters.
        :raises ValueError: If ``n_jobs != 1`` on the ``"mlx"`` backend.
        """
        if n_jobs != 1:
            backend = get_keras_backend()
            if backend == "mlx":
                raise ValueError(
                    "n_jobs != 1 is not supported with the 'mlx' backend because MLX arrays "
                    "cannot be evaluated off their creator thread. Use n_jobs=1 (or isolate "
                    "trials in 'spawn' subprocesses)."
                )
            if backend == "torch":
                device = get_device()
                if device != "cpu":
                    warnings.warn(
                        f"Running Keras_opt.opt_model() with n_jobs={n_jobs} on PyTorch device "
                        f"{device!r} may cause thread contention or GPU out-of-memory errors; "
                        "prefer n_jobs=1.",
                        stacklevel=2,
                    )

        activations = list(_DEFAULT_ACTIVATIONS) if activation is None else list(activation)
        optimizer_choices = list(_DEFAULT_OPTIMIZERS) if optimizers is None else list(optimizers)
        regularizer_choices = list(_DEFAULT_REGULARIZERS) if regularizer is None else list(regularizer)

        search_space = {
            "max_layer": max_layer,
            "units": units,
            "unit_decay": unit_decay,
            "batch_size": batch_size,
            "epochs": epochs,
            "max_dropout": max_dropout,
            "activations": activations,
            "optimizers": optimizer_choices,
            "learning_rate": learning_rate,
            "regularizers": regularizer_choices,
        }

        # seed Python, NumPy, Keras/backend RNG, and Optuna sampler
        set_seed(seed)
        sampler = TPESampler(seed=seed)

        study_kwargs: dict[str, Any] = {"direction": direction, "sampler": sampler}
        if pruner is not None:
            study_kwargs["pruner"] = pruner
        elif not pruning:
            study_kwargs["pruner"] = optuna.pruners.NopPruner()

        study = optuna.create_study(**study_kwargs)
        study.optimize(
            lambda trial: self._trial_space(
                trial=trial,
                search_space=search_space,
                patience=patience,
                pruning=pruning,
                direction=direction,
            ),
            n_jobs=n_jobs,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=progress,
            callbacks=callbacks,
        )

        return study

    def build_opt_model(
        self,
        params: dict[str, Any] | str | None = None,
        metrics: str | list[Any] = "mini",
        patience: int = 30,
    ) -> keras.Sequential:
        """
        Build and compile a Keras model from an optimized hyperparameter dictionary or JSON path.

        :param params: dict[str, Any] | str | None
            Hyperparameter dictionary (for example from ``best_solutions()``) or path to a JSON file.
        :param metrics: str | list[Any]
            Metric preset (``"mini"`` or ``"all"``) or explicit list of Keras metrics. For
            classification, ``"mini"`` compiles ``["accuracy", Precision(name="precision")]`` and
            ``"all"`` adds ``Recall(name="recall")``. For regression, ``"mini"`` compiles
            ``["mae"]`` and ``"all"`` adds ``RootMeanSquaredError(name="rmse")``.
        :param patience: int
            Early stopping patience passed to the internal builder. Defaults to ``30``.
        :return: keras.Sequential
            Compiled Keras ``Sequential`` model ready for training.
        :raises ValueError: If ``params`` is not a dictionary or valid JSON file path.
        """
        if isinstance(params, str):
            with open(params, "r", encoding="utf-8") as f:
                params = json.load(f)
        if not isinstance(params, dict):
            raise ValueError("Parameters must be given as a dictionary or a path to a JSON file.")

        shape = self._input_shape()
        trial_model, _ = self._build_model(
            shape=shape,
            params=params,
            patience=patience,
            metrics=metrics,
        )
        return trial_model

    def _trial_space(
        self,
        trial: optuna.Trial,
        search_space: dict[str, Any],
        patience: int,
        pruning: bool,
        direction: str,
    ) -> float:
        """Support function to sample trial hyperparameters and evaluate the model."""
        params: dict[str, Any] = {
            "n_layers": trial.suggest_int("n_layers", 1, search_space["max_layer"]),
            "units": trial.suggest_int("units", search_space["units"][0], search_space["units"][1]),
            "batch_size": trial.suggest_int(
                "batch_size", search_space["batch_size"][0], search_space["batch_size"][1]
            ),
            "dropout": trial.suggest_float("dropout", 0.0, search_space["max_dropout"]),
            "activation": trial.suggest_categorical("activation", search_space["activations"]),
            "epochs": trial.suggest_int("epochs", search_space["epochs"][0], search_space["epochs"][1]),
            "unit_decay": trial.suggest_float(
                "unit_decay", search_space["unit_decay"][0], search_space["unit_decay"][1]
            ),
            "optimizer": trial.suggest_categorical("optimizer", search_space["optimizers"]),
            "lr": trial.suggest_float(
                "lr", search_space["learning_rate"][0], search_space["learning_rate"][1], log=True
            ),
        }
        params["momentum"] = (
            trial.suggest_float("momentum", 0.0, 0.9) if params["optimizer"].lower() == "sgd" else 0.0
        )
        params["regularizer"] = trial.suggest_categorical("regularizer", search_space["regularizers"])
        params["l1_lambda"] = trial.suggest_float("l1_lambda", 1e-5, 1e-2, log=True)
        params["l2_lambda"] = trial.suggest_float("l2_lambda", 1e-5, 1e-2, log=True)

        return self._opt_score(
            params=params,
            patience=patience,
            cv=self.cv,
            trial=trial if pruning else None,
            direction=direction,
        )

    def _input_shape(self) -> tuple[int]:
        """Support function to get the input shape of the model."""
        # models without cv are fitted on x_train
        if self.cv is None and self.x_train is not None:
            x_arr = self.x_train if hasattr(self.x_train, "shape") else np.asarray(self.x_train)
            return (x_arr.shape[1],)
        # features from CrossVal hold the CV labels; feat_cols selects the feature columns only
        if self.feat_cols is not None:
            return (CrossVal().slice_data(data=self.features, cols=self.feat_cols).shape[1],)
        if self.features is not None:
            f_arr = self.features if hasattr(self.features, "shape") else np.asarray(self.features)
            return (f_arr.shape[1],)
        raise ValueError(
            "Cannot infer input shape: provide 'x_train' or 'features' when initializing Keras_opt."
        )

    def _weighted_classification_score(
        self,
        val_loss: float,
        val_acc: float,
        val_prec: float,
    ) -> float:
        """Support function to compute the weighted classification objective score."""
        n_loss = 1.0 / (1.0 + val_loss)
        t_weight = 1.0 - self.loss_w
        w_prec = t_weight * self.precision_w
        w_acc = t_weight - w_prec
        return float((w_acc * val_acc) + (w_prec * val_prec) + (self.loss_w * n_loss))

    def _opt_score(
        self,
        params: dict[str, Any],
        patience: int,
        cv: int | None,
        trial: optuna.Trial | None = None,
        direction: str = "maximize",
    ) -> float:
        """Support function to build, fit, score, and clean up a single Optuna trial."""
        trial_model: keras.Sequential | None = None
        trial_callback: keras.callbacks.Callback | None = None
        fit_callbacks: list[keras.callbacks.Callback] | None = None
        trial_history: Any = None

        try:
            shape = self._input_shape()
            trial_model, trial_callback = self._build_model(
                shape=shape,
                params=params,
                patience=patience,
            )
            batch_size = params["batch_size"]
            epochs = params["epochs"]

            if cv is None:
                if (
                    self.x_train is None
                    or self.y_train is None
                    or self.x_test is None
                    or self.y_test is None
                ):
                    raise ValueError(
                        "x_train, y_train, x_test, and y_test must be provided when cv is None."
                    )

                x_train = as_float32_array(self.x_train)
                x_test = as_float32_array(self.x_test)
                y_train = as_float32_array(self.y_train)
                y_test = as_float32_array(self.y_test)

                fit_callbacks = [trial_callback]
                if trial is not None:
                    fit_callbacks.append(
                        KerasPruningCallback(
                            trial=trial,
                            monitor="val_loss",
                            negate=(direction.lower() == "maximize"),
                        )
                    )

                trial_history = trial_model.fit(
                    x_train,
                    y_train,
                    batch_size=batch_size,
                    epochs=epochs,
                    validation_data=(x_test, y_test),
                    callbacks=fit_callbacks,
                )

                val_losses = np.asarray(trial_history.history.get("val_loss", []), dtype=float)
                if val_losses.size == 0 or not np.all(np.isfinite(val_losses)):
                    raise optuna.TrialPruned("Non-finite validation loss encountered during trial.")

                # regression is scored by R2 only; classification weights are not used
                if self.task == "regression":
                    preds = np.asarray(trial_model.predict(x_test), dtype=float).ravel()
                    if not np.all(np.isfinite(preds)):
                        raise optuna.TrialPruned("Non-finite predictions encountered during regression trial.")
                    score = float(r2_score(np.asarray(y_test, dtype=float).ravel(), preds))
                    if not math.isfinite(score):
                        raise optuna.TrialPruned("Non-finite R2 score encountered during regression trial.")
                    return score

                val_loss = float(np.mean(val_losses))
                val_acc = float(np.mean(np.asarray(trial_history.history["val_accuracy"], dtype=float)))
                val_prec = float(np.mean(np.asarray(trial_history.history["val_precision"], dtype=float)))
                if not (math.isfinite(val_loss) and math.isfinite(val_acc) and math.isfinite(val_prec)):
                    raise optuna.TrialPruned("Non-finite validation metrics encountered during trial.")

                return self._weighted_classification_score(val_loss, val_acc, val_prec)

            # cross-validation path (skip epoch-level pruning so fold epochs do not collide)
            cross_val = CrossVal(task=self.task)
            scores = cross_val.get_cv_scores(
                self.features,
                self.labels,
                model=trial_model,
                cv=cv,
                callbacks=trial_callback,
                epochs=epochs,
                batch_size=batch_size,
            )

            if self.task == "regression":
                score = float(scores["R2_avg"])
                if not math.isfinite(score):
                    raise optuna.TrialPruned("Non-finite CV R2 score encountered during regression trial.")
                return score

            val_loss = float(np.mean(np.asarray(scores["Loss"], dtype=float)))
            val_acc = float(np.mean(np.asarray(scores["Accuracy"], dtype=float)))
            val_prec = float(np.mean(np.asarray(scores["Precision"], dtype=float)))
            if not (math.isfinite(val_loss) and math.isfinite(val_acc) and math.isfinite(val_prec)):
                raise optuna.TrialPruned("Non-finite CV metrics encountered during trial.")

            return self._weighted_classification_score(val_loss, val_acc, val_prec)
        except optuna.TrialPruned:
            raise
        except FloatingPointError as exc:
            raise optuna.TrialPruned(f"Numerical instability during trial: {exc}") from exc
        except ValueError as exc:
            if _is_nonfinite_training_error(exc):
                raise optuna.TrialPruned(f"Non-finite values encountered during trial: {exc}") from exc
            raise
        finally:
            del trial_history
            del fit_callbacks
            del trial_callback
            del trial_model
            clear_backend_memory()

    def _build_model(
        self,
        shape: tuple[int, ...],
        params: dict[str, Any],
        patience: int,
        metrics: str | list[Any] = "mini",
    ) -> tuple[keras.Sequential, keras.callbacks.EarlyStopping]:
        """Support function to build and compile a Keras model from trial parameters."""
        n_layers = params.get("n_layers")
        units = params.get("units")
        if isinstance(n_layers, bool) or not isinstance(n_layers, (int, np.integer)) or int(n_layers) < 1:
            raise ValueError(f"'n_layers' must be a positive integer, got {n_layers!r}.")
        if isinstance(units, bool) or not isinstance(units, (int, np.integer)) or int(units) < 1:
            raise ValueError(f"'units' must be a positive integer, got {units!r}.")
        n_layers = int(n_layers)
        units = int(units)

        unit_decay = 0.0 if params.get("unit_decay") is None else float(params["unit_decay"])
        activation = params.get("activation")
        dropout = 0.0 if params.get("dropout") is None else float(params["dropout"])
        reg_type = params.get("regularizer")
        l1_lambda = params.get("l1_lambda")
        l2_lambda = params.get("l2_lambda")
        optimizer_name = params.get("optimizer")
        learning_rate = params.get("lr")
        momentum = params.get("momentum", 0.0)

        # build model
        model = keras.Sequential()
        model.add(keras.layers.Input(shape=shape))

        for layer_idx in range(n_layers):
            if unit_decay != 0.0:
                layer_units = max(2, int(units * (unit_decay ** layer_idx)))
            else:
                layer_units = units

            regularizer = _build_regularizer(reg_type, l1_lambda, l2_lambda)
            model.add(
                keras.layers.Dense(
                    units=layer_units,
                    activation=activation,
                    kernel_regularizer=regularizer,
                )
            )
            model.add(keras.layers.Dropout(rate=dropout))

        # output layer, loss, and metrics depend on the task
        if self.task == "regression":
            model.add(keras.layers.Dense(1))
            loss = "mse"
            metric_options: dict[str, list[Any]] = {
                "mini": ["mae"],
                "all": ["mae", keras.metrics.RootMeanSquaredError(name="rmse")],
            }
        else:
            model.add(keras.layers.Dense(1, activation="sigmoid"))
            loss = "binary_crossentropy"
            metric_options = {
                "mini": ["accuracy", keras.metrics.Precision(name="precision")],
                "all": [
                    "accuracy",
                    keras.metrics.Precision(name="precision"),
                    keras.metrics.Recall(name="recall"),
                ],
            }

        trial_opt = _build_optimizer(optimizer_name, learning_rate, momentum)

        if isinstance(metrics, str):
            compile_metrics = metric_options.get(metrics)
            if compile_metrics is None:
                raise ValueError('Only "mini" or "all" are valid metrics.')
        elif isinstance(metrics, list):
            compile_metrics = metrics
        else:
            raise ValueError(
                "Model Metrics must be a list of Keras metrics or a string such as 'mini' or 'all'!"
            )

        # compile model
        model.compile(optimizer=trial_opt, loss=loss, metrics=compile_metrics)

        # early stopping
        callback = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            verbose=1,
            mode="auto",
        )

        return model, callback


if __name__ == "__main__":
    import doctest

    doctest.testmod()
