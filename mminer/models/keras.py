"""
Keras 3 model wrapper with backend-agnostic PyTorch and Apple MLX support.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import matplotlib.pyplot as plt
import numpy as np

from mminer._backend import (
    as_float32_array,
    clear_backend_memory,
    get_device as _backend_get_device,
    import_keras,
    set_device as _backend_set_device,
    set_keras_backend,
    set_seed as _backend_set_seed,
)

__all__ = [
    "Keras",
    "set_device",
    "get_device",
    "set_backend",
    "set_seed",
    "clear_memory",
]

keras = import_keras()
Sequential = keras.Sequential
Input = keras.layers.Input
Dense = keras.layers.Dense
Dropout = keras.layers.Dropout
L2 = keras.regularizers.L2
EarlyStopping = keras.callbacks.EarlyStopping

_LAYERS: dict[str, Any] = {
    "Input": Input,
    "Dense": Dense,
    "Dropout": Dropout,
}

_CROSS_BACKEND_ERROR_TOKENS: tuple[str, ...] = (
    "torch",
    "tensorflow",
    "jax",
    "mlx",
    "optimizer",
    "could not locate",
    "unknown",
    "backend",
    "custom_objects",
)

_MISSING_FILE_TOKENS: tuple[str, ...] = (
    "file not found",
    "no such file",
    "does not exist",
)


def _is_cross_backend_compile_error(error: BaseException, path: str | Path | None = None) -> bool:
    """Return True when ``error`` stems from deserializing another backend's legacy optimizer."""
    if isinstance(error, FileNotFoundError):
        return False
    if path is not None and not Path(path).exists():
        return False
    if isinstance(error, (ModuleNotFoundError, ImportError)):
        return True
    if not isinstance(error, (ValueError, TypeError, AttributeError, RuntimeError)):
        return False

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ModuleNotFoundError, ImportError)):
            return True
        message = str(current).lower()
        if any(token in message for token in _MISSING_FILE_TOKENS):
            return False
        if any(token in message for token in _CROSS_BACKEND_ERROR_TOKENS):
            return True
        current = current.__cause__ or current.__context__
    return False


def set_device(device: str | None = None) -> str:
    """
    Manually select or query the execution device for the active Keras backend.

    :param device: str | None
        Target device string (``"cuda"``, ``"cuda:<index>"``, ``"mps"``, or ``"cpu"`` on
        PyTorch; ``"gpu"`` or ``"cpu"`` on MLX). If ``None``, returns the current device.
    :return: str
        The active normalized device string.
    :raises ValueError: If ``device`` is invalid for the active backend.
    """
    return _backend_set_device(device)


def get_device() -> str:
    """
    Return the current execution device for the active Keras backend.

    :return: str
        The active normalized device string.
    """
    return _backend_get_device()


def set_backend(backend: str = "torch") -> str:
    """
    Select the Keras 3 backend by delegating to :func:`mminer._backend.set_keras_backend`.

    .. deprecated::
        Call :func:`mminer.set_keras_backend` before importing ``mminer.models`` or ``keras``.

    :param backend: str
        Target backend name, either ``"torch"`` or ``"mlx"``. Defaults to ``"torch"``.
    :return: str
        The normalized configured backend name.
    :raises ValueError: If ``backend`` is not ``"torch"`` or ``"mlx"``.
    :raises RuntimeError: If ``keras`` has already been imported with a different backend.
    """
    warnings.warn(
        "mminer.models.keras.set_backend() is deprecated; call mminer.set_keras_backend() "
        "before importing mminer.models or keras.",
        DeprecationWarning,
        stacklevel=2,
    )
    return set_keras_backend(backend)


def set_seed(seed: int = 42) -> int:
    """
    Seed Python, NumPy, Keras, and active backend random number generators.

    :param seed: int
        Integer random seed. Defaults to ``42``.
    :return: int
        The configured integer seed.
    :raises ValueError: If ``seed`` is not an integer.
    """
    return _backend_set_seed(seed)


def clear_memory() -> None:
    """
    Clear the active Keras session, run garbage collection, and flush backend device caches.

    :return: None
    """
    clear_backend_memory()


class Keras:
    """
    Wrapper around Keras 3 ``Sequential`` and ``Model`` workflows for tabular molecular data.
    """

    def __init__(
        self,
        model: Any = None,
        seed: int | None = None,
        task: str = "classification",
    ) -> None:
        """
        Initialize the Keras model wrapper.

        :param model: keras.Model | None
            An existing Keras model. If ``None``, an empty ``Sequential`` model is created.
        :param seed: int | None
            Random seed for reproducibility. Defaults to ``42`` when ``None``.
        :param task: str
            Either ``"classification"`` or ``"regression"``. Used by :meth:`basic_mlp` to set
            the output layer, loss, metrics, and target dtype normalization.
        :raises ValueError: If ``task`` is not ``"classification"`` or ``"regression"``.
        """
        tasks = ("classification", "regression")
        if task not in tasks:
            raise ValueError(f"Task '{task}' is not supported. Choose from: {list(tasks)}")
        self.task = task

        if model is None:
            self.model = Sequential()
            self.is_compiled = False
        else:
            self.model = model
            self.is_compiled = bool(getattr(model, "compiled", False))
        self.model_history: Any = None
        self.seed = 42 if seed is None else seed
        set_seed(self.seed)

    @staticmethod
    def clear_memory() -> None:
        """
        Clear the active Keras session, run garbage collection, and flush backend device caches.

        :return: None
        """
        clear_backend_memory()

    def _prepare_validation_data(self, validation_data: Any) -> Any:
        """Normalize tabular ``validation_data`` tuples to 32-bit NumPy arrays."""
        if not isinstance(validation_data, tuple) or len(validation_data) not in (2, 3):
            return validation_data
        allow_int_labels = self.task == "classification"
        x_val = as_float32_array(validation_data[0], allow_int=False)
        y_val = as_float32_array(validation_data[1], allow_int=allow_int_labels)
        if len(validation_data) == 3:
            sw_val = as_float32_array(validation_data[2], allow_int=False)
            return (x_val, y_val, sw_val)
        return (x_val, y_val)

    def add_layer(self, layer_type: str, *args: Any, **kwargs: Any) -> None:
        """
        Add a supported Keras layer to ``self.model``.

        :param layer_type: str
            Layer name; one of ``"Input"``, ``"Dense"``, or ``"Dropout"``.
        :param args: Any
            Positional arguments forwarded to the Keras layer constructor.
        :param kwargs: Any
            Keyword arguments forwarded to the Keras layer constructor.
        :return: None
        :raises ValueError: If ``layer_type`` is not one of ``"Input"``, ``"Dense"``, or ``"Dropout"``.
        """
        layer_cls = _LAYERS.get(layer_type)
        if layer_cls is None:
            raise ValueError("Only 'Input', 'Dense', and 'Dropout' layers are supported!")
        self.model.add(layer_cls(*args, **kwargs))

    def summary(self, save_path: str | Path | None = None) -> Any:
        """
        Print or save the Keras model summary.

        :param save_path: str | Path | None
            File path to save the summary text. If ``None``, prints to stdout.
        :return: Any
            Return value of ``self.model.summary()``.
        """
        if save_path is None:
            return self.model.summary()

        lines: list[str] = []
        result = self.model.summary(print_fn=lines.append)
        with open(save_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        return result

    def evaluate(
        self,
        x: Any = None,
        y: Any = None,
        batch_size: int | None = None,
        verbose: int | str = "auto",
        sample_weight: Any = None,
        steps: int | None = None,
        callbacks: Any = None,
        return_dict: bool = False,
        **kwargs: Any,
    ) -> Any:
        """
        Return the loss and metric values for the model in test mode.

        :param x: Any
            Input features (DataFrame, NumPy array, or backend tensor).
        :param y: Any
            Target data.
        :param batch_size: int | None
            Number of samples per batch of computation.
        :param verbose: int | str
            Verbosity mode (``0``, ``1``, ``2``, or ``"auto"``).
        :param sample_weight: Any
            Optional array of per-sample weights for the test samples.
        :param steps: int | None
            Total number of steps (batches) before declaring evaluation finished.
        :param callbacks: Any
            List of Keras callbacks to apply during evaluation.
        :param return_dict: bool
            If ``True``, return loss and metric results as a dictionary.
        :param kwargs: Any
            Additional keyword arguments forwarded to ``self.model.evaluate()``.
        :return: Any
            Scalar loss, list of loss and metrics, or dictionary when ``return_dict=True``.
        """
        x_arr = as_float32_array(x, allow_int=False)
        y_arr = as_float32_array(y, allow_int=self.task == "classification")
        sw_arr = as_float32_array(sample_weight, allow_int=False)

        return self.model.evaluate(
            x=x_arr,
            y=y_arr,
            batch_size=batch_size,
            verbose=verbose,
            sample_weight=sw_arr,
            steps=steps,
            callbacks=callbacks,
            return_dict=return_dict,
            **kwargs,
        )

    def compile(self, **kwargs: Any) -> None:
        """
        Compile the underlying Keras model.

        :param kwargs: Any
            Keyword arguments forwarded to ``self.model.compile()``.
        :return: None
        """
        self.model.compile(**kwargs)
        self.is_compiled = True

    def fit(self, X: Any, y: Any, **kwargs: Any) -> Any:
        """
        Fit the compiled Keras model on tabular or array data.

        :param X: Any
            Training features (DataFrame, NumPy array, or backend tensor).
        :param y: Any
            Training labels (Series, DataFrame, NumPy array, or backend tensor).
        :param kwargs: Any
            Keyword arguments forwarded to ``self.model.fit()``.
        :return: keras.callbacks.History
            Keras training history object.
        :raises RuntimeError: If the model has not been compiled first.
        """
        if not self.is_compiled:
            raise RuntimeError("Model needs to be compiled first!")

        fit_kwargs = dict(kwargs)
        if "validation_data" in fit_kwargs and fit_kwargs["validation_data"] is not None:
            fit_kwargs["validation_data"] = self._prepare_validation_data(fit_kwargs["validation_data"])
        if "sample_weight" in fit_kwargs and fit_kwargs["sample_weight"] is not None:
            fit_kwargs["sample_weight"] = as_float32_array(fit_kwargs["sample_weight"], allow_int=False)

        x_arr = as_float32_array(X, allow_int=False)
        y_arr = as_float32_array(y, allow_int=self.task == "classification")
        history = self.model.fit(x_arr, y_arr, **fit_kwargs)
        self.model_history = history
        return history

    def predict(
        self,
        x: Any,
        batch_size: int | None = None,
        verbose: int | str = "auto",
        steps: int | None = None,
        callbacks: Any = None,
    ) -> np.ndarray:
        """
        Generate predictions from the underlying Keras model.

        :param x: Any
            Input features (DataFrame, NumPy array, or backend tensor).
        :param batch_size: int | None
            Number of samples per prediction batch.
        :param verbose: int | str
            Verbosity mode (``0``, ``1``, ``2``, or ``"auto"``).
        :param steps: int | None
            Total number of steps (batches) before declaring prediction finished.
        :param callbacks: Any
            List of Keras callbacks to apply during prediction.
        :return: numpy.ndarray
            NumPy array of model predictions.
        """
        x_arr = as_float32_array(x, allow_int=False)
        predictions = self.model.predict(
            x_arr,
            batch_size=batch_size,
            verbose=verbose,
            steps=steps,
            callbacks=callbacks,
        )
        return np.asarray(predictions)

    def save(self, save_path: str | Path | None = None) -> None:
        """
        Save the underlying Keras model to disk.

        :param save_path: str | Path | None
            Destination file path (typically ending in ``.keras``).
        :return: None
        """
        self.model.save(save_path)

    def basic_mlp(
        self,
        features: Any = None,
        labels: Any = None,
        batch_size: int = 128,
        epochs: int = 20,
        validation_split: float = 0.2,
        validation_data: tuple[Any, ...] | None = None,
        summary: bool = False,
    ) -> Any:
        """
        Build and train a baseline MLP model for small-molecule tabular data.

        The ``task`` set in :meth:`__init__` selects the output layer, loss, and metrics:
        ``"classification"`` uses a sigmoid output with ``binary_crossentropy`` and
        ``accuracy``; ``"regression"`` uses a linear output with ``mse``, ``mae``, and
        ``rmse``.

        :param features: Any
            Input features as a ``pandas.DataFrame`` or ``numpy.ndarray``.
        :param labels: Any
            Input labels as a ``pandas.Series``, ``pandas.DataFrame``, or ``numpy.ndarray``.
        :param batch_size: int
            Number of samples per gradient update. Defaults to ``128``.
        :param epochs: int
            Maximum number of epochs to train. Defaults to ``20``.
        :param validation_split: float
            Fraction of training data reserved for validation when ``validation_data`` is
            not supplied. Defaults to ``0.2``.
        :param validation_data: tuple[Any, ...] | None
            Optional validation tuple ``(x_val, y_val)`` overriding ``validation_split``.
        :param summary: bool
            If ``True``, build the model and return ``model.summary()`` without training.
        :return: Any
            Training ``History`` object, or the return value of ``model.summary()`` when
            ``summary=True``.
        """
        features_arr = as_float32_array(features, allow_int=False)
        shape = features_arr.shape[1]

        # regression predicts a continuous value, so the output layer has no activation
        if self.task == "regression":
            output_layer = Dense(units=1)
            loss = "mse"
            metrics: list[Any] = ["mae", keras.metrics.RootMeanSquaredError(name="rmse")]
        else:
            output_layer = Dense(units=1, activation="sigmoid")
            loss = "binary_crossentropy"
            metrics = ["accuracy"]

        # build model
        self.model = Sequential(
            [
                Input(shape=(shape,)),
                Dense(units=64, activation="relu", kernel_regularizer=L2(0.01)),
                Dropout(rate=0.5),
                Dense(units=32, activation="relu", kernel_regularizer=L2(0.01)),
                Dropout(rate=0.5),
                output_layer,
            ]
        )

        if summary is True:
            return self.model.summary()

        basic_model = self.model
        basic_model.compile(loss=loss, optimizer="adam", metrics=metrics)
        self.is_compiled = True

        callback = EarlyStopping(monitor="val_loss", patience=15, verbose=1)
        labels_arr = as_float32_array(labels, allow_int=self.task == "classification")

        fit_kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "epochs": epochs,
            "callbacks": [callback],
        }
        if validation_data is not None:
            fit_kwargs["validation_data"] = self._prepare_validation_data(validation_data)
        else:
            fit_kwargs["validation_split"] = validation_split

        model_history = basic_model.fit(features_arr, labels_arr, **fit_kwargs)
        self.model_history = model_history
        return model_history

    def plot_model(
        self,
        model: Any = None,
        save_path: str | Path | None = None,
        show_shapes: bool = True,
        show_dtype: bool = True,
        show_layer_names: bool = True,
        rankdir: str = "TB",
        expand_nested: bool = False,
        dpi: int = 300,
        show_layer_activations: bool = False,
        show_trainable: bool = False,
    ) -> Any:
        """
        Visualize a Keras model architecture via ``keras.utils.plot_model``.

        :param model: keras.Model | None
            Model to plot. Defaults to ``self.model`` when ``None``.
        :param save_path: str | Path | None
            Destination path to save the figure. If ``None``, uses Keras's default path.
        :param show_shapes: bool
            Display layer output shapes.
        :param show_dtype: bool
            Display layer data types.
        :param show_layer_names: bool
            Display layer names.
        :param rankdir: str
            Graph direction: ``"TB"`` (vertical) or ``"LR"`` (horizontal).
        :param expand_nested: bool
            Expand nested models into clusters.
        :param dpi: int
            Output image resolution in dots per inch.
        :param show_layer_activations: bool
            Display layer activation functions.
        :param show_trainable: bool
            Display whether each layer is trainable.
        :return: Any
            Return value of ``keras.utils.plot_model()``.
        """
        if model is None:
            model = self.model

        plot_params: dict[str, Any] = {
            "show_shapes": show_shapes,
            "show_dtype": show_dtype,
            "show_layer_names": show_layer_names,
            "rankdir": rankdir,
            "expand_nested": expand_nested,
            "dpi": dpi,
            "show_layer_activations": show_layer_activations,
            "show_trainable": show_trainable,
        }
        if save_path is not None:
            plot_params["to_file"] = str(save_path)

        return keras.utils.plot_model(model=model, **plot_params)

    def plot_history(
        self,
        model_history: Any,
        metrics: str | list[str] | None = None,
        plot: int | None = 2,
        legend_loc: str = "best",
        save_path: str | Path | None = None,
        line_color: tuple[str, str] = ("#1f77b4", "#ff7f0e"),
        title: str = "Keras Training History",
    ) -> None:
        """
        Plot training and validation curves from a Keras ``History`` object.

        Supports plotting 1, 2, or 4 metrics in a 1x1, 1x2, or 2x2 subplot grid. Validation
        curves (``val_<metric>``) are plotted automatically when present in
        ``model_history.history``.

        :param model_history: keras.callbacks.History
            History object returned by ``model.fit()``.
        :param metrics: str | list[str] | None
            Single metric name or list of metric names to plot. Defaults to
            ``["accuracy", "loss"]`` when ``None``.
        :param plot: int | None
            Retained for backwards compatibility; grid layout is inferred from the number
            of matched metrics (1, 2, or 4).
        :param legend_loc: str
            Matplotlib legend placement string. Defaults to ``"best"``.
        :param save_path: str | Path | None
            Optional file path to save the plotted figure at 300 DPI.
        :param line_color: tuple[str, str]
            Two-element tuple ``(train_color, val_color)`` for curve colors.
        :param title: str
            Overall figure title for multi-subplot grids.
        :return: None
        :raises ValueError: If none of the requested metrics exist in ``model_history.history``,
            more than 4 metrics are requested, or an odd number greater than 1 is requested.
        """
        import seaborn as sns

        sns.set_style("white")

        history = model_history.history
        input_metrics = ["accuracy", "loss"] if metrics is None else ([metrics] if isinstance(metrics, str) else list(metrics))
        matched_metrics = [metric for metric in input_metrics if metric in history]

        n_metrics = len(matched_metrics)
        if n_metrics == 0:
            raise ValueError("Input metrics not found!")
        if n_metrics > 4:
            raise ValueError("Can only create 4 plots in a grid!")

        layouts: dict[int, tuple[int, int, tuple[int, int]]] = {
            1: (1, 1, (7, 5)),
            2: (1, 2, (15, 5)),
            4: (2, 2, (15, 10)),
        }
        if n_metrics not in layouts:
            raise ValueError("Can only plot even number of metrics! Try plotting them individually!")

        nrows, ncols, figsize = layouts[n_metrics]
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        if n_metrics > 1:
            fig.suptitle(title)

        for ax, metric in zip(axes.flat, matched_metrics):
            ax.plot(history[metric], color=line_color[0], label="Train")
            val_key = f"val_{metric}"
            if val_key in history:
                ax.plot(history[val_key], color=line_color[1], label="Test")
            ax.legend(loc=legend_loc)
            ax.set_title(f"Model {metric.capitalize()}")
            ax.set_ylabel(metric.capitalize())
            ax.set_xlabel("Epoch")
            ax.grid(False)

        if n_metrics == 4:
            fig.subplots_adjust(hspace=0.3)

        if save_path is not None:
            fig.savefig(save_path, dpi=300)

        plt.show()

    def load_model(
        self,
        path: str | Path | None = None,
        compile: bool = True,
        **kwargs: Any,
    ) -> Any:
        """
        Load a saved Keras model from a ``.keras`` archive.

        When ``compile=True`` fails because a legacy archive embeds an optimizer class from an
        uninstalled or incompatible backend (for example, a PyTorch-saved optimizer loaded under
        ``"mlx"``), emits a warning and automatically retries with ``compile=False`` so the
        model can still be used for inference.

        :param path: str | Path | None
            File path to the saved ``.keras`` model archive.
        :param compile: bool
            Whether to compile the model after loading. Defaults to ``True``.
        :param kwargs: Any
            Additional keyword arguments forwarded to ``keras.saving.load_model()``.
        :return: keras.Model
            The deserialized Keras model instance.
        """
        try:
            return keras.saving.load_model(filepath=path, compile=compile, **kwargs)
        except (ModuleNotFoundError, ImportError, ValueError, TypeError, AttributeError, RuntimeError) as error:
            if not compile or not _is_cross_backend_compile_error(error, path=path):
                raise
            model = keras.saving.load_model(filepath=path, compile=False, **kwargs)
            warnings.warn(
                f"Loaded Keras model from {path!r} with compile=False because deserializing its "
                f"saved training configuration failed under the active backend ({error}). "
                "The model is ready for inference; call model.compile(...) before resuming training.",
                UserWarning,
                stacklevel=2,
            )
            return model


if __name__ == "__main__":
    import doctest

    doctest.testmod()
