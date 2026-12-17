"""
Base class and Optuna callbacks for hyperparameter optimization.
"""
from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import optuna
from optuna.study import StudyDirection
from optuna.trial import TrialState
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator

from mminer._backend import import_keras, is_keras_model

if TYPE_CHECKING:
    import keras

__all__ = ["Optimization", "EarlyStopping"]


class Optimization:
    """
    Base class providing shared parameter I/O and Optuna visualization utilities.
    """

    def __init__(
        self,
        x_train: np.ndarray | pd.DataFrame | None = None,
        x_test: np.ndarray | pd.DataFrame | None = None,
        y_train: np.ndarray | pd.DataFrame | None = None,
        y_test: np.ndarray | pd.DataFrame | None = None,
        features: np.ndarray | pd.DataFrame | None = None,
        labels: np.ndarray | pd.DataFrame | None = None,
        model: BaseEstimator | keras.Model | None = None,
        cv: int | list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        """
        Initialize the hyperparameter optimization base class.

        :param x_train: np.ndarray | pd.DataFrame | None
            Training feature matrix.
        :param x_test: np.ndarray | pd.DataFrame | None
            Validation or test feature matrix.
        :param y_train: np.ndarray | pd.DataFrame | None
            Training target values.
        :param y_test: np.ndarray | pd.DataFrame | None
            Validation or test target values.
        :param features: np.ndarray | pd.DataFrame | None
            Full dataset feature matrix (for example, containing cross-validation labels).
        :param labels: np.ndarray | pd.DataFrame | None
            Full dataset target values.
        :param model: BaseEstimator | keras.Model | None
            Optional model or estimator associated with the optimization run.
        :param cv: int | list[tuple[np.ndarray, np.ndarray]] | None
            Cross-validation fold count or list of train/test index tuples from ``CrossVal``.
        """
        self.model = model
        self.features = features
        self.labels = labels
        self.x_train = x_train
        self.x_test = x_test
        self.y_train = y_train
        self.y_test = y_test
        self.cv = cv

    def load_params(self, path: str | None = None) -> dict[str, Any]:
        """
        Load model hyperparameters from a JSON file.

        :param path: str | None
            Path to the JSON file containing model hyperparameters.
        :return: dict[str, Any]
            Parsed dictionary of hyperparameter names and values.
        :raises ValueError: If ``path`` is ``None`` or empty.
        """
        if not path:
            raise ValueError("A JSON file path must be provided to load_params().")
        with open(path, "r", encoding="utf-8") as f:
            params = json.load(f)

        return params

    @staticmethod
    def best_solutions(space: optuna.Study, savepath: str | None = None) -> dict[str, Any]:
        """
        Return the best hyperparameters from an Optuna study and optionally save them as JSON.

        :param space: optuna.Study
            Completed Optuna study returned by ``opt_model()``.
        :param savepath: str | None
            Optional file path where the best parameters are written as formatted JSON.
        :return: dict[str, Any]
            Dictionary of the best hyperparameter values.
        """
        params = space.best_params

        if savepath:
            with open(savepath, "w", encoding="utf-8") as f:
                json.dump(params, f, indent=4)

        return params

    def plot_trials(
        self,
        space: optuna.Study | None = None,
        title: str = "Trials vs. Optimization Score",
        xlabel: str = "Number of Trials",
        ylabel: str = "Score",
        color: str = "#1f77b4",
        linewidth: int = 2,
        fontsize: int = 14,
        figsize: tuple[int, int] = (10, 6),
        savepath: str | None = None,
    ) -> None:
        """
        Plot trial numbers against optimization scores.

        :param space: optuna.Study | None
            Optuna study returned by ``opt_model()``.
        :param title: str
            Title of the figure.
        :param xlabel: str
            Label for the x-axis.
        :param ylabel: str
            Label for the y-axis.
        :param color: str
            Line color name or hex code.
        :param linewidth: int
            Width of the plotted line.
        :param fontsize: int
            Font size for titles, axis labels, and tick labels.
        :param figsize: tuple[int, int]
            Figure dimensions as ``(width, height)`` in inches.
        :param savepath: str | None
            Optional file path to save the rendered figure.
        :return: None
        """
        space_df = space.trials_dataframe()

        plt.figure(figsize=figsize)
        sns.lineplot(data=space_df, x="number", y="value", color=color, linewidth=linewidth)
        plt.title(title, fontsize=fontsize)
        plt.xlabel(xlabel, fontsize=fontsize)
        plt.ylabel(ylabel, fontsize=fontsize)
        plt.xticks(fontsize=fontsize)
        plt.yticks(fontsize=fontsize)

        if savepath:
            plt.savefig(savepath, bbox_inches="tight", dpi=300)

        plt.show()

    def plot_search_space(
        self,
        study: optuna.Study,
        title: str | None = None,
        title_size: int = 20,
        fontsize: int = 14,
        height: int = 2,
        marker_size: int = 25,
        color: list[str] | None = None,
        savepath: str | None = None,
    ) -> None:
        """
        Plot a pairwise overview of the explored Optuna hyperparameter search space.

        :param study: optuna.Study
            Optuna study containing trial hyperparameter values.
        :param title: str | None
            Figure suptitle. Defaults to ``"Search Space"`` when ``None``.
        :param title_size: int
            Font size for the figure title.
        :param fontsize: int
            Font size for axis labels.
        :param height: int
            Height in inches of each facet in the pair grid.
        :param marker_size: int
            Marker size for upper-triangle scatter plots.
        :param color: list[str] | None
            Three-element list ``[kde_palette, scatter_color, diag_color]`` for plot styling.
        :param savepath: str | None
            Optional file path to save the rendered figure.
        :return: None
        """
        trials_df = study.trials_dataframe()

        # process and extract the hyperparameter columns
        df_params = trials_df.filter(regex="params_", axis=1)
        cols = df_params.columns.str.replace("params_", "", regex=True)
        df_params = df_params.rename(columns=dict(zip(df_params.columns, cols)))
        # remove non-searched columns (n_jobs, random_state) and any fixed/constant columns (e.g. SVC max_iter)
        df_params = df_params.drop(columns=[col for col in ["n_jobs", "random_state"] if col in df_params])
        constant_cols = [col for col in df_params.columns if df_params[col].nunique(dropna=True) <= 1]
        if len(constant_cols) < len(df_params.columns):
            df_params = df_params.drop(columns=constant_cols)

        # convert categorical columns to numeric codes
        for col in df_params.columns:
            if pd.api.types.is_object_dtype(df_params[col]) or pd.api.types.is_string_dtype(df_params[col]):
                df_params[col] = df_params[col].astype("category")

                mapping = dict(enumerate(df_params[col].cat.categories))
                print(f"Category mapping for {col}")
                for code, label in mapping.items():
                    print(f"  {code} → {label}")
                df_params[col] = df_params[col].cat.codes

        if title is None:
            title = "Search Space"

        sns.set_style("white")

        if color:
            color_kdeplot = color[0]
            color_dots = color[1]
            color_line = color[2]
        else:
            color_kdeplot = "ch:s=.25,rot=-.25"
            color_dots = "red"
            color_line = "red"

        # generate pair grid
        img = sns.PairGrid(df_params, diag_sharey=False, height=height)
        img = img.map_upper(sns.scatterplot, s=marker_size, color=color_dots, alpha=0.2)
        img = img.map_lower(
            sns.kdeplot,
            fill=True,
            cmap=sns.color_palette(color_kdeplot, as_cmap=True),
        )
        img = img.map_diag(sns.kdeplot, fill=True, alpha=0.2, color=color_line, linewidth=1.5)

        for ax in img.axes.flatten():
            ax.set_xlabel(ax.get_xlabel(), fontsize=fontsize)
            ax.set_ylabel(ax.get_ylabel(), fontsize=fontsize)
            ax.tick_params(axis="both", labelsize=12)

        plt.suptitle(title, y=1.02, fontsize=title_size)

        if savepath:
            plt.savefig(savepath, bbox_inches="tight", dpi=300)

        plt.show()

    def plot_model(
        self,
        model: keras.Model | keras.Sequential | None = None,
        show_fig: bool = False,
        savepath: str = "model.png",
        show_shapes: bool = True,
        show_dtype: bool = True,
        show_layer_names: bool = False,
        direction: str = "TB",
        expand_nested: bool = False,
        dpi: int = 300,
        show_layer_activations: bool = True,
        show_trainable: bool = False,
        **kwargs: Any,
    ) -> Any:
        """
        Convert a Keras model to dot format and save it to an image file.

        :param model: keras.Model | keras.Sequential | None
            Keras model to visualize. Falls back to ``self.model`` when ``None``.
        :param show_fig: bool
            If ``True``, return the image object produced by ``keras.utils.plot_model()``.
        :param savepath: str
            Output image file path.
        :param show_shapes: bool
            Whether to display layer input/output shape information.
        :param show_dtype: bool
            Whether to display layer dtypes.
        :param show_layer_names: bool
            Whether to display layer names.
        :param direction: str
            Graph orientation passed as ``rankdir``: ``"TB"`` (vertical) or ``"LR"`` (horizontal).
        :param expand_nested: bool
            Whether to expand nested models into clusters.
        :param dpi: int
            Output image resolution in dots per inch.
        :param show_layer_activations: bool
            Whether to display layer activation functions.
        :param show_trainable: bool
            Whether to display whether each layer is trainable.
        :param kwargs: Any
            Additional keyword arguments forwarded to ``keras.utils.plot_model()``.
        :return: Any
            Image object when ``show_fig`` is ``True``; otherwise ``None``.
        :raises AttributeError: If ``model`` is not a Keras ``Model`` instance.
        """
        if model is None:
            model = self.model
        if not is_keras_model(model):
            raise AttributeError("Not a Keras model!")

        keras_mod = import_keras()
        fig = keras_mod.utils.plot_model(
            model=model,
            to_file=savepath,
            show_shapes=show_shapes,
            show_dtype=show_dtype,
            show_layer_names=show_layer_names,
            rankdir=direction,
            expand_nested=expand_nested,
            dpi=dpi,
            show_layer_activations=show_layer_activations,
            show_trainable=show_trainable,
            **kwargs,
        )

        if show_fig is True:
            return fig
        return None


class EarlyStopping:
    """
    Optuna study callback enforcing early stopping on stagnant or consecutively pruned trials.
    """

    def __init__(self, patience: int = 30, n_prune: int = 30) -> None:
        """
        Configure Optuna trial-level early stopping criteria.

        :param patience: int
            Maximum number of completed trials without score improvement before stopping.
        :param n_prune: int
            Maximum number of consecutive pruned trials before stopping.
        """
        self.patience = patience
        self.prune_threshold = n_prune
        self.n_prune = 0
        self.best_score: float | None = None
        self.unimproved_trials = 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        """
        Inspect the most recent trial and stop the study if stopping criteria are met.

        :param study: optuna.Study
            Active Optuna study being optimized.
        :param trial: optuna.trial.FrozenTrial
            Most recently finished trial.
        :return: None
        """
        # track consecutive pruned trials
        if trial.state == TrialState.PRUNED:
            self.n_prune += 1
        else:
            self.n_prune = 0

        if self.n_prune >= self.prune_threshold:
            print(f"Early stopping triggered: {self.n_prune} consecutive trials pruned!")
            study.stop()
            return

        # ignore failed, pruned, or non-finite trials when tracking score improvement
        if trial.state != TrialState.COMPLETE or trial.value is None or not math.isfinite(trial.value):
            return

        if self.best_score is None:
            self.best_score = trial.value
            return

        direction = getattr(study, "direction", StudyDirection.MAXIMIZE)
        improved = (
            trial.value < self.best_score
            if direction == StudyDirection.MINIMIZE
            else trial.value > self.best_score
        )
        if improved:
            self.best_score = trial.value
            self.unimproved_trials = 0
        else:
            self.unimproved_trials += 1

        if self.unimproved_trials >= self.patience:
            print(f"Early stopping triggered: No improvement after {self.unimproved_trials} trials!")
            study.stop()


if __name__ == "__main__":
    import doctest

    doctest.testmod()
