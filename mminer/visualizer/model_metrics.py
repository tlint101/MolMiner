"""
Model evaluation metrics, classification/regression plots, and enrichment utilities.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Optional, Union

from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import LearningCurveDisplay, learning_curve

from mminer._backend import as_float32_array, is_keras_model

if TYPE_CHECKING:
    import keras

__all__ = [
    "ModelMetrics",
    "ModelStats",
    "ConfusionMatrix",
    "ConfusionMatrixDisplay",
    "ClassificationReport",
    "plot_enrichment",
]


# Scripts for comparing classification models.


class ModelStats:
    def __init__(self, data: pd.DataFrame = None):
        self.data = data

    def flatten_array_data(self, score_col: str = None, model_col: str = "Model"):
        """
        Support function. This will accept a column containing an array. The column will be flattened and output a final
        dataframe containing the Model labels and its indicated scoring metric.

        :param score_col: str
            Name of column containing scores.
        :param model_col:
            Name of column containing model labels. Default is "Model"
        :return:
        """

        data = self.data.copy()

        # slice DataFrame
        data = data[[model_col, score_col]]

        # Flatten array by input column and convert to numeric
        flatten_df = data.explode(column=score_col).reset_index(drop=True)
        flatten_df[score_col] = pd.to_numeric(flatten_df[score_col], errors="coerce")

        return flatten_df


# Scripts for evaluating classification and regression models.


class ModelMetrics:
    def __init__(self, X_train=None, X_test=None, y_train=None, y_test=None, feat_col=None, label_col=None):
        """
        Params are used to initialize the ModelMetrics class. If only 'feat_col' and 'label_col' are given, then they
        will be used as X_test and y_test respectively.
        :param X_train:
        :param X_test:
        :param y_train:
        :param y_test:
        :param feat_col:
        :param label_col:
        """
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        if X_train is None and X_test is None and y_train is None and y_test is None:
            self.X_test = feat_col
            self.y_test = label_col

    def classification_report(
        self,
        model: Any,
        fit_model: bool = False,
        labels: list[str] | None = None,
        support: bool = True,
        cmap: str = "Blues",
        cbar: bool = True,
        plot: bool = True,
        title: str | None = None,
        savepath: str | None = None,
        cutoff: float = 0.5,
    ) -> str | None:
        """
        Generate a classification report showing precision, recall, F1, and support scores.

        Supports scikit-learn, XGBoost, and Keras classification models natively (without
        requiring ``scikeras``).

        :param model: Any
            Classification model (scikit-learn estimator, XGBoost classifier, or ``keras.Model``).
        :param fit_model: bool
            If ``True``, assumes ``model`` is already fitted. If ``False``, fits ``model`` on
            ``self.X_train`` and ``self.y_train`` before predicting. Defaults to ``False``.
        :param labels: list[str] | None
            Class names corresponding to the target labels. Defaults to ``["Inactive", "Active"]``.
        :param support: bool
            Whether to display per-class support counts in the plotted heatmap.
        :param cmap: str
            Matplotlib/Seaborn colormap name for the heatmap.
        :param cbar: bool
            Whether to display the color bar.
        :param plot: bool
            If ``True``, renders the heatmap via :func:`ClassificationReport`. If ``False``,
            returns the text classification report string.
        :param title: str | None
            Optional title for the plotted heatmap.
        :param savepath: str | None
            Optional file path to save the plotted heatmap at 300 DPI.
        :param cutoff: float
            Probability cutoff applied to binary Keras sigmoid outputs to obtain discrete
            integer predictions. Ignored for multi-class Keras models (uses ``argmax``) and
            non-Keras models. Defaults to ``0.5``.
        :return: str | None
            Text classification report when ``plot=False``, otherwise ``None``.
        """
        if labels is None:
            labels = ["Inactive", "Active"]

        # fit model if needed
        if not fit_model:
            if _is_keras_model(model):
                model.fit(
                    as_float32_array(self.X_train, allow_int=False),
                    as_float32_array(self.y_train, allow_int=True),
                )
            else:
                model.fit(self.X_train, self.y_train)

        # generate predictions and score
        if _is_keras_model(model):
            y_pred = _predict_keras_classes(model, self.X_test, cutoff=cutoff)
        else:
            y_pred = model.predict(self.X_test)

        # plot
        if plot:
            ClassificationReport(self.y_test, y_pred, support=support, class_names=labels, cbar=cbar, cmap=cmap)

            # extract model type to add to plot
            if title is None:
                raw_name = model.__class__.__name__
                clean_name = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw_name)
                title = f"{clean_name} Classification Report"

            plt.title(title)
            plt.tight_layout()

            # savepath
            if savepath:
                plt.savefig(savepath, dpi=300)
            plt.show()
            return None

        report = classification_report(self.y_test, y_pred, target_names=labels, digits=3)
        return report

    def confusion_matrix(
        self,
        model: Any,
        fit_model: bool = False,
        labels: list[str] | str | None = None,
        cmap: str = "Blues",
        plot: bool = True,
        title: str | None = None,
        cbar: bool = True,
        savepath: str | None = None,
        cutoff: float = 0.5,
    ) -> np.ndarray | None:
        """
        Compute and optionally plot the confusion matrix for a classification model.

        Supports scikit-learn, XGBoost, and Keras classification models natively (without
        requiring ``scikeras``).

        :param model: Any
            Classification model (scikit-learn estimator, XGBoost classifier, or ``keras.Model``).
        :param fit_model: bool
            If ``True``, assumes ``model`` is already fitted. If ``False``, fits ``model`` on
            ``self.X_train`` and ``self.y_train`` before predicting. Defaults to ``False``.
        :param labels: list[str] | str | None
            Class names corresponding to the target labels. Defaults to ``["Inactive", "Active"]``.
        :param cmap: str
            Matplotlib/Seaborn colormap name for the heatmap.
        :param plot: bool
            If ``True``, renders the confusion matrix heatmap. If ``False``, returns the
            confusion matrix NumPy array directly.
        :param title: str | None
            Optional title for the confusion matrix plot.
        :param cbar: bool
            Whether to display the color bar.
        :param savepath: str | None
            Optional file path to save the plotted confusion matrix at 300 DPI.
        :param cutoff: float
            Probability cutoff applied to binary Keras sigmoid outputs to obtain discrete
            integer predictions. Ignored for multi-class Keras models (uses ``argmax``) and
            non-Keras models. Defaults to ``0.5``.
        :return: numpy.ndarray | None
            Confusion matrix array when ``plot=False``, otherwise ``None``.
        """
        if labels is None:
            labels = ["Inactive", "Active"]

        # fit model if needed
        if not fit_model:
            if _is_keras_model(model):
                model.fit(
                    as_float32_array(self.X_train, allow_int=False),
                    as_float32_array(self.y_train, allow_int=True),
                )
            else:
                model.fit(self.X_train, self.y_train)

        # generate predictions and score
        if _is_keras_model(model):
            y_pred = _predict_keras_classes(model, self.X_test, cutoff=cutoff)
        else:
            y_pred = model.predict(self.X_test)

        # plot
        if plot:
            ConfusionMatrix(self.y_test, y_pred, labels, cbar, cmap)

            plt.tight_layout()

            if savepath and title:
                plt.title(title)
                plt.tight_layout()
                plt.savefig(savepath, dpi=300)
            elif savepath and title is None:
                plt.tight_layout()
                plt.savefig(savepath, dpi=300)
            elif savepath is None and title:
                plt.title(title)
                plt.tight_layout()
            plt.show()
            return None

        return confusion_matrix(self.y_test, y_pred)

    def predict_metrics(self, model, X_test=None, y_test=None):
        """
        Generate scoring metrics for an indicated model and predictions.

        :param model: Any
            Fitted scikit-learn, XGBoost, or Keras classification model.
        :param X_test: Any
            Data containing features to predict. Defaults to ``self.X_test`` when ``None``.
        :param y_test: Any
            Data containing labels to evaluate. Defaults to ``self.y_test`` when ``None``.
        :return: pd.DataFrame
            Single-row DataFrame with ``Model``, ``Accuracy``, ``Recall``, ``Precision``,
            ``MCC``, and ``ROC`` columns.
        """
        if X_test is None:
            X_test = self.X_test
        if y_test is None:
            y_test = self.y_test

        if _is_keras_model(model):
            raw_probs = _predict_keras_raw(model, X_test)
            y_predict_probability = (
                raw_probs[:, 1] if raw_probs.ndim == 2 and raw_probs.shape[1] > 1 else raw_probs.ravel()
            )
            model_predict = _predict_keras_classes(model, X_test)
        else:
            model_predict = model.predict(X_test)
            # roc_auc_score requires true binary labels and a positive-class score, not predicted class
            y_predict_probability = _score_column(model, X_test)

        accuracy = accuracy_score(y_test, model_predict)
        recall = recall_score(y_test, model_predict)
        precision = precision_score(y_test, model_predict)
        mcc = matthews_corrcoef(y_test, model_predict)
        roc = roc_auc_score(y_test, y_predict_probability)

        # place results in array and generate DataFrame
        model_name = model.__class__.__name__
        scores = [[model_name, accuracy, recall, precision, mcc, roc]]
        col_headers = ["Model", "Accuracy", "Recall", "Precision", "MCC", "ROC"]
        df = pd.DataFrame(scores, columns=col_headers)

        return df

    def plot_learning_curve(self, model, x_features: Union[pd.DataFrame, np.ndarray] = None,
                            y_values: Union[pd.DataFrame, np.ndarray] = None, score_name: str = "Accuracy",
                            title: str = "Learning Curve", figsize: tuple = (6.4, 4.8), savepath=None):
        """
        Genereate a learning curve plot for a sklearn model. Needs the data used for training and activity labels.
        :param model:
            An sklearn model. Must be already fitted.
        :param x_features: Union[pd.DataFrame, np.array]
            Input features used for training the data.
        :param y_values: Union[pd.DataFrame, np.array]
            Input labels used for training the data.
        :param score_name: str
            Label for the Y-axis. Defaults to Accuracy.
        :param title: str
            Set the title of the plot.
        :param figsize: tuple
            Set the figure size.
        :param savepath: str
            Indicate save location for the plot.
        :return:
        """
        # check instance variables
        if x_features is None:
            x_features = self.X_test
        if y_values is None:
            y_values = self.y_test

        # get learning_curve values
        train_sizes, train_scores, test_scores = learning_curve(model, x_features, y_values)

        # ensure default sklearn colors are used
        plt.rcdefaults()
        fig, ax = plt.subplots(figsize=figsize)

        # plot LearningCurveDisplay
        plot = LearningCurveDisplay(train_sizes=train_sizes, train_scores=train_scores, test_scores=test_scores,
                                    score_name=score_name)
        plot.plot(ax=ax)

        ax.set_title(title)
        plt.tight_layout()
        if savepath:
            plt.savefig(savepath, dpi=300)

        plt.show()

    def plot_ROC(self, model: Union[list, BaseEstimator, object] = None, X_test=None, y_test=None,
                 title: str = None, label: Union[str, list] = None, color: Union[str, list] = None,
                 legend_loc: str = "lower right", figsize: tuple[float, float] = (10, 5), fontsize: int = 12,
                 titlesize: int = 15, grid: bool = False, savepath: str = None, **kwargs):
        """
        Plot ROC Curve. Can be for a single model or a list of models.
        :param model: [list, BaseEstimator, object]
            An sklearn or XGBoost model to plot. Can be a single model or a list of models.
        :param X_test:
            Dataset containing features to predict
        :param y_test:
            Dataset containing labels to predict
        :param title: str
            Title of the plot. If None is given, the default title will be used.
        :param label: Union[str, list]
            The labels for indicated model. If None is given, will default to ModelX, where X is a number.
        :param color: Union[str, list]
            Set color scheme for groups in plot. Can be a string or a list of colors.
        :param legend_loc: str
            Set the location of the figure legend.
        :param figsize: tuple
            Set figure size.
        :param fontsize: int
            Font size for axis
        :param titlesize: int
            Font size for title
        :param grid: bool
            Set grid.
        :param savepath: str
            Filepath to save figure.
        :param kwargs:
            A set of kwargs associated with sklearn RocCurveDisplay
        :return:
        """
        if X_test is None: X_test = self.X_test
        if y_test is None: y_test = self.y_test

        plt.figure(figsize=figsize)
        ax = plt.gca()

        # set model, colors sand label conditions
        models = model if isinstance(model, list) else [model]
        colors = color if isinstance(color, list) else ([color] if color else [])
        labels = label if isinstance(label, list) else ([label] if label is not None else [])

        # loop through models list
        for i, mod in enumerate(models):
            current_color = colors[i] if i < len(colors) else None
            base_label = labels[i] if i < len(labels) else f"Model {i + 1}"

            if hasattr(mod, "predict_proba") or hasattr(mod, "decision_function"):
                # "decision_function covers SVC
                curve = {"color": current_color} if current_color is not None else None
                RocCurveDisplay.from_estimator(mod, X_test, y_test, ax=ax, curve_kwargs=curve, **kwargs)
                # calculate score
                # get proba
                y_prob = _score_column(mod, X_test)
                auc_score = roc_auc_score(y_test, y_prob)
                # update label
                ax.get_lines()[-1].set_label(f"{base_label} (AUC = {auc_score:.3f})")
            else:
                # keras model
                y_score = _predict_keras_raw(mod, X_test)
                if y_score.ndim == 2 and y_score.shape[1] > 1:
                    y_score = y_score[:, 1]
                else:
                    y_score = y_score.ravel()

                fpr, tpr, _ = roc_curve(y_test, y_score)
                auc_score = roc_auc_score(y_test, y_score)
                ax.plot(fpr, tpr, color=current_color, label=f"{base_label} (AUC = {auc_score:.3f})")

        # diagonal line for random chance (AUC = 0.5)
        ax.plot([0, 1], [0, 1], color='gainsboro', linestyle='--', label='Chance')

        if title is None: title = "ROC Curves"
        plt.grid(grid)
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate", fontsize=fontsize)
        plt.ylabel("True Positive Rate", fontsize=fontsize)
        plt.title(title, fontsize=titlesize)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc=legend_loc)
        plt.tight_layout()
        if savepath: plt.savefig(savepath, dpi=300)
        plt.show()

    def plot_PR(self, model: Union[list, object] = None, X_test=None, y_test=None,
                title: str = None, label: Union[str, list] = None, color: Union[str, list] = None,
                legend_loc: str = "lower right", figsize: tuple[float, float] = (10, 5),
                fontsize: int = 12, titlesize: int = 15, grid: bool = False, savepath: str = None, **kwargs):
        """
        Plot Precision-Recall Curve. Can be for a single model or a list of models.
        :param model: Union[list, BaseEstimator]
           An sklearn or XGBoost model to plot. Can be a single model or a list of models.
        :param X_test:
            Dataset containing features to predict
        :param y_test:
            Dataset containing labels to predict
        :param title: str
            Title of the plot. If None is given, the default title will be used.
        :param label: Union[str, list]
            The labels for indicated model. If None is given, will default to ModelX, where X is a number.
        :param color: Union[str, list]
            Set color scheme for groups in plot. Can be a string or a list of colors.
        :param legend_loc: str
            Set the location of the figure legend.
        :param figsize: tuple
            Set figure size.
        :param fontsize: int
            Font size for axis
        :param titlesize: int
            Font size for title
        :param grid: bool
            Set grid.
        :param savepath: str
            Filepath to save figure.
        :param kwargs:
            A set of kwargs associated with sklearn RocCurveDisplay
       :return:
        :return:
        """
        if X_test is None: X_test = self.X_test
        if y_test is None: y_test = self.y_test

        plt.figure(figsize=figsize)
        ax = plt.gca()

        # set model, colors sand label conditions
        models = model if isinstance(model, list) else [model]
        colors = color if isinstance(color, list) else ([color] if color else [])
        labels = label if isinstance(label, list) else ([label] if label is not None else [])

        # loop through models list
        for i, mod in enumerate(models):
            current_color = colors[i] if i < len(colors) else None
            base_label = labels[i] if i < len(labels) else f"Model {i + 1}"

            if hasattr(mod, "predict_proba") or hasattr(mod, "decision_function"):
                # "decision_function covers SVC
                curve = {"color": current_color} if current_color is not None else None
                PrecisionRecallDisplay.from_estimator(mod, X_test, y_test, ax=ax, curve_kwargs=curve, **kwargs)
                # calculate score
                # get proba
                y_prob = _score_column(mod, X_test)
                auprc_score = average_precision_score(y_test, y_prob)
                # update label
                ax.get_lines()[-1].set_label(f"{base_label} (AUPRC = {auprc_score:.3f})")
            else:
                # keras model
                y_score = _predict_keras_raw(mod, X_test)
                if y_score.ndim == 2 and y_score.shape[1] > 1:
                    y_score = y_score[:, 1]
                else:
                    y_score = y_score.ravel()

                precision, recall, _ = precision_recall_curve(y_test, y_score)
                auprc_score = average_precision_score(y_test, y_score)
                ax.plot(recall, precision, color=current_color, label=f"{base_label} (AUC = {auprc_score:.3f})")

        if title is None: title = "Precision-Recall Curves"
        plt.grid(grid)
        plt.xlim([0.0, 1.05])
        plt.ylim([0.0, 1.05])
        plt.xlabel("Recall", fontsize=fontsize)
        plt.ylabel("Precision", fontsize=fontsize)
        plt.title(title, fontsize=titlesize)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc=legend_loc)
        plt.tight_layout()
        if savepath: plt.savefig(savepath, dpi=300)
        plt.show()

    def prediction_confidence(
        self,
        model: list[Any] | BaseEstimator | keras.Model | None = None,
        test_val: pd.DataFrame | np.ndarray | None = None,
        test_val_labels: pd.DataFrame | pd.Series | np.ndarray | None = None,
        title: str | None = None,
        color: tuple[str, str] = ("skyblue", "salmon"),
        labels: tuple[str, str] | None = None,
        kde: bool = False,
        legend_loc: str | None = None,
        figsize: tuple[float, float] = (10, 5),
        savepath: str | None = None,
    ) -> Any:
        """
        Plot predicted probability distributions split by true inactive and active classes.

        :param model: list[Any] | BaseEstimator | keras.Model | None
            Fitted classification model (scikit-learn estimator or ``keras.Model``).
        :param test_val: pd.DataFrame | np.ndarray | None
            Test features. Defaults to ``self.X_test`` when ``None``.
        :param test_val_labels: pd.DataFrame | pd.Series | np.ndarray | None
            True binary labels. Defaults to ``self.y_test`` when ``None``.
        :param title: str | None
            Plot title. Defaults to ``"Prediction Confidence"``.
        :param color: tuple[str, str]
            Histogram colors for inactive and active classes.
        :param labels: tuple[str, str] | None
            Legend labels for inactive and active classes. Defaults to ``("Inactive", "Active")``.
        :param kde: bool
            Whether to overlay a kernel density estimate curve.
        :param legend_loc: str | None
            Optional legend location passed to Matplotlib.
        :param figsize: tuple[float, float]
            Figure dimensions ``(width, height)`` in inches.
        :param savepath: str | None
            Optional file path to save the figure at 300 DPI.
        :return: matplotlib.figure.Figure
            The generated Matplotlib figure.
        :raises ValueError: If ``model`` does not expose a supported prediction method.
        """
        if test_val is None:
            test_val = self.X_test
        label_val = self.y_test if test_val_labels is None else test_val_labels
        if labels is None:
            labels = ("Inactive", "Active")

        # prep dataset
        input_labels = np.ravel(label_val)

        # separate the features based on the labels
        feat_inactive = test_val[input_labels == 0]
        feat_active = test_val[input_labels == 1]

        if isinstance(model, BaseEstimator) or _is_keras_model(model):
            if hasattr(model, "predict_proba") or hasattr(model, "decision_function"):
                predict_inactive = _score_column(model, feat_inactive)
                predict_active = _score_column(model, feat_active)
            elif hasattr(model, "predict"):
                if _is_keras_model(model):
                    raw_inactive = _predict_keras_raw(model, feat_inactive)
                    raw_active = _predict_keras_raw(model, feat_active)
                    predict_inactive = (
                        raw_inactive[:, 1]
                        if raw_inactive.ndim == 2 and raw_inactive.shape[1] > 1
                        else raw_inactive.ravel()
                    )
                    predict_active = (
                        raw_active[:, 1]
                        if raw_active.ndim == 2 and raw_active.shape[1] > 1
                        else raw_active.ravel()
                    )
                else:
                    predict_inactive = np.asarray(model.predict(feat_inactive)).ravel()
                    predict_active = np.asarray(model.predict(feat_active)).ravel()
            else:
                raise ValueError("Cannot predict with model!")
        else:
            raise ValueError("Cannot predict with model!")

        # plot results
        figure, ax = plt.subplots(figsize=figsize)
        sns.histplot(predict_inactive, bins=50, kde=kde, color=color[0], label=labels[0], alpha=0.7, ax=ax)
        sns.histplot(predict_active, bins=50, kde=kde, color=color[1], label=labels[1], alpha=0.7, ax=ax)

        if title is None:
            title = "Prediction Confidence"

        ax.set_title(title)
        ax.set_xlabel("Predicted Probability")
        ax.set_ylabel("Frequency")
        if legend_loc is not None:
            ax.legend(loc=legend_loc)
        else:
            ax.legend()
        figure.tight_layout()

        if savepath:
            figure.savefig(savepath, dpi=300)

        plt.show()
        plt.close(figure)
        return figure

    def regression_report(self, model: Any, fit_model: bool = False) -> pd.DataFrame:
        """
        Generate a regression report showing R2, RMSE, and MAE scores on the test set.

        :param model: Any
            Regression model (scikit-learn estimator, XGBoost regressor, or ``keras.Model``).
        :param fit_model: bool
            If ``True``, assumes ``model`` is already fitted. If ``False``, fits ``model`` on
            ``self.X_train`` and ``self.y_train`` before predicting.
        :return: pd.DataFrame
            Single-row DataFrame with ``Model``, ``R2``, ``RMSE``, and ``MAE`` columns.
        """
        # fit model if needed
        if not fit_model:
            if _is_keras_model(model):
                model.fit(
                    as_float32_array(self.X_train, allow_int=False),
                    as_float32_array(self.y_train, allow_int=False),
                )
            else:
                model.fit(self.X_train, self.y_train)

        # generate predictions and score
        y_true = np.ravel(self.y_test)
        if _is_keras_model(model):
            y_pred = _predict_keras_raw(model, self.X_test).ravel()
        else:
            y_pred = np.ravel(model.predict(self.X_test))
        r2 = r2_score(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)

        # place results in array and generate DataFrame
        model_name = model.__class__.__name__
        scores = [[model_name, r2, rmse, mae]]
        col_headers = ["Model", "R2", "RMSE", "MAE"]
        df = pd.DataFrame(scores, columns=col_headers)

        return df

    def plot_regression(self, model: Union[BaseEstimator, object] = None, X_test=None, y_test=None, title: str = None,
                        color: str = None, legend_loc: str = "upper left", figsize: tuple[float, float] = (6, 6),
                        fontsize: int = 12, titlesize: int = 15, grid: bool = False, savepath: str = None):
        """
        Plot predicted vs. actual values for a regression model. The R2, RMSE and MAE scores are shown in the legend.
        :param model: [BaseEstimator, object]
            A fitted sklearn or XGBoost regression model.
        :param X_test:
            Dataset containing features to predict
        :param y_test:
            Dataset containing the actual values
        :param title: str
            Title of the plot. If None is given, the default title will be used.
        :param color: str
            Set color of the points.
        :param legend_loc: str
            Set the location of the figure legend.
        :param figsize: tuple
            Set figure size.
        :param fontsize: int
            Font size for axis
        :param titlesize: int
            Font size for title
        :param grid: bool
            Set grid.
        :param savepath: str
            Filepath to save figure.
        :return:
        """
        if X_test is None: X_test = self.X_test
        if y_test is None: y_test = self.y_test

        # generate predictions and score
        y_true = np.ravel(y_test)
        if _is_keras_model(model):
            y_pred = _predict_keras_raw(model, X_test).ravel()
        else:
            y_pred = np.ravel(model.predict(X_test))
        r2 = r2_score(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)

        plt.figure(figsize=figsize)
        ax = plt.gca()
        ax.scatter(y_true, y_pred, color=color, alpha=0.5)

        # diagonal line for a perfect prediction
        limits = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        ax.plot(limits, limits, color='gainsboro', linestyle='--')

        # scores only in the legend, one per line with no markers
        for score in [f"$R^2$ = {r2:.3f}", f"RMSE = {rmse:.3f}", f"MAE = {mae:.3f}"]:
            ax.plot([], [], ' ', label=score)

        if title is None: title = "Predicted vs. Actual"
        plt.grid(grid)
        plt.xlabel("Actual", fontsize=fontsize)
        plt.ylabel("Predicted", fontsize=fontsize)
        plt.title(title, fontsize=titlesize)
        ax.legend(loc=legend_loc, handlelength=0, handletextpad=0)
        plt.tight_layout()
        if savepath: plt.savefig(savepath, dpi=300)
        plt.show()

    def plot_residuals(self, model: Union[BaseEstimator, object] = None, X_test=None, y_test=None,
                       histogram: bool = False, title: str = None, color: tuple = (None, None),
                       legend_loc: str = "best", figsize: tuple[float, float] = (8, 5), fontsize: int = 12,
                       titlesize: int = 15, grid: bool = False, savepath: str = None):
        """
        Plot the residuals (actual - predicted) against the predicted values for a regression model. Points above 0
        are under-predicted and points below 0 are over-predicted. Both the train and test sets are shown with their
        R2 scores in the legend. If ModelMetrics() has no train set, only the test set is shown.
        :param model: [BaseEstimator, object]
            A fitted sklearn or XGBoost regression model.
        :param X_test:
            Dataset containing features to predict
        :param y_test:
            Dataset containing the actual values
        :param histogram: bool
            Add a histogram of the residuals to the right side of the plot. Defaults to False.
        :param title: str
            Title of the plot. If None is given, the default title will be used.
        :param color: tuple
            Set color of the points and histogram as (train color, test color).
        :param legend_loc: str
            Set the location of the figure legend.
        :param figsize: tuple
            Set figure size.
        :param fontsize: int
            Font size for axis
        :param titlesize: int
            Font size for title
        :param grid: bool
            Set grid.
        :param savepath: str
            Filepath to save figure.
        :return:
        """
        if X_test is None: X_test = self.X_test
        if y_test is None: y_test = self.y_test

        # datasets to plot as (label, features, actual values, color). Train set is only added if available.
        datasets = [("Test", X_test, y_test, color[1])]
        if self.X_train is not None and self.y_train is not None:
            datasets.insert(0, ("Train", self.X_train, self.y_train, color[0]))

        # add a narrow axis on the right side for the histogram
        if histogram:
            fig, (ax, hist_ax) = plt.subplots(1, 2, sharey=True, figsize=figsize, gridspec_kw={"width_ratios": [4, 1]})
        else:
            fig, ax = plt.subplots(figsize=figsize)

        for name, X, y, current_color in datasets:
            # generate predictions and residuals
            y_true = np.ravel(y)
            if _is_keras_model(model):
                y_pred = _predict_keras_raw(model, X).ravel()
            else:
                y_pred = np.ravel(model.predict(X))
            residuals = y_true - y_pred
            r2 = r2_score(y_true, y_pred)

            points = ax.scatter(y_pred, residuals, color=current_color, alpha=0.5, label=f"{name} $R^2$ = {r2:.3f}")
            if histogram:
                # match the histogram color to the points
                hist_ax.hist(residuals, bins=50, orientation="horizontal", color=points.get_facecolor()[0])

        # horizontal line for a perfect prediction
        ax.axhline(0, color='gainsboro', linestyle='--')
        if histogram:
            hist_ax.axhline(0, color='gainsboro', linestyle='--')
            hist_ax.set_xlabel("Count", fontsize=fontsize)
            hist_ax.grid(grid)

        if title is None: title = "Residual Plot"
        ax.grid(grid)
        ax.set_xlabel("Predicted", fontsize=fontsize)
        ax.set_ylabel("Residual (Actual - Predicted)", fontsize=fontsize)
        ax.set_title(title, fontsize=titlesize)
        ax.legend(loc=legend_loc)
        plt.tight_layout()
        if savepath: plt.savefig(savepath, dpi=300)
        plt.show()


def plot_enrichment(data: pd.DataFrame = None, rank_col: Union[str, list] = None, true_col: str = None,
                    title: str = None, label: Union[str, list] = None, color: Union[str, list] = None,
                    fill: bool = False, figsize: tuple[float, float] = (8, 8), savefig: str = None,
                    top_x=None, **kwargs):
    """
    Generate an enrichment curve plot. This can be used in conjunction with docking results or other methods that
    will rank molecules before final selection.
    :param data: pd.DataFrame
        A DataFrame containing molecules, their rank, and their actual label.
    :param rank_col: Union[str, list]
        Indicate column containing the molecule rank.
    :param true_col: str
        Indicate column containing the true label.
    :param title: str
        Title of the plot. If None is given, the default title will be used.
    :param label: Union[str, list]
        Label of the lines. If None is given, the default label will be used.
    :param color: Union[str, list]
        Set color scheme for the model and random line in plot. Can be a single string, which modifies the model
        color, or a list, which will modify both the model and the random line.
    :param fill: bool
        Determine whether to fill the area under the curve.
    :param figsize: tuple
        Set figure size.
    :param savefig: str
        Filepath to save figure.
    :param kwargs:
        A set of kwargs associated with plt.plot()
    :return:
    """
    # convert rank_col input into a list if needed
    if isinstance(rank_col, str):
        rank_col = [rank_col]

    # set color palette
    if isinstance(color, str):
        line_color = [color]
        random_color = 'black'
    elif isinstance(color, list):
        line_color = color
        random_color = color[-1]
    else:
        line_color = ['cornflowerblue', 'lightcoral', 'seagreen']
        random_color = 'black'
    if len(rank_col) > len(line_color):
        raise ValueError("Input models are more than 3! Default color palette available for 3 models.")

    # check label input
    if isinstance(label, str):
        line_label = [label]
        random_label = 'Random'
    elif isinstance(label, list):
        line_label = label
        random_label = 'Random'
    else:
        line_label = rank_col
        random_label = 'Random'

    if title is None:
        title = "Enrichment Curves"

    # plot curve
    plt.figure(figsize=figsize)

    for model, color, label in zip(rank_col, line_color, line_label):
        # sort table by rank in descending order
        data = data.sort_values(by=model, ascending=False)

        # calculate actives and total datasets
        total = np.cumsum(data[true_col])
        total_active = data[true_col].sum()
        total_dataset = np.arange(1, len(data) + 1)

        # convert values to percentage
        total_active_percentage = total / total_active * 100
        total_screened_percentage = total_dataset / len(data) * 100

        # plot curve
        plt.plot(total_screened_percentage, total_active_percentage, label=model, color=color, **kwargs)
        if fill:
            plt.fill_between(total_screened_percentage, total_active_percentage, color=color, alpha=0.1, **kwargs)

    # plot diagonal line
    # slope = 100 / data.shape[0] # to get slope if axes are not in 100%
    slope = 100 / 100
    plt.axline((0, 0), slope=slope, linestyle='--', label=random_label, color=random_color, alpha=0.2, **kwargs)

    # # if converted to whole numbers instead of percentage, ylimit will need to be dynmaically determined
    # ylimit = int(total_active)
    # xlimit = total_active
    plt.ylim([0, 100])
    plt.xlim([0, 100])
    plt.xlabel('% of Molecules')
    plt.ylabel('% of Known Actives')
    plt.title(title)
    plt.legend()
    plt.grid(False)
    plt.show()

    if savefig:
        plt.savefig(savefig, dpi=300)


def enrichment_factor(data: pd.DataFrame = None, rank_col: Union[str, list] = None, true_col: str = None,
                      top_percentage: float = 0.01, verbose: bool = False):
    """
    Generate an enrichment curve plot. This can be used in conjunction with docking results or other methods that
    will rank molecules before final selection.
    :param data: pd.DataFrame
        A DataFrame containing molecules, their rank, and their actual label.
    :param rank_col: Union[str, list]
        Indicate column containing the molecule rank.
    :param true_col: str
        Indicate column containing the true label.
    :param top_percentage: float
        Set the percentage to calculate enrichment factor.
    :param verbose: bool
        Set to give print statements from calculations.
    :return:):
    """
    # convert rank_col input into a list if needed
    if isinstance(rank_col, str):
        rank_col = [rank_col]

    # constrain between 1 and 0
    if not (0 < top_percentage <= 1):
        raise ValueError("top_percentage must be between 0 and 1!")

    enrichment = []
    for model in rank_col:
        # sort table by descending order
        dataset = data.sort_values(by=model, ascending=False).reset_index(drop=True)

        # get total actives and compounds
        total_actives = len(dataset[dataset[true_col] == 1])
        total_compounds = len(dataset)

        # calculate number of compounds in top_percentage
        top_compounds = int(np.ceil(top_percentage * total_compounds))

        # calculate actives in the top_compounds
        top_actives = dataset[true_col].iloc[:top_compounds].sum()

        # calculate enrichment factor
        ef = (top_actives / total_actives) * (total_compounds / top_compounds)
        enrichment.append(ef)

    # add print statements
    if verbose:
        for model, ef in zip(rank_col, enrichment):
            print(f"Enrichment Factor for Top {top_percentage * 100}%:")
            print(f"{model}: {ef}")

    return dict(zip(rank_col, enrichment))


def ConfusionMatrix(
    y_true: np.ndarray | None = None,
    y_pred: np.ndarray | None = None,
    class_names: list[str] | None = None,
    cbar: bool = True,
    cmap: str = "Blues",
) -> Any:
    """Support function to plot a confusion matrix with counts and percentages."""
    cm = confusion_matrix(y_true, y_pred)

    if class_names is None:
        class_names = ["Inactive", "Active"] if cm.shape == (2, 2) else [str(i) for i in range(cm.shape[0])]

    total = np.sum(cm)
    group_counts = [f"{value:0.0f}" for value in cm.flatten()]
    group_percentages = [
        f"{(value / total):.2%}" if total > 0 else "0.00%" for value in cm.flatten()
    ]

    if cm.shape == (2, 2):
        group_names = ["True Negative", "False Positive", "False Negative", "True Positive"]
        annot_labels = np.asarray(
            [f"{v1}\n{v2}\n{v3}" for v1, v2, v3 in zip(group_names, group_counts, group_percentages)]
        ).reshape(2, 2)
    else:
        annot_labels = np.asarray(
            [f"{v1}\n{v2}" for v1, v2 in zip(group_counts, group_percentages)]
        ).reshape(cm.shape)

    # plot matrix
    ax = sns.heatmap(cm, annot=annot_labels, fmt="", cmap=cmap, cbar=cbar)

    # set tick alignment
    ax.set_xticklabels(class_names, rotation=45)
    ax.set_yticklabels(class_names, rotation=360)

    return ax


def ClassificationReport(y_true: np.ndarray, y_pred: np.ndarray, class_names: list = None, support: bool = None,
                         cbar: bool = True, cmap: str = "Blues"):
    """Support function to plot the classification report heatmap"""

    if class_names is None:
        class_names = ['Inactive', 'Active']

    # get report as dicta nd convert to df
    cr_dict = classification_report(y_true, y_pred, output_dict=True, target_names=class_names)
    cr_df = pd.DataFrame(cr_dict).transpose()
    # filter
    cr_df = cr_df.loc[class_names]
    if not support:
        cr_df = cr_df.drop(columns=['support'])

    # # for debugging
    # print(cr_df)

    # custom string annotation
    annot_labels = np.empty_like(cr_df.values, dtype=object)
    for i, row in enumerate(cr_df.index):
        for j, col in enumerate(cr_df.columns):
            val = cr_df.loc[row, col]
            # clean integer string
            if col == 'support':
                annot_labels[i, j] = f"{int(val)}"
            else:
                annot_labels[i, j] = f"{val:.3f}"

                # 2. Create a separate DataFrame for Seaborn to use for shading (The COLORS)
    # shade support column
    if support and 'support' in cr_df.columns:
        # scale column down to use lighter shades of cmap
        max_support = cr_df['support'].max()
        if max_support > 0:
            cr_df['support'] = (cr_df['support'] / max_support) * 0.3
        else:
            cr_df['support'] = 0.0

    # plot heatmap
    ax = sns.heatmap(cr_df, annot=annot_labels, fmt='', cmap=cmap, vmin=0, vmax=1.0, cbar=cbar, linewidths=2,
                     linecolor='white', cbar_kws={'label': 'Score'} if cbar else None)

    # set ticks
    ax.tick_params(axis='both', which='major', labelsize=10)

    return ax

def _is_keras_model(model: Any) -> bool:
    """Support function to check whether ``model`` is a Keras ``Model`` without importing ``keras``."""
    return is_keras_model(model)


def _predict_keras_raw(model: Any, X: Any) -> np.ndarray:
    """Support function to run Keras ``predict()`` on 32-bit inputs and return a NumPy array."""
    return np.asarray(model.predict(as_float32_array(X, allow_int=False)))


def _predict_keras_classes(model: Any, X: Any, cutoff: float = 0.5) -> np.ndarray:
    """Support function to convert Keras probability outputs into discrete integer class labels."""
    preds = _predict_keras_raw(model, X)
    if preds.ndim == 2 and preds.shape[1] > 1:
        return np.argmax(preds, axis=1).astype(int)
    return (preds.ravel() >= cutoff).astype(int)


def _score_column(model: Any, X: Any) -> np.ndarray:
    """
    Support function to get a per-sample score for the positive class, used by ROC/PR plots and AUC. Uses predict_proba
    when available; a plain SVC has no predict_proba, so it falls back to decision_function, which gives an identical
    ranking (and thus identical ROC/PR/AUC).
    :param model: Fitted classifier
    :param X: Features to score
    :return: 1-D array of scores, one per sample
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


if __name__ == "__main__":
    import doctest

    doctest.testmod()
