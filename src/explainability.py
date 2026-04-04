"""
SHAP-based explainability for the Isolation Forest detector.

SHAPExplainer wraps shap.TreeExplainer and adds convenience methods
for summary plots, per-record waterfall charts, and ranked feature-
importance tables — all shaped for use in a Jupyter notebook or a
Streamlit dashboard.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


class SHAPExplainer:
    """
    Computes and visualises SHAP values for a fitted QuantityValueDetector.

    Usage
    -----
        explainer = SHAPExplainer(detector)
        explainer.fit(shipments_df)
        explainer.summary_plot()
        explainer.waterfall_plot(idx=0)
        importance = explainer.feature_importance_df()

    Notes
    -----
    - shap.TreeExplainer is used because Isolation Forest is a tree ensemble.
      expected_value is a 1-element array in SHAP >= 0.40; we index [0] where
      a scalar is needed.
    - All SHAP values are computed on the *scaled* feature matrix so that the
      magnitudes are comparable across features with different units.
    - check_additivity=False suppresses the TreeExplainer additivity warning
      that fires for IF models (their output is not a simple sum of SHAPs).
    """

    def __init__(self, detector) -> None:
        """
        Parameters
        ----------
        detector : QuantityValueDetector
            A fitted detector instance (fit() must have been called).
        """
        self.detector = detector
        self._explainer: shap.TreeExplainer | None = None
        self._shap_values: np.ndarray | None = None
        self._X_scaled: np.ndarray | None = None

    # ── Fit ────────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "SHAPExplainer":
        """
        Build the TreeExplainer and compute SHAP values for every row in df.

        Parameters
        ----------
        df : pd.DataFrame
            The same DataFrame (or a representative sample) used to train the
            detector.  Typically the full shipments table.

        Returns
        -------
        self
        """
        self._X_scaled = self.detector.get_scaled_feature_matrix(df)
        self._explainer = shap.TreeExplainer(self.detector.model)
        self._shap_values = self._explainer.shap_values(
            self._X_scaled, check_additivity=False
        )
        return self

    # ── Accessors ──────────────────────────────────────────────────────────

    @property
    def shap_values(self) -> np.ndarray:
        self._check_fitted()
        return self._shap_values

    @property
    def expected_value(self) -> float:
        self._check_fitted()
        ev = self._explainer.expected_value
        return float(ev[0]) if hasattr(ev, "__len__") else float(ev)

    def _check_fitted(self) -> None:
        if self._shap_values is None:
            raise RuntimeError("Call fit() before accessing SHAP values.")

    # ── Plots ──────────────────────────────────────────────────────────────

    def summary_plot(
        self,
        max_display: int = 10,
        plot_type: str = "dot",
        show: bool = True,
        ax: plt.Axes | None = None,
    ) -> None:
        """
        Beeswarm (dot) or bar summary of global SHAP feature importance.

        Parameters
        ----------
        max_display : maximum number of features to show
        plot_type   : "dot" (beeswarm) or "bar" (mean |SHAP|)
        show        : whether to call plt.show()
        ax          : unused for shap summary_plot (shap controls its own figure)
        """
        self._check_fitted()
        shap.summary_plot(
            self._shap_values,
            self._X_scaled,
            feature_names=self.detector.feature_names,
            max_display=max_display,
            plot_type=plot_type,
            show=show,
        )

    def waterfall_plot(self, idx: int, show: bool = True) -> None:
        """
        Single-record SHAP waterfall chart — shows how each feature
        pushed the anomaly score above or below the baseline.

        Parameters
        ----------
        idx  : integer position (row index) in the fitted DataFrame
        show : whether to call plt.show()
        """
        self._check_fitted()
        explanation = shap.Explanation(
            values=self._shap_values[idx],
            base_values=self.expected_value,
            data=self._X_scaled[idx],
            feature_names=self.detector.feature_names,
        )
        shap.waterfall_plot(explanation, show=show)

    def bar_importance_plot(
        self,
        ax: plt.Axes | None = None,
        color: str = "#1e88e5",
        show: bool = True,
    ) -> None:
        """
        Horizontal bar chart of mean |SHAP| per feature — integrates cleanly
        into a multi-panel matplotlib figure unlike shap.summary_plot.

        Parameters
        ----------
        ax    : matplotlib Axes to draw on; creates a new figure if None
        color : bar colour
        show  : whether to call plt.show()
        """
        self._check_fitted()
        importance = self.feature_importance_df()

        own_fig = ax is None
        if own_fig:
            fig, ax = plt.subplots(figsize=(7, 4))

        bars = ax.barh(
            importance["feature"][::-1],
            importance["mean_abs_shap"][::-1],
            color=color,
            edgecolor="white",
        )
        for bar in bars:
            ax.text(
                bar.get_width() + importance["mean_abs_shap"].max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.4f}",
                va="center",
                fontsize=9,
            )
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title("Feature Importance (Isolation Forest via SHAP)", fontweight="bold")
        ax.set_xlim(0, importance["mean_abs_shap"].max() * 1.25)

        if own_fig and show:
            plt.tight_layout()
            plt.show()

    # ── Tabular outputs ────────────────────────────────────────────────────

    def feature_importance_df(self) -> pd.DataFrame:
        """
        Mean absolute SHAP values ranked from most to least important.

        Returns
        -------
        pd.DataFrame with columns: feature, mean_abs_shap
        """
        self._check_fitted()
        mean_abs = np.abs(self._shap_values).mean(axis=0)
        return (
            pd.DataFrame(
                {"feature": self.detector.feature_names, "mean_abs_shap": mean_abs}
            )
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )

    def top_anomaly_explanations(
        self, df: pd.DataFrame, n: int = 5
    ) -> pd.DataFrame:
        """
        The n records with the lowest (most anomalous) Isolation Forest scores,
        annotated with their per-feature SHAP values.

        Returns
        -------
        pd.DataFrame : original columns + shap_<feature> columns + anomaly_score
        """
        self._check_fitted()
        raw_scores = self.detector.score_samples(df)
        top_idx = np.argsort(raw_scores)[:n]

        shap_cols = pd.DataFrame(
            self._shap_values[top_idx],
            columns=[f"shap_{f}" for f in self.detector.feature_names],
        )
        shap_cols["if_score"] = raw_scores[top_idx]

        return pd.concat(
            [df.iloc[top_idx].reset_index(drop=True), shap_cols.reset_index(drop=True)],
            axis=1,
        )
