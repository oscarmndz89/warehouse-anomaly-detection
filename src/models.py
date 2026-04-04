"""
Warehouse anomaly detection models.

Three detectors, each targeting a different data layer:

    QuantityValueDetector   -- Isolation Forest on shipment-level features
    TemporalDetector        -- STL decomposition on daily shipment volume
    ReconciliationDetector  -- Rule + statistical thresholds on PO/received/invoiced gaps
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import STL


# ── QuantityValueDetector ──────────────────────────────────────────────────────


class QuantityValueDetector:
    """
    Isolation Forest trained on five shipment-level features.

    Features
    --------
    quantity_ordered    : raw order size
    quantity_received   : actual received units
    unit_value          : per-unit cost
    lead_time_days      : transit time
    recv_ratio          : quantity_received / quantity_ordered  (derived)

    The scaler is fit on training data and applied consistently at predict time,
    so the model can be trained once and scored against new batches.
    """

    FEATURES: list[str] = [
        "quantity_ordered",
        "quantity_received",
        "unit_value",
        "lead_time_days",
        "recv_ratio",
    ]

    def __init__(
        self,
        contamination: float = 0.13,
        n_estimators: int = 200,
        random_state: int = 42,
    ) -> None:
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.scaler = StandardScaler()
        self.feature_names: list[str] = self.FEATURES
        self._fitted = False

    # ── Internal helpers ───────────────────────────────────────────────────

    def _build_features(self, df: pd.DataFrame) -> np.ndarray:
        df = df.copy()
        df["recv_ratio"] = (
            df["quantity_received"]
            / df["quantity_ordered"].replace(0, np.nan)
        ).fillna(1.0).clip(0, 5)
        return df[self.FEATURES].to_numpy(dtype=float)

    # ── Public API ─────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "QuantityValueDetector":
        X = self._build_features(df)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self._fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return 1 for anomaly, 0 for normal."""
        X_scaled = self.scaler.transform(self._build_features(df))
        raw = self.model.predict(X_scaled)           # sklearn: -1 = anomaly, 1 = normal
        return (raw == -1).astype(int)

    def score_samples(self, df: pd.DataFrame) -> np.ndarray:
        """
        Return raw Isolation Forest scores.
        Lower (more negative) means more anomalous.
        """
        X_scaled = self.scaler.transform(self._build_features(df))
        return self.model.score_samples(X_scaled)

    def anomaly_scores_normalised(self, df: pd.DataFrame) -> np.ndarray:
        """
        Return scores mapped to [0, 1] where 1 = most anomalous.
        Useful for ranking and visualisation.
        """
        raw = self.score_samples(df)
        lo, hi = raw.min(), raw.max()
        if hi == lo:
            return np.zeros(len(raw))
        return 1.0 - (raw - lo) / (hi - lo)

    def fit_predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).predict(df)

    def get_scaled_feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Return the scaled feature matrix — consumed by SHAPExplainer."""
        return self.scaler.transform(self._build_features(df))


# ── TemporalDetector ───────────────────────────────────────────────────────────


class TemporalDetector:
    """
    STL (Seasonal-Trend decomposition using LOESS) applied to daily shipment volume.

    After decomposition, residuals that exceed `threshold_sigma` standard
    deviations from their mean are flagged as anomalous days.  The fit step
    estimates residual statistics from the training series; predict can be
    called on a new (or the same) series.

    Parameters
    ----------
    period          : seasonal period in days (default 7 = weekly)
    threshold_sigma : how many sigma beyond mean residual to flag
    robust          : use robust LOESS fitting (recommended for noisy warehouse data)
    """

    def __init__(
        self,
        period: int = 7,
        threshold_sigma: float = 2.5,
        robust: bool = True,
    ) -> None:
        self.period = period
        self.threshold_sigma = threshold_sigma
        self.robust = robust
        self._resid_mean: float | None = None
        self._resid_std: float | None = None

    # ── Internal helpers ───────────────────────────────────────────────────

    @staticmethod
    def _daily_volume(df: pd.DataFrame) -> pd.Series:
        return (
            df.set_index("date")
            .resample("D")["shipment_id"]
            .count()
            .asfreq("D", fill_value=0)
            .rename("daily_volume")
        )

    def _decompose(self, series: pd.Series) -> STL:
        return STL(series, period=self.period, robust=self.robust).fit()

    # ── Public API ─────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "TemporalDetector":
        """Fit residual statistics from the training series."""
        series = self._daily_volume(df)
        result = self._decompose(series)
        self._resid_mean = float(result.resid.mean())
        self._resid_std = float(result.resid.std())
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns a day-level DataFrame with decomposition components and predictions.

        Columns
        -------
        daily_volume, trend, seasonal, residual,
        residual_zscore, is_anomaly_pred
        """
        if self._resid_std is None:
            raise RuntimeError("Call fit() before predict().")

        series = self._daily_volume(df)
        result = self._decompose(series)

        z = (result.resid - self._resid_mean) / max(self._resid_std, 1e-9)

        return pd.DataFrame(
            {
                "daily_volume": series.values,
                "trend": result.trend,
                "seasonal": result.seasonal,
                "residual": result.resid,
                "residual_zscore": z,
                "is_anomaly_pred": (np.abs(z) > self.threshold_sigma).astype(int),
            },
            index=series.index,
        )

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).predict(df)


# ── ReconciliationDetector ────────────────────────────────────────────────────


class ReconciliationDetector:
    """
    Layered rule + statistical detector for financial reconciliation anomalies.

    Three named rules map directly to fraud/error archetypes:

        ghost_invoice     : received_quantity == 0 but invoiced_quantity > 0
        overbilling       : invoiced_quantity > po_quantity * overbilling_ratio
        large_qty_gap     : |qty_variance_pct| exceeds threshold
        large_amt_gap     : amount_variance_usd exceeds a fitted sigma boundary

    fit() estimates the amount-variance threshold from records that pass all
    other rules (i.e., from the apparent-normal population).  This makes the
    detector adaptive: a warehouse with naturally large invoices will have a
    higher threshold than one with small invoices.

    Parameters
    ----------
    qty_variance_threshold  : pct gap that triggers large_qty_gap rule
    overbilling_ratio       : invoiced / PO ratio above which overbilling fires
    sigma_multiplier        : how many sigma above normal-population mean to set
                              the amount-variance threshold
    """

    def __init__(
        self,
        qty_variance_threshold: float = 10.0,
        overbilling_ratio: float = 1.10,
        sigma_multiplier: float = 3.0,
    ) -> None:
        self.qty_variance_threshold = qty_variance_threshold
        self.overbilling_ratio = overbilling_ratio
        self.sigma_multiplier = sigma_multiplier
        self._amt_threshold: float | None = None
        self._amt_mean: float | None = None
        self._amt_std: float | None = None

    # ── Internal helpers ───────────────────────────────────────────────────

    @staticmethod
    def _safe_qty_var(df: pd.DataFrame) -> pd.Series:
        """Replace inf (divide-by-zero on zero received) with a large sentinel."""
        return (
            df["qty_variance_pct"]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(999.0)
            .abs()
        )

    # ── Public API ─────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "ReconciliationDetector":
        """Estimate amount-variance threshold from the apparent-normal subset."""
        safe_var = self._safe_qty_var(df)
        normal_mask = (
            (df["received_quantity"] > 0)
            & (safe_var < self.qty_variance_threshold)
            & (df["invoiced_quantity"] <= df["po_quantity"] * self.overbilling_ratio)
        )
        normal_amt = df.loc[normal_mask, "amount_variance_usd"]
        self._amt_mean = float(normal_amt.mean())
        self._amt_std = float(normal_amt.std())
        self._amt_threshold = self._amt_mean + self.sigma_multiplier * self._amt_std
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns the input DataFrame with appended columns:

            flag_ghost_invoice, flag_overbilling,
            flag_qty_gap, flag_amt_gap,
            anomaly_score, is_anomaly_pred
        """
        if self._amt_threshold is None:
            raise RuntimeError("Call fit() before predict().")

        df = df.copy()
        safe_var = self._safe_qty_var(df)

        ghost     = (df["received_quantity"] == 0) & (df["invoiced_quantity"] > 0)
        overbill  = df["invoiced_quantity"] > df["po_quantity"] * self.overbilling_ratio
        qty_gap   = safe_var > self.qty_variance_threshold
        amt_gap   = df["amount_variance_usd"] > self._amt_threshold

        df["flag_ghost_invoice"] = ghost.astype(int)
        df["flag_overbilling"]   = overbill.astype(int)
        df["flag_qty_gap"]       = qty_gap.astype(int)
        df["flag_amt_gap"]       = amt_gap.astype(int)

        # Weighted severity score (ghost = most severe)
        df["anomaly_score"]    = ghost * 3 + overbill * 2 + qty_gap * 1 + amt_gap * 1
        df["is_anomaly_pred"]  = (ghost | overbill | qty_gap | amt_gap).astype(int)

        return df

    def fit_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).predict(df)

    @property
    def thresholds(self) -> dict:
        return {
            "qty_variance_threshold_pct": self.qty_variance_threshold,
            "overbilling_ratio":          self.overbilling_ratio,
            "amount_variance_threshold":  round(self._amt_threshold or 0, 2),
            "amount_variance_mean":       round(self._amt_mean or 0, 2),
            "amount_variance_std":        round(self._amt_std or 0, 2),
        }
