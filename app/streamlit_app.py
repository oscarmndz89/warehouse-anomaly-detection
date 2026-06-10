"""
Warehouse Anomaly Detection — Streamlit Dashboard
Run from the project root:  streamlit run app/streamlit_app.py
"""

import sys
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import seaborn as sns
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
DATA_DIR = os.path.join(ROOT_DIR, "data")
SRC_DIR  = os.path.join(ROOT_DIR, "src")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from models         import QuantityValueDetector
from explainability import SHAPExplainer

# ── Colour palette (consistent with notebooks) ─────────────────────────────
ANOMALY_RED  = "#e53935"
NORMAL_BLUE  = "#1e88e5"
ACCENT       = "#fb8c00"
GREY         = "#90a4ae"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Warehouse Anomaly Detection",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global chart style ────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.titlesize":   11,
    "axes.titleweight": "bold",
    "axes.labelsize":   9,
    "figure.dpi":       130,
})

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* KPI cards */
[data-testid="metric-container"] {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 14px 18px;
}
[data-testid="metric-container"] [data-testid="stMetricLabel"] {
    font-size: 0.78rem;
    color: #64748b;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.7rem;
    font-weight: 700;
    color: #0f172a;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.78rem;
}
/* Sidebar */
section[data-testid="stSidebar"] {
    background: #f1f5f9;
}
/* Section headers */
h3 { color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 4px; }
/* Table */
[data-testid="stDataFrame"] { border-radius: 8px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  Data loaders  (cached so reloads don't hit disk on every interaction)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Loading shipment data…")
def load_shipments() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "scored_shipments.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    df["order_value"] = (df["unit_value"] * df["quantity_ordered"]).round(2)
    df["recv_ratio"]  = (
        df["quantity_received"] / df["quantity_ordered"].replace(0, np.nan)
    ).fillna(1.0).clip(0, 5).round(4)
    # Unpack pipe-separated anomaly types into a clean display string
    df["anomaly_type_display"] = df["anomaly_type"].fillna("").replace("", "Normal")
    return df


@st.cache_data(show_spinner="Loading reconciliation data…")
def load_recon() -> pd.DataFrame:
    path = os.path.join(DATA_DIR, "scored_reconciliation.csv")
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_resource(show_spinner="Fitting model and computing SHAP values…")
def get_explainer() -> tuple[QuantityValueDetector, SHAPExplainer]:
    """Fit detector + SHAP explainer once; cache for the session."""
    df = load_shipments()
    detector = QuantityValueDetector(contamination=0.13, n_estimators=200)
    detector.fit(df)
    explainer = SHAPExplainer(detector)
    explainer.fit(df)
    return detector, explainer


# ═══════════════════════════════════════════════════════════════════════════════
#  Header
# ═══════════════════════════════════════════════════════════════════════════════

st.title("🏭 Warehouse Anomaly Detection")
st.markdown(
    """
    Real-time monitoring of inbound shipments and financial reconciliation records.
    Anomalies are detected using an **Isolation Forest** (shipment quantities, lead times,
    and unit values), a **seasonal-trend decomposition** of daily volume, and
    **rule-based checks** on PO vs invoiced gaps.
    Use the sidebar to filter by date, carrier, or warehouse, then drill into flagged records below.
    """
)
st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
#  Load data
# ═══════════════════════════════════════════════════════════════════════════════

missing = [
    f for f in ["scored_shipments.csv", "scored_reconciliation.csv"]
    if not os.path.exists(os.path.join(DATA_DIR, f))
]
if missing:
    st.error(
        f"Required data files not found in `data/`: {missing}\n\n"
        "Run `python data/generate_data.py` then execute `notebooks/02_modeling.ipynb` first."
    )
    st.stop()

ship_all  = load_shipments()
recon_all = load_recon()


# ═══════════════════════════════════════════════════════════════════════════════
#  Sidebar — filters
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image(
        "https://img.icons8.com/ios-filled/100/1e88e5/warehouse.png",
        width=48,
    )
    st.header("Filters")

    # Date range
    min_date = ship_all["date"].min().date()
    max_date = ship_all["date"].max().date()
    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        d_start, d_end = pd.Timestamp(min_date), pd.Timestamp(max_date)

    st.markdown("---")

    # Carrier
    all_carriers = sorted(ship_all["carrier"].dropna().unique())
    carriers = st.multiselect(
        "Carrier",
        options=all_carriers,
        default=all_carriers,
        placeholder="All carriers",
    )
    if not carriers:
        carriers = all_carriers

    # Warehouse
    all_wh = sorted(ship_all["origin_warehouse"].dropna().unique())
    warehouses = st.multiselect(
        "Origin warehouse",
        options=all_wh,
        default=all_wh,
        placeholder="All warehouses",
    )
    if not warehouses:
        warehouses = all_wh

    # Anomaly filter
    st.markdown("---")
    show_only_anomalies = st.toggle("Show only flagged records", value=False)

    # Detector choice
    detector_choice = st.radio(
        "Anomaly signal",
        options=["Isolation Forest", "Ensemble (IF + Temporal)", "Either model"],
        index=1,
    )
    pred_col = {
        "Isolation Forest":        "if_pred",
        "Ensemble (IF + Temporal)": "ensemble_pred",
        "Either model":            "ensemble_pred",
    }[detector_choice]

    st.markdown("---")
    st.caption("Warehouse Anomaly Detection · Portfolio Project")


# ═══════════════════════════════════════════════════════════════════════════════
#  Apply filters
# ═══════════════════════════════════════════════════════════════════════════════

mask = (
    (ship_all["date"] >= d_start)
    & (ship_all["date"] <= d_end)
    & (ship_all["carrier"].isin(carriers))
    & (ship_all["origin_warehouse"].isin(warehouses))
)
ship = ship_all[mask].copy()
recon = recon_all[
    (recon_all["date"] >= d_start) & (recon_all["date"] <= d_end)
].copy()

if show_only_anomalies:
    ship = ship[ship[pred_col] == 1]

if ship.empty:
    st.warning("No records match the current filters. Adjust the sidebar selections.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
#  KPI row
# ═══════════════════════════════════════════════════════════════════════════════

total_ship      = len(ship)
n_flagged       = int(ship[pred_col].sum())
anomaly_rate    = n_flagged / total_ship if total_ship else 0
high_risk       = int((ship["if_score_norm"] >= 0.80).sum())
value_at_risk   = ship.loc[ship[pred_col] == 1, "order_value"].sum()
recon_flagged   = int(recon["is_anomaly_pred"].sum())
recon_dollar    = recon.loc[recon["is_anomaly_pred"] == 1, "amount_variance_usd"].sum()

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric(
    "Total shipments",
    f"{total_ship:,}",
    delta=f"{total_ship - len(ship_all):+,} vs full dataset" if mask.sum() < len(ship_all) else None,
)
k2.metric(
    "Flagged shipments",
    f"{n_flagged:,}",
    delta=f"{anomaly_rate:.1%} of total",
    delta_color="inverse",
)
k3.metric(
    "High-risk records",
    f"{high_risk:,}",
    delta="IF score >= 0.80",
    delta_color="off",
)
k4.metric(
    "Est. value at risk (shipments)",
    f"${value_at_risk:,.0f}",
    delta="flagged order value",
    delta_color="inverse",
)
k5.metric(
    "Recon dollar variance",
    f"${recon_dollar:,.0f}",
    delta=f"{recon_flagged:,} recon records flagged",
    delta_color="inverse",
)

st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
#  Section A — Time series: daily anomaly rate
# ═══════════════════════════════════════════════════════════════════════════════

st.subheader("Daily Anomaly Rate")

daily = (
    ship.set_index("date")
    .resample("D")
    .agg(
        total     = (pred_col, "count"),
        flagged   = (pred_col, "sum"),
        avg_score = ("if_score_norm", "mean"),
    )
    .fillna(0)
)
daily["rate"]         = (daily["flagged"] / daily["total"].replace(0, np.nan)).fillna(0)
daily["rate_smooth"]  = daily["rate"].rolling(7, center=True, min_periods=3).mean()

fig_ts, ax_ts = plt.subplots(figsize=(14, 2.8))

ax_ts.fill_between(
    daily.index, daily["rate"] * 100,
    alpha=0.18, color=ANOMALY_RED, linewidth=0,
)
ax_ts.plot(
    daily.index, daily["rate"] * 100,
    color=ANOMALY_RED, linewidth=0.8, alpha=0.5,
)
ax_ts.plot(
    daily.index, daily["rate_smooth"] * 100,
    color=ANOMALY_RED, linewidth=2.2, label="7-day rolling avg",
)
overall_rate = anomaly_rate * 100
ax_ts.axhline(
    overall_rate, color=GREY, linestyle="--", linewidth=1.2,
    label=f"Period mean: {overall_rate:.1f}%",
)

# Shade top-5% spike days
spike_threshold = daily["rate"].quantile(0.95)
spike_days = daily[daily["rate"] >= spike_threshold]
for day in spike_days.index:
    ax_ts.axvspan(day, day + pd.Timedelta("1D"), alpha=0.30, color=ANOMALY_RED, linewidth=0)

ax_ts.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
plt.setp(ax_ts.xaxis.get_majorticklabels(), rotation=20, ha="right", fontsize=8)
ax_ts.set_ylabel("Anomaly rate (%)", fontsize=9)
ax_ts.set_ylim(bottom=0)
ax_ts.legend(fontsize=8, loc="upper right")
ax_ts.set_title(
    f"Daily anomaly rate — {detector_choice}  "
    f"(red shading = top-5% spike days)",
)
fig_ts.tight_layout()
st.pyplot(fig_ts, use_container_width=True)
plt.close(fig_ts)

st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
#  Section B — Flagged records table  |  SHAP importance
# ═══════════════════════════════════════════════════════════════════════════════

col_table, col_shap = st.columns([3, 2], gap="large")

# ── Left: flagged records table ───────────────────────────────────────────────
with col_table:
    st.subheader("Top Flagged Shipments")

    sort_options = {
        "Anomaly score (highest first)": ("if_score_norm", False),
        "Date (newest first)":           ("date",          False),
        "Order value (largest first)":   ("order_value",   False),
        "Lead time (longest first)":     ("lead_time_days",False),
    }
    sort_by = st.selectbox("Sort by", options=list(sort_options.keys()), index=0)
    sort_col, sort_asc = sort_options[sort_by]

    table_df = ship[ship[pred_col] == 1].copy() if not show_only_anomalies else ship.copy()

    if table_df.empty:
        st.info("No flagged records in the current filter window.")
    else:
        table_df = table_df.sort_values(sort_col, ascending=sort_asc).head(100)

        display_cols = {
            "shipment_id":        "Shipment ID",
            "date":               "Date",
            "carrier":            "Carrier",
            "origin_warehouse":   "Warehouse",
            "sku":                "SKU",
            "quantity_ordered":   "Qty Ordered",
            "lead_time_days":     "Lead Time (d)",
            "unit_value":         "Unit Value ($)",
            "order_value":        "Order Value ($)",
            "if_score_norm":      "Risk Score",
            "anomaly_type_display": "Anomaly Type",
        }
        display_df = table_df[list(display_cols.keys())].rename(columns=display_cols)

        st.dataframe(
            display_df.reset_index(drop=True),
            use_container_width=True,
            height=380,
            column_config={
                "Risk Score": st.column_config.ProgressColumn(
                    "Risk Score",
                    help="Normalised Isolation Forest score (1.0 = most anomalous)",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                ),
                "Order Value ($)": st.column_config.NumberColumn(
                    "Order Value ($)", format="$%,.0f"
                ),
                "Unit Value ($)": st.column_config.NumberColumn(
                    "Unit Value ($)", format="$%.2f"
                ),
                "Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
            },
            hide_index=True,
        )
        st.caption(
            f"Showing top {min(100, len(table_df)):,} of "
            f"{len(ship[ship[pred_col]==1]):,} flagged records"
        )

# ── Right: SHAP feature importance ───────────────────────────────────────────
with col_shap:
    st.subheader("Feature Importance (SHAP)")

    with st.spinner("Computing SHAP values…"):
        _, explainer = get_explainer()
        importance_df = explainer.feature_importance_df()

    fig_shap, ax_shap = plt.subplots(figsize=(5, 3.2))

    feat_order = importance_df[::-1]  # ascending for horizontal bar
    colors = [
        ANOMALY_RED if v >= importance_df["mean_abs_shap"].iloc[0] * 0.7 else NORMAL_BLUE
        for v in feat_order["mean_abs_shap"]
    ]
    bars = ax_shap.barh(feat_order["feature"], feat_order["mean_abs_shap"],
                        color=colors, edgecolor="white", height=0.55)

    max_val = importance_df["mean_abs_shap"].max()
    for bar in bars:
        ax_shap.text(
            bar.get_width() + max_val * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.4f}",
            va="center", fontsize=8.5,
        )

    ax_shap.set_xlabel("Mean |SHAP value|", fontsize=9)
    ax_shap.set_title("Isolation Forest — Global Feature Importance")
    ax_shap.set_xlim(0, max_val * 1.35)
    ax_shap.tick_params(axis="y", labelsize=9)
    fig_shap.tight_layout()
    st.pyplot(fig_shap, use_container_width=True)
    plt.close(fig_shap)

    st.caption(
        "Mean absolute SHAP value across all shipment records. "
        "Higher = more influential in determining the anomaly score."
    )

    # Feature importance mini-table
    with st.expander("View importance values"):
        st.dataframe(
            importance_df.rename(columns={
                "feature":       "Feature",
                "mean_abs_shap": "Mean |SHAP|",
            }).style.format({"Mean |SHAP|": "{:.5f}"}),
            hide_index=True,
            use_container_width=True,
        )

st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
#  Section C — Scatter: quantity vs unit value
# ═══════════════════════════════════════════════════════════════════════════════

col_scatter, col_recon = st.columns([3, 2], gap="large")

with col_scatter:
    st.subheader("Quantity vs Unit Value")

    # Clip for display (anomaly spikes would crush the axis otherwise)
    p99_qty = ship["quantity_ordered"].quantile(0.99)
    p99_val = ship["unit_value"].quantile(0.99)
    scatter_df = ship.copy()
    scatter_df["qty_clipped"] = scatter_df["quantity_ordered"].clip(upper=p99_qty * 1.05)
    scatter_df["val_clipped"] = scatter_df["unit_value"].clip(upper=p99_val * 1.05)

    normal = scatter_df[scatter_df[pred_col] == 0]
    flagged = scatter_df[scatter_df[pred_col] == 1]

    fig_sc, ax_sc = plt.subplots(figsize=(8, 4.5))

    ax_sc.scatter(
        normal["qty_clipped"], normal["val_clipped"],
        c=NORMAL_BLUE, alpha=0.25, s=12, linewidths=0,
        label=f"Normal ({len(normal):,})",
        rasterized=True,
    )
    sc = ax_sc.scatter(
        flagged["qty_clipped"], flagged["val_clipped"],
        c=flagged["if_score_norm"], cmap="Reds",
        vmin=0.3, vmax=1.0,
        alpha=0.75, s=28, linewidths=0.3, edgecolors="darkred",
        label=f"Flagged ({len(flagged):,})",
        rasterized=True,
    )
    cbar = fig_sc.colorbar(sc, ax=ax_sc, pad=0.01)
    cbar.set_label("Risk score", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax_sc.set_xlabel("Quantity Ordered (clipped at 99th pct)", fontsize=9)
    ax_sc.set_ylabel("Unit Value USD (clipped at 99th pct)", fontsize=9)
    ax_sc.set_title(
        f"Quantity vs Unit Value — {detector_choice}\n"
        f"(flagged records coloured by risk score; values beyond 99th pct clipped)"
    )
    ax_sc.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax_sc.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax_sc.legend(fontsize=8, markerscale=1.8)

    fig_sc.tight_layout()
    st.pyplot(fig_sc, use_container_width=True)
    plt.close(fig_sc)

    st.caption(
        "Each point is one shipment. Normal records (blue) cluster tightly. "
        "Anomalies (red gradient) push into high-quantity or unusual value regions."
    )


# ── Reconciliation anomaly breakdown ─────────────────────────────────────────
with col_recon:
    st.subheader("Reconciliation Anomalies")

    rule_map = {
        "flag_ghost_invoice": ("Ghost Invoice",   ANOMALY_RED),
        "flag_overbilling":   ("Overbilling",     "#e53935cc"),
        "flag_qty_gap":       ("Qty Gap > 10%",   ACCENT),
        "flag_amt_gap":       ("Amt Gap > 3sigma", NORMAL_BLUE),
    }

    counts   = {label: int(recon[col].sum()) for col, (label, _) in rule_map.items()}
    tp_rates = {
        label: (
            recon.loc[recon[col] == 1, "is_anomaly"].mean()
            if recon[col].sum() > 0 else 0.0
        )
        for col, (label, _) in rule_map.items()
    }

    fig_rc, axes_rc = plt.subplots(2, 1, figsize=(5, 4.2))

    # Rule counts bar
    labels  = list(counts.keys())
    values  = list(counts.values())
    c_list  = [c for _, (_, c) in rule_map.items()]
    bars_rc = axes_rc[0].barh(labels[::-1], values[::-1], color=c_list[::-1],
                              edgecolor="white", height=0.5)
    for bar in bars_rc:
        axes_rc[0].text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            str(int(bar.get_width())), va="center", fontsize=9,
        )
    axes_rc[0].set_xlabel("Records flagged", fontsize=8)
    axes_rc[0].set_title("Rule Firing Counts")
    axes_rc[0].set_xlim(0, max(values) * 1.3 if values else 1)

    # Precision per rule
    prec_vals = list(tp_rates.values())
    bars_pr = axes_rc[1].barh(
        labels[::-1],
        [tp_rates[l] * 100 for l in reversed(labels)],
        color=[c[:7] + "bb" for c in reversed(c_list)],
        edgecolor="white", height=0.5,
    )
    for bar in bars_pr:
        axes_rc[1].text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():.1f}%", va="center", fontsize=9,
        )
    axes_rc[1].set_xlabel("Precision (%)", fontsize=8)
    axes_rc[1].set_title("Rule Precision (true anomaly rate)")
    axes_rc[1].set_xlim(0, 115)

    fig_rc.tight_layout(h_pad=1.4)
    st.pyplot(fig_rc, use_container_width=True)
    plt.close(fig_rc)

    # Mini summary table
    recon_summary = pd.DataFrame({
        "Rule":      labels,
        "Flagged":   values,
        "Precision": [f"{tp_rates[l]:.1%}" for l in labels],
    })
    st.dataframe(recon_summary, hide_index=True, use_container_width=True)

    st.caption(
        f"Reconciliation window: {d_start.date()} to {d_end.date()}. "
        f"Total flagged: {recon_flagged:,} of {len(recon):,} records."
    )

st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
#  Section D — Anomaly breakdown by carrier & warehouse
# ═══════════════════════════════════════════════════════════════════════════════

st.subheader("Anomaly Rate by Carrier and Warehouse")

col_c, col_w = st.columns(2, gap="large")


def rate_bar(df, group_col, pred_col, title, ax, color):
    grp = df.groupby(group_col)[pred_col].agg(["sum", "count"])
    grp["rate"] = grp["sum"] / grp["count"] * 100
    grp = grp.sort_values("rate", ascending=True)

    mean_rate = grp["rate"].mean()
    bar_colors = [
        ANOMALY_RED if r >= mean_rate * 1.3 else color
        for r in grp["rate"]
    ]
    ax.barh(grp.index, grp["rate"], color=bar_colors, edgecolor="white", height=0.55)
    ax.axvline(mean_rate, color=GREY, linestyle="--", linewidth=1.2,
               label=f"Mean {mean_rate:.1f}%")
    for i, (idx, row) in enumerate(grp.iterrows()):
        ax.text(
            row["rate"] + 0.2, i,
            f"{row['rate']:.1f}%  (n={int(row['count']):,})",
            va="center", fontsize=8,
        )
    ax.set_xlabel("Anomaly rate (%)", fontsize=9)
    ax.set_title(title)
    ax.set_xlim(0, grp["rate"].max() * 1.55 if grp["rate"].max() > 0 else 5)
    ax.legend(fontsize=8)


with col_c:
    fig_c, ax_c = plt.subplots(figsize=(6, 3.5))
    rate_bar(ship, "carrier", pred_col, f"By Carrier — {detector_choice}", ax_c, NORMAL_BLUE)
    fig_c.tight_layout()
    st.pyplot(fig_c, use_container_width=True)
    plt.close(fig_c)

with col_w:
    fig_w, ax_w = plt.subplots(figsize=(6, 3.5))
    rate_bar(ship, "origin_warehouse", pred_col, f"By Warehouse — {detector_choice}", ax_w, ACCENT)
    fig_w.tight_layout()
    st.pyplot(fig_w, use_container_width=True)
    plt.close(fig_w)

st.divider()


# ═══════════════════════════════════════════════════════════════════════════════
#  Footer
# ═══════════════════════════════════════════════════════════════════════════════

st.caption(
    "Warehouse Anomaly Detection · Portfolio project · "
    "Models: Isolation Forest (sklearn) + STL decomposition (statsmodels) + rule-based reconciliation · "
    "Explainability: SHAP TreeExplainer"
)
