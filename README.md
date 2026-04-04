# Warehouse Anomaly Detection

**Automated detection of financial and operational anomalies in multi-site warehouse data — built as a full-stack data science portfolio project.**

---

## Business Case

Warehouse operations generate thousands of transactions every day — purchase orders, inbound shipments, inventory movements, and supplier invoices — and the vast majority are routine. But a small fraction are not: quantity spikes that suggest bulk fraud or data-entry errors, lead times that point to carrier failures or customs holds, and invoice-versus-received mismatches that expose overbilling or ghost shipments. In a network of five warehouses processing 2,000 shipments per month, even a 5% anomaly rate translates to hundreds of records that need review — far more than any operations team can manually audit. This project delivers an automated three-layer detection pipeline that scores every record in real time, surfaces the highest-risk transactions to analysts first, and explains *why* each record was flagged in plain language — turning a reactive audit process into a proactive financial control.

---

## Project Architecture

```
warehouse-anomaly-detection/
│
├── data/
│   ├── generate_data.py          # Synthetic dataset generator (Faker + NumPy)
│   ├── shipments.csv             # 2,000 inbound shipment records (2023–2024)
│   ├── inventory.csv             # 500 daily stock movement records
│   ├── reconciliation.csv        # 2,000 PO vs received vs invoiced records
│   ├── scored_shipments.csv      # shipments + IF score, temporal flag, ensemble pred
│   └── scored_reconciliation.csv # reconciliation + rule flags + severity score
│
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis (30 cells, 8 chart panels)
│   └── 02_modeling.ipynb         # Model training, evaluation, SHAP explainability
│
├── src/
│   ├── models.py                 # QuantityValueDetector, TemporalDetector,
│   │                             #   ReconciliationDetector
│   └── explainability.py         # SHAPExplainer — waterfall, summary, importance
│
├── app/
│   └── streamlit_app.py          # Interactive dashboard (filters, KPIs, charts)
│
├── docs/
│   └── project_brief.md          # One-page executive summary
│
└── requirements.txt              # Pinned Python dependencies
```

**Data flow:**

```
generate_data.py
      │
      ▼
shipments.csv ──────────────────────────────────────────────┐
reconciliation.csv ─────────────────────────────────────────┤
inventory.csv                                               │
      │                                                     │
      ▼                                                     ▼
01_eda.ipynb                                       02_modeling.ipynb
(exploratory analysis,                   (trains 3 detectors, evaluates
 distributions, anomaly rates)            vs. ground truth, writes SHAP,
                                          saves scored CSVs)
                                                            │
                                                            ▼
                                          scored_shipments.csv
                                          scored_reconciliation.csv
                                                            │
                                                            ▼
                                                 streamlit_app.py
                                               (live dashboard: KPIs,
                                                filters, SHAP chart,
                                                flagged record table)
```

---

## Detection Layers

| Layer | Algorithm | Anomaly types caught | Granularity |
|---|---|---|---|
| **QuantityValueDetector** | Isolation Forest (200 trees) | Quantity spikes, lead-time outliers, receiving shortages | Per shipment record |
| **TemporalDetector** | STL decomposition (weekly seasonality) | Days with abnormal total volume — systemic manipulation across many records | Per day |
| **ReconciliationDetector** | Layered rules + fitted sigma threshold | Ghost invoices, overbilling, PO quantity gaps, statistically unusual dollar variances | Per invoice record |
| **Ensemble** | IF OR Temporal (logical union) | Broadest coverage; maximises recall for analyst review queues | Per shipment record |
| **SHAP Explainability** | TreeExplainer (per-record attribution) | N/A — explains *why* each flagged shipment was scored anomalous | Per record |

---

## Results

Evaluated against injected ground-truth labels on a held-out synthetic dataset (2,000 shipments, 2,000 reconciliation records, 2-year date range).

### Shipment detectors

| Detector | Precision | Recall | F1 | Notes |
|---|---|---|---|---|
| Isolation Forest | **0.923** | **0.899** | **0.911** | Best single-model balance; ROC-AUC = 0.996 |
| Ensemble (IF + Temporal) | 0.592 | 0.914 | 0.719 | Higher recall at cost of precision — good for catch-all queues |
| Temporal (STL) | 0.158 | 0.105 | 0.126 | Day-level signal only; indirect lift metric more relevant |

### Reconciliation detector

| Detector | Precision | Recall | F1 | Notes |
|---|---|---|---|---|
| Rule-based (4 rules) | **0.965** | **0.994** | **0.979** | Ghost invoice and overbilling rules fire with near-perfect precision |

> **Note:** The Temporal detector's low record-level F1 is expected — it is not designed to label individual records but to flag high-risk *days*. On flagged days, the record-level anomaly rate is meaningfully elevated versus unflagged days (see `02_modeling.ipynb` Section 2 for the lift analysis).

---

## Setup and Run

**Requirements:** Python 3.10+, Git

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd warehouse-anomaly-detection

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the synthetic dataset
python data/generate_data.py
# Prints a summary: 2,000 shipments, 500 inventory, 2,000 reconciliation records

# 5. Run the EDA notebook (optional — outputs already committed)
jupyter notebook notebooks/01_eda.ipynb

# 6. Run the modeling notebook to generate scored CSVs
jupyter notebook notebooks/02_modeling.ipynb
# Or execute headlessly:
jupyter nbconvert --to notebook --execute --inplace notebooks/02_modeling.ipynb

# 7. Launch the dashboard
streamlit run app/streamlit_app.py
# Opens at http://localhost:8501
```

---

## What I Would Do Next in Production

- **Replace synthetic data with a WMS integration.** The `generate_data.py` schema mirrors SAP EWM and Manhattan Associates WMS export formats. In production, the three source tables would be populated via scheduled ETL jobs pulling from the warehouse management system and ERP (typically via SFTP or REST API), with the scored CSVs refreshed on a nightly or intraday cadence.

- **Retrain detectors on rolling windows.** The Isolation Forest is currently trained once on the full dataset. In production it would retrain weekly on a 90-day rolling window so the model adapts to genuine shifts in order patterns (e.g., seasonal volume changes, new product lines) without flagging them as anomalies. Concept drift would be monitored by tracking the daily anomaly rate against a control limit chart.

- **Add a feedback loop from analyst decisions.** Each time an analyst marks a flagged record as a true positive or false positive in the dashboard, that label feeds back into a semi-supervised retraining pipeline. Over time this shifts the model toward the specific fraud patterns present in *this* warehouse network rather than the generic anomaly definition used at initial training.

- **Integrate with the ticketing and finance systems.** High-severity flags (ghost invoices, IF score > 0.90) would automatically open a ticket in the procurement team's workflow tool (ServiceNow, Jira) and place the associated invoice on payment hold in the ERP, creating a closed-loop control rather than a passive reporting dashboard.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data generation | Python, Faker, NumPy |
| Data manipulation | pandas |
| Machine learning | scikit-learn (Isolation Forest), statsmodels (STL) |
| Explainability | SHAP (TreeExplainer) |
| Visualisation | matplotlib, seaborn |
| Dashboard | Streamlit |
| Notebooks | Jupyter |

---

## Repository structure at a glance

```
4 Python source files   ~1,100 lines of application code
2 Jupyter notebooks     47 executed cells, 0 errors
1 Streamlit dashboard   ~350 lines, 6 chart panels, 5 KPIs
3 CSV datasets          4,500 records across 3 tables
```

---

*Built as a data science portfolio project demonstrating end-to-end anomaly detection: synthetic data generation, EDA, multi-algorithm modelling, SHAP explainability, and an interactive operational dashboard.*
