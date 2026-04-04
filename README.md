# Warehouse Anomaly Detection

A data science portfolio project for detecting anomalies in warehouse operations using unsupervised and semi-supervised machine learning techniques.

## Project Overview

This project simulates a realistic warehouse operations dataset and applies multiple anomaly detection algorithms to identify irregular patterns such as:

- Inventory shrinkage / theft
- Unusual order volumes or pick rates
- Equipment or process failures
- Supplier delivery anomalies
- Temperature/humidity excursions in cold-chain storage

## Folder Structure

```
warehouse-anomaly-detection/
├── data/               # Raw and processed datasets (generated via Faker)
├── notebooks/          # Exploratory data analysis and modeling notebooks
├── src/                # Source modules: data generation, features, models
├── app/                # Streamlit dashboard for interactive anomaly exploration
├── docs/               # Project documentation and findings
├── requirements.txt    # Python dependencies
└── README.md
```

## Techniques Used

| Method | Type | Use Case |
|---|---|---|
| Isolation Forest | Unsupervised | General-purpose outlier detection |
| Local Outlier Factor | Unsupervised | Density-based anomalies |
| One-Class SVM | Semi-supervised | Known-normal baseline |
| SHAP | Explainability | Feature attribution for flagged events |
| STL Decomposition | Statistical | Time-series seasonality + residual anomalies |

## Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic data
python src/generate_data.py

# 4. Launch the Streamlit dashboard
streamlit run app/dashboard.py

# 5. Open notebooks for EDA and modeling
jupyter notebook notebooks/
```

## Dataset

Synthetic warehouse data is generated using [Faker](https://faker.readthedocs.io/) and NumPy with injected anomalies at known locations, enabling precision/recall evaluation.

Key features: `timestamp`, `warehouse_id`, `zone`, `sku`, `units_picked`, `units_received`, `units_expected`, `temperature_c`, `humidity_pct`, `order_cycle_time_min`, `worker_id`, `shift`, `equipment_id`, `error_flag`.

## Results

> Results and visualizations will be added as notebooks and the dashboard are developed.

## License

MIT
