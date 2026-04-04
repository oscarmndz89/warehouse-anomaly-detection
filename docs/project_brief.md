# Warehouse Anomaly Detection — Project Brief

**Candidate project demonstrating end-to-end data science delivery**

---

## The Problem

Warehouse and procurement teams process thousands of transactions daily. Manual audit processes catch a fraction of discrepancies before payment; the remainder surface during costly quarterly reconciliations, if at all. Industry estimates place procurement fraud and error losses at 1–3% of annual spend — a single overlooked ghost invoice in a high-value category can represent tens of thousands of dollars.

The challenge is not a lack of data. Every warehouse management system generates a complete audit trail. The challenge is signal-to-noise: fewer than 15% of records are anomalous, and they look like normal transactions until compared against a statistical baseline of what normal actually looks like.

## The Solution

A three-layer automated detection pipeline that scores every shipment and invoice record, ranks them by financial risk, and explains each flag in plain language — so analysts spend their time on the highest-priority cases rather than manually reviewing thousands of clean transactions.

**Layer 1 — Machine learning (Isolation Forest):** Identifies shipment records that are statistically unusual across quantity, unit value, and delivery time simultaneously. Achieves F1 = 0.91 on labelled test data.

**Layer 2 — Time-series (STL decomposition):** Flags calendar days with abnormal aggregate shipment volume — a signal of systemic manipulation that individual-record checks miss.

**Layer 3 — Financial rules:** Catches high-precision fraud patterns — invoices with no corresponding delivery, invoiced quantities exceeding the purchase order — with F1 = 0.98.

Results are surfaced through a Streamlit dashboard with date/carrier/warehouse filtering, a live KPI row showing estimated financial exposure, a sortable risk-ranked flagged-records table, and SHAP feature attribution explaining each flag in operational terms.

## Key Results (Synthetic Dataset — 4,000 records, 2-year horizon)

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| Isolation Forest (shipments) | 0.923 | 0.899 | 0.911 |
| Reconciliation rules | 0.965 | 0.994 | 0.979 |
| Ensemble (broadest coverage) | 0.592 | 0.914 | 0.719 |

412 high-risk records identified: **$82.9M in order value at risk** and **$8.8M in invoice dollar variance**.

## What This Demonstrates

End-to-end delivery from business problem to operational tool: realistic data generation with ground-truth labels, modular detection classes, rigorous precision/recall evaluation, SHAP explainability, and a dashboard built for non-technical users — reflecting how this work would be delivered inside a supply chain or finance team.

---

*Source code, executed notebooks, and setup instructions: see README.md*
