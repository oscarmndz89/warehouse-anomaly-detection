"""
Warehouse Anomaly Detection — Synthetic Data Generator
Generates three linked tables: shipments, inventory, reconciliation.
Anomalies are injected into ~5% of records and tracked for evaluation.
"""

import numpy as np
import pandas as pd
from faker import Faker
from datetime import date, timedelta
import random
import os

fake = Faker()
rng = np.random.default_rng(42)
random.seed(42)

# ── Constants ──────────────────────────────────────────────────────────────────

N_SHIPMENTS = 2000
N_INVENTORY = 500
ANOMALY_RATE = 0.05

CARRIERS = ["FedEx Freight", "UPS Supply Chain", "XPO Logistics",
            "J.B. Hunt", "Estes Express", "Old Dominion", "SAIA"]

WAREHOUSES = ["WH-NORTH", "WH-SOUTH", "WH-EAST", "WH-WEST", "WH-CENTRAL"]

DESTINATIONS = [
    "Atlanta, GA", "Chicago, IL", "Dallas, TX", "Denver, CO",
    "Los Angeles, CA", "Miami, FL", "New York, NY", "Phoenix, AZ",
    "Seattle, WA", "Houston, TX", "Boston, MA", "Detroit, MI",
]

SKU_POOL = [f"SKU-{str(i).zfill(4)}" for i in range(1, 81)]   # 80 distinct SKUs
SKU_CATEGORY = {sku: random.choice(["Electronics", "Apparel", "FMCG", "Industrial", "Perishable"])
                for sku in SKU_POOL}

# Realistic unit values per category
CATEGORY_VALUE = {
    "Electronics": (80, 600),
    "Apparel":     (15,  90),
    "FMCG":        ( 3,  25),
    "Industrial":  (40, 300),
    "Perishable":  ( 5,  50),
}

DATE_START = date(2023, 1, 1)
DATE_END   = date(2024, 12, 31)


def random_date(start=DATE_START, end=DATE_END):
    delta = (end - start).days
    return start + timedelta(days=int(rng.integers(0, delta + 1)))


def po_number():
    return f"PO-{fake.bothify('####??').upper()}"


# ── 1. Shipments ───────────────────────────────────────────────────────────────

def generate_shipments() -> tuple[pd.DataFrame, list[dict]]:
    anomaly_log = []
    rows = []

    for i in range(N_SHIPMENTS):
        sku = random.choice(SKU_POOL)
        cat = SKU_CATEGORY[sku]
        lo, hi = CATEGORY_VALUE[cat]
        unit_value = round(float(rng.uniform(lo, hi)), 2)

        qty_ordered = int(rng.integers(10, 500))

        # Normal lead time by carrier tier (3–21 days)
        lead_time = int(rng.integers(3, 22))

        # Receiving variance: ±2% by default
        shrink = float(rng.uniform(-0.02, 0.02))
        qty_received = max(0, int(round(qty_ordered * (1 + shrink))))

        is_anomaly = False
        anomaly_types = []

        if rng.random() < ANOMALY_RATE:
            # ── Anomaly A: quantity spike (10–25× normal order) ──
            qty_ordered = int(rng.integers(3000, 8000))
            qty_received = qty_ordered  # spike arrives in full (suspicious)
            anomaly_types.append("quantity_spike")
            is_anomaly = True

        if rng.random() < ANOMALY_RATE:
            # ── Anomaly B: lead time outlier (45–120 days) ──
            lead_time = int(rng.integers(45, 121))
            anomaly_types.append("lead_time_outlier")
            is_anomaly = True

        if rng.random() < ANOMALY_RATE:
            # ── Anomaly C: severe receiving shortage (<60% of ordered) ──
            qty_received = int(qty_ordered * float(rng.uniform(0.30, 0.59)))
            anomaly_types.append("receiving_shortage")
            is_anomaly = True

        ship_date = random_date()
        row = {
            "shipment_id":        f"SHP-{i + 1:05d}",
            "date":               ship_date,
            "carrier":            random.choice(CARRIERS),
            "origin_warehouse":   random.choice(WAREHOUSES),
            "destination":        random.choice(DESTINATIONS),
            "sku":                sku,
            "quantity_ordered":   qty_ordered,
            "quantity_received":  qty_received,
            "unit_value":         unit_value,
            "lead_time_days":     lead_time,
            "po_number":          po_number(),
            "is_anomaly":         is_anomaly,
            "anomaly_type":       "|".join(anomaly_types) if anomaly_types else "",
        }
        rows.append(row)

        if is_anomaly:
            anomaly_log.append({
                "table": "shipments",
                "id": row["shipment_id"],
                "types": row["anomaly_type"],
            })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df, anomaly_log


# ── 2. Inventory ───────────────────────────────────────────────────────────────

def generate_inventory() -> tuple[pd.DataFrame, list[dict]]:
    anomaly_log = []
    rows = []

    skus_sample = rng.choice(SKU_POOL, size=N_INVENTORY, replace=True).tolist()

    for i, sku in enumerate(skus_sample):
        warehouse = random.choice(WAREHOUSES)
        inv_date  = random_date()

        units_in  = int(rng.integers(0, 800))
        units_out = int(rng.integers(0, min(units_in + 200, 900)))
        opening   = int(rng.integers(50, 2000))
        closing   = max(0, opening + units_in - units_out)

        is_anomaly = False
        anomaly_types = []

        if rng.random() < ANOMALY_RATE:
            # ── Anomaly D: negative implied stock (closing < 0 after correction) ──
            units_out = opening + units_in + int(rng.integers(1, 200))
            closing = max(0, opening + units_in - units_out)
            anomaly_types.append("stock_below_zero")
            is_anomaly = True

        if rng.random() < ANOMALY_RATE:
            # ── Anomaly E: unexplained shrinkage (closing much lower than expected) ──
            closing = max(0, int((opening + units_in - units_out) * float(rng.uniform(0.40, 0.65))))
            anomaly_types.append("unexplained_shrinkage")
            is_anomaly = True

        if rng.random() < ANOMALY_RATE:
            # ── Anomaly F: phantom units_in (massive unrecorded receipt) ──
            units_in = int(rng.integers(5000, 12000))
            closing  = opening + units_in - units_out
            anomaly_types.append("phantom_receipt")
            is_anomaly = True

        record_id = f"INV-{i + 1:05d}"
        row = {
            "record_id":    record_id,
            "sku":          sku,
            "warehouse":    warehouse,
            "date":         inv_date,
            "opening_stock": opening,
            "closing_stock": closing,
            "units_in":     units_in,
            "units_out":    units_out,
            "is_anomaly":   is_anomaly,
            "anomaly_type": "|".join(anomaly_types) if anomaly_types else "",
        }
        rows.append(row)

        if is_anomaly:
            anomaly_log.append({
                "table": "inventory",
                "id": record_id,
                "types": row["anomaly_type"],
            })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values(["warehouse", "sku", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df, anomaly_log


# ── 3. Reconciliation ──────────────────────────────────────────────────────────

def generate_reconciliation(shipments_df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """
    Links each shipment's PO qty to what was received and what was invoiced.
    Mismatches between invoiced and received are the primary anomaly signal.
    """
    anomaly_log = []
    rows = []

    sample_idx = rng.choice(len(shipments_df), size=min(N_SHIPMENTS, len(shipments_df)), replace=False)
    sample = shipments_df.iloc[sample_idx].reset_index(drop=True)

    for _, shp in sample.iterrows():
        po_qty       = int(shp["quantity_ordered"])
        received_qty = int(shp["quantity_received"])
        unit_val     = float(shp["unit_value"])

        # Default: invoice closely matches received (±1%)
        invoice_variance = float(rng.uniform(-0.01, 0.01))
        invoiced_qty = max(0, int(round(received_qty * (1 + invoice_variance))))
        invoiced_amt = round(invoiced_qty * unit_val, 2)
        received_amt = round(received_qty * unit_val, 2)

        is_anomaly = False
        anomaly_types = []

        if rng.random() < ANOMALY_RATE:
            # ── Anomaly G: invoice > PO quantity (overbilling) ──
            invoiced_qty = int(po_qty * float(rng.uniform(1.10, 1.45)))
            invoiced_amt = round(invoiced_qty * unit_val, 2)
            anomaly_types.append("overbilling")
            is_anomaly = True

        if rng.random() < ANOMALY_RATE:
            # ── Anomaly H: invoice vs received gap > 15% (duplicate invoice / ghost shipment) ──
            invoiced_qty = int(received_qty * float(rng.uniform(1.15, 2.00)))
            invoiced_amt = round(invoiced_qty * unit_val, 2)
            anomaly_types.append("invoice_received_gap")
            is_anomaly = True

        if rng.random() < ANOMALY_RATE:
            # ── Anomaly I: zero received but positive invoice (ghost invoice) ──
            received_qty = 0
            received_amt = 0.0
            invoiced_qty = int(rng.integers(50, 500))
            invoiced_amt = round(invoiced_qty * unit_val, 2)
            anomaly_types.append("ghost_invoice")
            is_anomaly = True

        qty_variance_pct = round(
            ((invoiced_qty - received_qty) / received_qty * 100) if received_qty > 0 else float("inf"),
            2,
        )
        amt_variance = round(invoiced_amt - received_amt, 2)

        rec_id = f"REC-{fake.bothify('######')}"
        row = {
            "reconciliation_id":    rec_id,
            "shipment_id":          shp["shipment_id"],
            "po_number":            shp["po_number"],
            "date":                 shp["date"],
            "sku":                  shp["sku"],
            "po_quantity":          po_qty,
            "received_quantity":    received_qty,
            "invoiced_quantity":    invoiced_qty,
            "received_amount_usd":  received_amt,
            "invoiced_amount_usd":  invoiced_amt,
            "qty_variance_pct":     qty_variance_pct,
            "amount_variance_usd":  amt_variance,
            "is_anomaly":           is_anomaly,
            "anomaly_type":         "|".join(anomaly_types) if anomaly_types else "",
        }
        rows.append(row)

        if is_anomaly:
            anomaly_log.append({
                "table": "reconciliation",
                "id": rec_id,
                "types": row["anomaly_type"],
            })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df, anomaly_log


# ── Summary ────────────────────────────────────────────────────────────────────

def print_summary(shipments, inventory, reconciliation, all_anomalies):
    sep = "-" * 60
    print(f"\n{sep}")
    print("  WAREHOUSE DATA GENERATION SUMMARY")
    print(sep)

    for df, name in [(shipments, "Shipments"), (inventory, "Inventory"), (reconciliation, "Reconciliation")]:
        total = len(df)
        n_anom = int(df["is_anomaly"].sum())
        rate = n_anom / total * 100
        print(f"\n  {name}")
        print(f"    Rows generated : {total:,}")
        print(f"    Anomalous rows : {n_anom:,}  ({rate:.1f}%)")
        if n_anom > 0:
            type_counts = (
                df[df["is_anomaly"]]
                ["anomaly_type"]
                .str.split("|")
                .explode()
                .value_counts()
            )
            for atype, cnt in type_counts.items():
                print(f"      - {atype:<30s} {cnt:>4d}")

    print(f"\n{sep}")
    print(f"  Total anomalous records : {len(all_anomalies):,}")
    print(f"  Anomaly types injected  : {len({a['types'] for a in all_anomalies})}")
    print(sep)

    # Date range
    print(f"\n  Date range  : {shipments['date'].min().date()} to {shipments['date'].max().date()}")
    print(f"  SKUs        : {shipments['sku'].nunique()} unique")
    print(f"  Warehouses  : {shipments['origin_warehouse'].nunique()} unique")
    print(f"  Carriers    : {shipments['carrier'].nunique()} unique")
    print(f"  Avg lead time (normal) : "
          f"{shipments[~shipments['anomaly_type'].str.contains('lead_time', na=False)]['lead_time_days'].mean():.1f} days")
    print(f"  Avg lead time (outlier): "
          f"{shipments[shipments['anomaly_type'].str.contains('lead_time', na=False)]['lead_time_days'].mean():.1f} days"
          if shipments["anomaly_type"].str.contains("lead_time", na=False).any() else "")
    print(sep + "\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))

    print("Generating shipments...", end=" ", flush=True)
    shipments, anom_s = generate_shipments()
    print(f"{len(shipments):,} rows")

    print("Generating inventory...", end=" ", flush=True)
    inventory, anom_i = generate_inventory()
    print(f"{len(inventory):,} rows")

    print("Generating reconciliation...", end=" ", flush=True)
    reconciliation, anom_r = generate_reconciliation(shipments)
    print(f"{len(reconciliation):,} rows")

    # Save CSVs
    shipments_path      = os.path.join(out_dir, "shipments.csv")
    inventory_path      = os.path.join(out_dir, "inventory.csv")
    reconciliation_path = os.path.join(out_dir, "reconciliation.csv")

    shipments.to_csv(shipments_path, index=False)
    inventory.to_csv(inventory_path, index=False)
    reconciliation.to_csv(reconciliation_path, index=False)

    print(f"\nSaved: {shipments_path}")
    print(f"Saved: {inventory_path}")
    print(f"Saved: {reconciliation_path}")

    all_anomalies = anom_s + anom_i + anom_r
    print_summary(shipments, inventory, reconciliation, all_anomalies)


if __name__ == "__main__":
    main()
