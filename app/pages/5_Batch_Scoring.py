"""Batch scoring: upload a small CSV, get a risk-sorted table to download."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st

import utils as U

U.setup("Batch scoring", "📁")
MAX_ROWS = 20_000
st.write("Upload a small CSV of transactions. Each row is scored, given a risk level and anomaly flags, and sorted by risk.")

models = U.available_models()
if not models:
    st.error("No model found in `models/`. Commit `models/xgboost_pipeline.joblib` (notebook 06) to the repo.")
    U.footer()
    st.stop()

with st.expander("Required columns", expanded=True):
    st.markdown("`type` (TRANSFER or CASH_OUT), `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, "
                "and either `step` or `hour`. Column names are not case sensitive. An optional `isFraud` column lets the page "
                f"show how many real frauds were caught. Maximum {MAX_ROWS:,} rows.")
    sample = U.find_file("sample_transactions.csv")
    sample_df = pd.read_csv(sample) if sample else U.DEMO_ROWS
    st.download_button("⬇️ Download sample CSV" + ("" if sample else " (5 made-up demo rows)"),
                       sample_df.to_csv(index=False).encode(), "sample_transactions.csv", "text/csv")

c1, c2 = st.columns([2, 2])
model_label = c1.selectbox("Model", models)
bundle = U.load_model(model_label)
threshold = c2.number_input("Alert threshold", 0.0, 1.0, float(round(U.default_threshold(model_label, bundle), 4)), 0.01, format="%.4f")

up = st.file_uploader("Upload CSV", type="csv")
use_sample = st.checkbox("Use the sample file instead", value=up is None)
if up is None and not use_sample:
    st.stop()
df = sample_df.copy() if up is None else pd.read_csv(up)

# ----------------------------------------------------------------------------- validate
canon = {c.lower(): c for c in U.RAW_COLS + ["step", "hour", "isFraud"]}
df = df.rename(columns={c: canon.get(str(c).lower().strip(), c) for c in df.columns})
need_cols = [c for c in U.RAW_COLS]
missing = [c for c in need_cols if c not in df.columns] + ([] if ("step" in df.columns or "hour" in df.columns) else ["step or hour"])
if missing:
    st.error(f"Missing column(s): {', '.join(missing)}")
    st.stop()
if len(df) > MAX_ROWS:
    st.warning(f"Only the first {MAX_ROWS:,} rows are scored.")
    df = df.head(MAX_ROWS)
df = df.reset_index(drop=True)
df["type"] = df["type"].astype(str).str.upper().str.strip()
bad = ~df["type"].isin(U.TYPES) | df[U.NUM_COLS].apply(pd.to_numeric, errors="coerce").isna().any(axis=1)
if bad.any():
    st.warning(f"{int(bad.sum())} row(s) skipped: type is not TRANSFER/CASH_OUT or a number is missing. "
               "(Other types never contain fraud in PaySim.)")
df = df[~bad].reset_index(drop=True)
if df.empty:
    st.error("No valid rows to score.")
    st.stop()

# ----------------------------------------------------------------------------- score
feats = U.engineer(df)
prob = U.predict(bundle, feats)
low, high = U.risk_bands(threshold, use_config=bundle.get("calibrated") is not None)
out = df.copy()
out.insert(0, "fraud_probability", prob)
out.insert(1, "risk_level", U.risk_level(prob, low, high))
out.insert(2, "alert", prob >= threshold)
out.insert(3, "flags", U.flags_text(U.anomaly_flags(feats)).values)
out = out.sort_values("fraud_probability", ascending=False).reset_index(drop=True)

# ----------------------------------------------------------------------------- show
k = st.columns(4)
k[0].metric("Rows scored", f"{len(out):,}")
k[1].metric("Alerts", f"{int(out['alert'].sum()):,}")
k[2].metric("High risk", f"{int((out['risk_level'] == 'High').sum()):,}")
if "isFraud" in out.columns:
    real = int(out["isFraud"].sum())
    k[3].metric("Real frauds caught", f"{int(out.loc[out['alert'], 'isFraud'].sum())} of {real}")
else:
    k[3].metric("Medium risk", f"{int((out['risk_level'] == 'Medium').sum()):,}")


def colour(v):
    return f"color: {U.RISK_COLORS.get(v, 'black')}; font-weight: 700" if v in U.RISK_COLORS else ""


st.dataframe(out.style.map(colour, subset=["risk_level"]).format({"fraud_probability": "{:.2%}"}),
             hide_index=True, width="stretch", height=420)
st.download_button("⬇️ Download scored table", out.to_csv(index=False).encode(), "scored_transactions.csv", "text/csv")
st.caption(f"Model: {model_label} ({U.score_label(bundle)}) · feature code: {feats.attrs.get('feature_source')} · "
           "a sample file built from the test period has an unnatural fraud rate, so do not read metrics from it.")
U.footer()
