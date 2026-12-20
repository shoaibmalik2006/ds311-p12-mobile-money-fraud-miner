"""P12 Mobile-Money Fraud Miner - Streamlit home page.

Run locally from the repo root:   streamlit run app/app.py
Pages live in app/pages/ (Streamlit builds the sidebar menu from the file names).
"""
import pandas as pd
import streamlit as st

import utils as U

st.set_page_config(page_title="P12 Mobile-Money Fraud Miner", page_icon="🛡️", layout="wide")

st.title("🛡️ P12 · Mobile-Money Fraud Miner")
st.markdown(
    "**DS-311 Data Mining · Fall 2026 · NBC, NUST · Group 2** (Shoaib Malik, Uzair Kakar, Salman Hussian)  \n"
    "A fraud-screening tool for a mobile wallet (think JazzCash or Easypaisa), built on the PaySim simulator. "
    "Out of every 1,000 transactions only a few are fraud, so we judge models by **PR-AUC and recall at fixed "
    "precision**, on a **time-based** test, with an explicit **leakage check** and a **cost-based** alert threshold."
)

# ----------------------------------------------------------------------------- headline numbers (from saved tables)
by_type = U.load_csv("fraud_by_type.csv")
cmp_test = U.load_csv("comparison_test.csv")
c1, c2, c3, c4 = st.columns(4)
if by_type is not None and {"transactions", "frauds"} <= set(by_type.columns):
    n, f = int(by_type["transactions"].sum()), int(by_type["frauds"].sum())
    c1.metric("Transactions in PaySim", f"{n:,}")
    c2.metric("Frauds", f"{f:,}", f"{f / n:.3%} of all")
else:
    c1.metric("Transactions in PaySim", "-")
    c2.metric("Frauds", "-")
models = U.available_models()
c3.metric("Models loaded in app", len(models), ", ".join(models) if models else "none found in models/")
if cmp_test is not None and {"model", "PR-AUC"} <= set(cmp_test.columns):
    best = cmp_test.sort_values("PR-AUC", ascending=False).iloc[0]
    c4.metric("Top test PR-AUC", f"{best['PR-AUC']:.3f}", best["model"], delta_color="off")
else:
    c4.metric("Top test PR-AUC", "-")

st.warning(
    "**Honest-metrics note.** Scores near 1.000 come from the FULL feature set, which uses "
    "*post-transaction* balances (`newbalanceOrig`, `newbalanceDest`). A live system would not see them when "
    "approving a transaction, so treat these results as an upper bound. See **Model comparison → Leakage & sampling**."
)

# ----------------------------------------------------------------------------- navigation cards
st.subheader("Where to go")
a, b, c = st.columns(3)
with a:
    st.page_link("pages/1_Dashboard.py", label="Dashboard", icon="📊")
    st.caption("Fraud by type and time, amount distribution, key EDA findings.")
    st.page_link("pages/2_Analyst_Console.py", label="Analyst console", icon="🕵️")
    st.caption("Enter one transaction: fraud probability, risk level, flags and reasons.")
with b:
    st.page_link("pages/3_Threshold_Slider.py", label="Threshold slider", icon="🎚️")
    st.caption("Move the alert threshold: live precision, recall, alerts and PKR cost.")
    st.page_link("pages/4_Model_Comparison.py", label="Model comparison", icon="⚖️")
    st.caption("PR curves and the comparison table: RF, XGBoost, Isolation Forest, LOF, hybrid.")
with c:
    st.page_link("pages/5_Batch_Scoring.py", label="Batch scoring", icon="📁")
    st.caption("Upload a small CSV, get a risk-sorted scored table to download.")

# ----------------------------------------------------------------------------- model card (handbook Section 8)
with st.expander("📄 Model card", expanded=False):
    st.markdown(
        """
**Intended use.** Course demonstration of a fraud-screening workflow: rank transactions by fraud risk so analysts review the riskiest first.
Not for real financial decisions.

**Data.** PaySim (Lopez-Rojas, Elmir & Axelsson, EMSS 2016; Kaggle `ealaxi/paysim1`), a synthetic simulator built from real mobile-money logs.
Modelled on TRANSFER and CASH_OUT rows only (all fraud lives there): 2,770,409 rows, 8,213 frauds (0.296%).

**Split.** Time-based on `step`: train ≤ 500, validation 501-600, test > 600. Training set = all frauds + 10% of normal rows; validation and test keep the natural rate.
Fraud rate differs by period (about 0.21% / 1.3% / 3.7%), so compare PR-AUC against each period's own no-skill level.

**Models.** Dummy and decision-tree baselines, Random Forest, XGBoost (supervised); Isolation Forest and LOF (unsupervised); a rank-average hybrid.

**Threshold and cost.** Chosen on validation, never on test. Cost = amount of missed frauds + PKR 500 × false alarms (team assumption; 1 amount unit = 1 PKR).

**Limitations.** Synthetic data and simulator-specific patterns; no adversary adapting to the model; FULL features contain post-transaction balances (leakage risk);
probabilities are calibrated on validation (notebook 06b) and drift when the fraud rate changes (1.3% validation vs 3.7% test); a PKR review cost is an assumption.
        """
    )

U.footer()
