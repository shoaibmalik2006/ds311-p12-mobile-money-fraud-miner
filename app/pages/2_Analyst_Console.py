"""Analyst console: enter one transaction -> fraud probability, risk level, flags, reasons."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

import utils as U

U.setup("Analyst console", "🕵️")
st.write("Enter a transaction. The saved model scores it and explains why.")

models = U.available_models()
if not models:
    st.error("No model found in `models/`. Commit `models/xgboost_pipeline.joblib` (notebook 06) to the repo.")
    U.footer()
    st.stop()

PRESETS = {
    "Custom": None,
    "Example: account drained (TRANSFER)": dict(type="TRANSFER", amount=181000.0, oldbalanceOrg=181000.0,
                                               oldbalanceDest=0.0, hour=3),
    "Example: ordinary cash-out": dict(type="CASH_OUT", amount=9500.0, oldbalanceOrg=120000.0,
                                      oldbalanceDest=40000.0, hour=14),
}

top = st.columns([2, 2, 1])
model_label = top[0].selectbox("Model", models, help="XGBoost is the default model of the app.")
preset = top[1].selectbox("Start from", list(PRESETS))
bundle = U.load_model(model_label)
thr_default = U.default_threshold(model_label, bundle)
threshold = top[2].number_input("Alert threshold", 0.0, 1.0, float(round(thr_default, 4)), 0.01, format="%.4f",
                                help="Default = threshold saved with the model / chosen on validation.")

p = PRESETS[preset] or {}
col1, col2 = st.columns(2)
with col1:
    t_type = st.selectbox("Transaction type", U.TYPES, index=U.TYPES.index(p.get("type", "TRANSFER")))
    amount = st.number_input("Amount", 0.0, 1e9, float(p.get("amount", 50000.0)), 1000.0, format="%.2f")
    hour = st.slider("Hour of day", 0, 23, int(p.get("hour", 12)))
with col2:
    old_o = st.number_input("Sender balance before", 0.0, 1e10, float(p.get("oldbalanceOrg", 100000.0)), 1000.0, format="%.2f")
    old_d = st.number_input("Recipient balance before", 0.0, 1e10, float(p.get("oldbalanceDest", 20000.0)), 1000.0, format="%.2f")
    auto = st.checkbox("Balances update normally (fill the 'after' balances for me)", value=True)

if auto:
    new_o = max(old_o - amount, 0.0)
    new_d = old_d + amount
else:
    c1, c2 = st.columns(2)
    new_o = c1.number_input("Sender balance after", 0.0, 1e10, max(old_o - amount, 0.0), 1000.0, format="%.2f")
    new_d = c2.number_input("Recipient balance after", 0.0, 1e10, old_d + amount, 1000.0, format="%.2f")
st.caption(f"Sender balance after: **{new_o:,.2f}** · Recipient balance after: **{new_d:,.2f}** "
           "(post-transaction values; see the note at the bottom).")

raw = pd.DataFrame([dict(type=t_type, amount=amount, oldbalanceOrg=old_o, newbalanceOrig=new_o,
                         oldbalanceDest=old_d, newbalanceDest=new_d, hour=hour)])
try:
    feats = U.engineer(raw)
    prob = float(U.predict(bundle, feats)[0])
except Exception as e:                                   # keep the demo alive and tell the user why
    st.error(f"Could not score this transaction: {e}")
    U.footer()
    st.stop()

low, high = U.risk_bands(threshold, use_config=bundle.get("calibrated") is not None)
level = U.risk_level(prob, low, high)

st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Fraud probability" if bundle.get("calibrated") is not None else "Fraud score", f"{prob:.1%}")
m2.markdown(f"**Risk level**<br><span style='font-size:2rem;font-weight:700;color:{U.RISK_COLORS[level]}'>{level}</span>",
            unsafe_allow_html=True)
m3.metric("Decision at threshold", "ALERT" if prob >= threshold else "No alert", f"threshold {threshold:.3f}", delta_color="off")
st.caption(f"Shown value: {U.score_label(bundle)}. Risk bands: Low < {low:.2f} ≤ Medium < {high:.2f} ≤ High."
           + ("" if bundle.get("calibrated") is not None else " Run notebook 06b and commit `models/xgboost_calibrated.joblib` to get calibrated probabilities."))

left, right = st.columns(2)
with left:
    st.subheader("Anomaly flags")
    flags = U.anomaly_flags(feats).iloc[0]
    for name, on in flags.items():
        st.markdown(f"{'🔴' if on else '⚪'} **{name}**" + (f" - {U.FLAG_TEXT[name]}" if on else ""))
with right:
    st.subheader("Why this score? (SHAP reasons)")
    reasons = U.explain(bundle, feats)
    if reasons is None:
        st.info("Reasons are available for the XGBoost model. Select it above.")
    else:
        st.altair_chart(U.reasons_chart(reasons), width="stretch")
        st.caption("Bars show how much each input pushed the score up (red) or down (teal), in log-odds.")

with st.expander("Model inputs after feature engineering"):
    st.caption(f"Feature code used: {feats.attrs.get('feature_source')}")
    st.dataframe(feats.drop(columns=["step"], errors="ignore").T.rename(columns={0: "value"}), width="stretch")

st.info("**Leakage note.** The FULL feature set uses post-transaction balances, which a live system would not have "
        "at approval time. Treat very confident scores accordingly.")
U.footer()
