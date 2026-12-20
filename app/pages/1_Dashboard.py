"""Dashboard: browse fraud patterns (pre-computed tables only, nothing is trained here)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

import utils as U

U.setup("Dashboard", "📊")
st.write("Where does fraud happen, and why is accuracy meaningless when fraud is this rare?")

by_type = U.load_csv("fraud_by_type.csv")
by_day = U.load_csv("fraud_by_day.csv")
by_hour = U.load_csv("fraud_by_hour.csv")
amount = U.load_csv("amount_distribution.csv")
dq = U.load_csv("data_quality_summary.csv")

# ----------------------------------------------------------------------------- accuracy trap (live arithmetic)
st.subheader("The accuracy trap")
if U.need(by_type, "fraud_by_type.csv", "Copy it from `data/processed/` (notebook 01) into `app/data/`."):
    n, f = int(by_type["transactions"].sum()), int(by_type["frauds"].sum())
    acc = 1 - f / n
    a, b, c = st.columns(3)
    a.metric("Accuracy of 'everything is fine'", f"{acc:.2%}")
    b.metric("Frauds it catches", "0", f"of {f:,}", delta_color="off")
    c.metric("Fraud rate", f"{f / n:.3%}")
    st.caption("A model that never raises an alert is almost always 'right' and useless. "
               "That is why we use PR-AUC and recall at fixed precision.")

tab1, tab2, tab3, tab4 = st.tabs(["By transaction type", "Over time", "Amounts", "Data quality"])

# ----------------------------------------------------------------------------- by type
with tab1:
    if U.need(by_type, "fraud_by_type.csv"):
        d = by_type.reset_index() if "type" not in by_type.columns else by_type.copy()
        left, right = st.columns(2)
        left.altair_chart(alt.Chart(d).mark_bar(color="#14325C").encode(
            x=alt.X("type:N", title=None, sort="-y"), y=alt.Y("transactions:Q", title="transactions"),
            tooltip=["type", alt.Tooltip("transactions:Q", format=",")]).properties(title="Transactions per type", height=300),
            width="stretch")
        right.altair_chart(alt.Chart(d).mark_bar(color="#C0392B").encode(
            x=alt.X("type:N", title=None, sort="-y"), y=alt.Y("frauds:Q", title="frauds"),
            tooltip=["type", alt.Tooltip("frauds:Q", format=",")]).properties(title="Frauds per type", height=300),
            width="stretch")
        only = d.loc[d["frauds"] > 0, "type"].tolist()
        st.success(f"Fraud occurs only in **{', '.join(only)}**, so the models are trained on these two types.")
        st.dataframe(d.style.format({"transactions": "{:,.0f}", "frauds": "{:,.0f}", "fraud_rate": "{:.3%}",
                                     "share_of_all_frauds": "{:.1%}"}), hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- over time
with tab2:
    if U.need(by_day, "fraud_by_day.csv") and U.need(by_hour, "fraud_by_hour.csv"):
        left, right = st.columns(2)
        left.altair_chart(alt.Chart(by_day).mark_line(point=True, color="#C0392B").encode(
            x=alt.X("day:Q", title="simulated day"), y=alt.Y("frauds:Q", title="frauds"),
            tooltip=["day", "frauds"]).properties(title="Frauds per simulated day", height=300), width="stretch")
        right.altair_chart(alt.Chart(by_hour).mark_bar(color="#1B7F8C").encode(
            x=alt.X("hour:O", title="hour of day"), y=alt.Y("fraud_rate:Q", title="fraud rate", axis=alt.Axis(format="%")),
            tooltip=["hour", alt.Tooltip("fraud_rate:Q", format=".2%"), alt.Tooltip("transactions:Q", format=",")]
        ).properties(title="Fraud rate by hour", height=300), width="stretch")
        top = by_hour.sort_values("fraud_rate", ascending=False).iloc[0]
        st.info(f"Highest fraud rate: hour **{int(top['hour']):02d}:00** ({top['fraud_rate']:.1%}). "
                "PaySim has no real calendar, so we describe hours of the simulated day, not weekdays.")

# ----------------------------------------------------------------------------- amounts
with tab3:
    if U.need(amount, "amount_distribution.csv",
              "Create it with `app/snippets/save_app_tables.py` (one Colab cell) and put it in `app/data/`."):
        d = amount.copy()
        d["normal"] = d["transactions"] - d["frauds"]
        d["share of normal transactions"] = d["normal"] / d["normal"].sum()
        d["share of fraud transactions"] = d["frauds"] / max(d["frauds"].sum(), 1)
        long = d.melt("log10_amount", ["share of normal transactions", "share of fraud transactions"], "group", "share")
        st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("log10_amount:Q", title="log10(amount + 1)"), y=alt.Y("share:Q", axis=alt.Axis(format="%")),
            color=alt.Color("group:N", scale=alt.Scale(range=["#14325C", "#C0392B"]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["group", "log10_amount", alt.Tooltip("share:Q", format=".1%")]).properties(height=340),
            width="stretch")
        st.caption("TRANSFER and CASH_OUT rows only. Amounts are heavily skewed, so the x-axis is on a log scale.")

# ----------------------------------------------------------------------------- data quality
with tab4:
    if U.need(dq, "data_quality_summary.csv", "Copy it from `data/processed/` (notebook 01)."):
        st.dataframe(dq, hide_index=True, width="stretch")

st.subheader("Key findings")
st.markdown(
    "- Fraud lives only in **TRANSFER** and **CASH_OUT**.\n"
    "- Fraud is about **0.13%** of all PaySim rows (0.30% after keeping only those two types), so accuracy says nothing.\n"
    "- The typical PaySim fraud **empties the sender's account** and sends money to an account that was empty before.\n"
    "- Fraud amounts sit higher than normal amounts, but small frauds exist too, which is where the unsupervised detectors struggle."
)
U.footer()
