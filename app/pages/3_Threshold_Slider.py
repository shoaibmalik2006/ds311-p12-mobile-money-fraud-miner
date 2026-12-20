"""Threshold slider: live precision, recall, alerts and total cost (PKR assumption)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import utils as U

U.setup("Threshold slider", "🎚️")
st.write("Move the alert threshold and watch precision, recall, alerts and money change. "
         "**Cost = amount of missed frauds + review cost × false alarms.**")

curves = U.load_csv("final_cost_curves.csv")
if not U.need(curves, "final_cost_curves.csv", "It comes from Shoaib's notebook 09 (`app/data/`)."):
    U.footer()
    st.stop()
chosen = U.load_csv("final_cost_comparison.csv")


def curve(model, feats, split):
    d = curves[(curves["model"] == model) & (curves["features"] == feats) & (curves["split"] == split)]
    return d.drop_duplicates("alerts").sort_values("alerts").reset_index(drop=True)


def at_threshold(d: pd.DataFrame, t: float, C: float) -> dict:
    """Alerts for 'score >= t' = last curve point whose cut-off is >= t (curve points are in descending-threshold order)."""
    thr = d["threshold"].to_numpy(float)
    i = max(int(np.searchsorted(-thr, -t, side="right")) - 1, 0)
    r = d.iloc[i]
    alerts, caught, fa = int(r["alerts"]), int(r["caught"]), int(r["false_alarms"])
    frauds, rows = int(r["frauds"]), int(r["rows"])
    return dict(alerts=alerts, caught=caught, false_alarms=fa, frauds=frauds, rows=rows,
                precision=caught / alerts if alerts else np.nan, recall=caught / frauds if frauds else np.nan,
                missed_amount=float(r["missed_amount"]), cost=float(r["missed_amount"]) + C * fa,
                nothing=float(r["fraud_amount_total"]), everything=C * (rows - frauds))


# ----------------------------------------------------------------------------- controls
c1, c2, c3 = st.columns(3)
model = c1.selectbox("Model", sorted(curves["model"].unique()))
fsets = sorted(curves[curves["model"] == model]["features"].unique())
feats = c2.selectbox("Feature set", fsets)
splits = [s for s in ("test", "validation") if s in set(curves[(curves["model"] == model) & (curves["features"] == feats)]["split"])]
split = c3.selectbox("Period", splits, help="Choose the threshold on validation; test shows how it behaves on new data.")
d = curve(model, feats, split)

C = st.select_slider("Review cost per false alarm (PKR) - team assumption",
                     options=[100, 250, 500, 1000, 2000, 5000, 10000],
                     value=min([100, 250, 500, 1000, 2000, 5000, 10000], key=lambda x: abs(x - U.review_cost_default())))

default_t = 0.5
if chosen is not None and "threshold (chosen on validation)" in chosen.columns:
    r = chosen[(chosen["model"] == model) & (chosen["features"] == feats)]["threshold (chosen on validation)"].dropna()
    if len(r):
        default_t = float(r.iloc[0])
finite = d["threshold"].replace([np.inf, -np.inf], np.nan).dropna()
t = st.slider("Alert threshold", 0.0, 1.0, float(np.clip(default_t, 0, 1)), 0.001, format="%.3f",
              help="Alert when the model score is at or above this value.")
res = at_threshold(d, t, C)

# ----------------------------------------------------------------------------- live numbers
a, b, c, e = st.columns(4)
a.metric("Alerts raised", f"{res['alerts']:,}", f"of {res['rows']:,} transactions", delta_color="off")
b.metric("Precision", "-" if np.isnan(res["precision"]) else f"{res['precision']:.1%}")
c.metric("Recall", "-" if np.isnan(res["recall"]) else f"{res['recall']:.1%}", f"{res['caught']:,} of {res['frauds']:,} frauds", delta_color="off")
e.metric("Total cost (PKR)", f"{res['cost']:,.0f}")
f1, f2, f3 = st.columns(3)
f1.metric("Missed fraud amount (PKR)", f"{res['missed_amount']:,.0f}")
f2.metric("False alarms", f"{res['false_alarms']:,}")
f3.metric("Saved vs alerting nothing", f"{1 - res['cost'] / res['nothing']:.1%}" if res["nothing"] else "-")
st.caption(f"Reference costs on this period: alert nothing = PKR {res['nothing']:,.0f}; "
           f"alert everything = PKR {res['everything']:,.0f}.")

# ----------------------------------------------------------------------------- legitimate choice: threshold from validation
if split == "test" and (curves[(curves["model"] == model) & (curves["features"] == feats)]["split"] == "validation").any():
    dv = curve(model, feats, "validation")
    cost_v = dv["missed_amount"] + C * dv["false_alarms"]
    tv = float(dv.loc[cost_v.idxmin(), "threshold"])
    rv = at_threshold(d, tv, C)
    st.success(f"Threshold that minimises cost on **validation** (cost-based choice): **{tv:.3f}**. "
               f"Applied to test: {rv['alerts']:,} alerts, precision {rv['precision']:.1%}, recall {rv['recall']:.1%}, "
               f"cost PKR {rv['cost']:,.0f}.")
elif model == "XGBoost":
    st.info("XGBoost has no validation scores saved yet, so a validation-chosen threshold cannot be shown. "
            "Ask for `xgboost_val_scores.parquet` to be added (notebook 06).")

# ----------------------------------------------------------------------------- charts
plot = d[np.isfinite(d["threshold"])].copy()
plot["precision"] = plot["caught"] / plot["alerts"].where(plot["alerts"] > 0)
plot["recall"] = plot["caught"] / plot["frauds"]
plot["cost"] = plot["missed_amount"] + C * plot["false_alarms"]
rule = alt.Chart(pd.DataFrame({"t": [t]})).mark_rule(color="black", strokeDash=[4, 3]).encode(x="t:Q")

cost_chart = alt.Chart(plot).mark_line(color="#14325C").encode(
    x=alt.X("threshold:Q", title="alert threshold", scale=alt.Scale(domain=[0, 1])),
    y=alt.Y("cost:Q", title="total cost (PKR, symlog)", scale=alt.Scale(type="symlog")),
    tooltip=[alt.Tooltip("threshold:Q", format=".3f"), alt.Tooltip("alerts:Q", format=","), alt.Tooltip("cost:Q", format=",.0f")]
).properties(title="Cost vs threshold", height=300)
pr = plot.melt("threshold", ["precision", "recall"], "metric", "value").dropna()
pr_chart = alt.Chart(pr).mark_line().encode(
    x=alt.X("threshold:Q", title="alert threshold", scale=alt.Scale(domain=[0, 1])),
    y=alt.Y("value:Q", axis=alt.Axis(format="%"), title=None),
    color=alt.Color("metric:N", scale=alt.Scale(range=["#1B7F8C", "#C0392B"]), legend=alt.Legend(orient="bottom", title=None))
).properties(title="Precision and recall vs threshold", height=300)
l, r = st.columns(2)
l.altair_chart(cost_chart + rule, width="stretch")
r.altair_chart(pr_chart + rule, width="stretch")
st.caption("The curves hold about 500 points per model, so values between points are approximate. "
           "Score scales differ between models; compare models by cost, not by threshold number.")
U.footer()
