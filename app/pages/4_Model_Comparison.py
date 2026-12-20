"""Model comparison: PR curves and the team's comparison tables (read from saved CSVs)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import altair as alt
import pandas as pd
import streamlit as st

import utils as U

U.setup("Model comparison", "⚖️")
st.write("Same time-based test set, same metrics code for every model. Primary metric: **PR-AUC**. "
         "A model must beat the no-skill level (the test fraud rate) and the baselines.")

cmp_ = U.load_csv("comparison_test.csv")
if cmp_ is None:
    cmp_ = U.load_csv("final_test_comparison.csv")
curves = U.load_csv("pr_curves_test.csv")
cost = U.load_csv("final_cost_comparison.csv")
hybrid = U.load_csv("hybrid_results.csv")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["PR curves & table", "Cost view", "Hybrid & overlap", "Leakage & sampling", "Calibration & SHAP"])

# ----------------------------------------------------------------------------- tab 1
with tab1:
    if U.need(cmp_, "comparison_test.csv", "It comes from Shoaib's notebook 07 (`app/data/`)."):
        models = list(dict.fromkeys(cmp_["model"]))
        chosen = st.multiselect("Choose models", models, default=[m for m in models if m != "Dummy"] or models)
        fsets = sorted(cmp_["features"].dropna().unique()) if "features" in cmp_.columns else []
        if len(fsets) > 1:
            fs = st.radio("Feature set", fsets, horizontal=True)
            view = cmp_[cmp_["features"] == fs]
        else:
            view = cmp_
        view = view[view["model"].isin(chosen)]

        if U.need(curves, "pr_curves_test.csv", "It comes from Shoaib's notebook 07."):
            cv = curves[curves["model"].isin(chosen)]
            chart = alt.Chart(cv).mark_line().encode(
                x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1.02])),
                color=alt.Color("model:N", legend=alt.Legend(orient="bottom")), tooltip=["model", alt.Tooltip("recall:Q", format=".3f"),
                alt.Tooltip("precision:Q", format=".3f")]).properties(title="Precision-recall curves, natural test period", height=380)
            if "no_skill" in cmp_.columns and cmp_["no_skill"].notna().any():
                ns = float(cmp_["no_skill"].dropna().iloc[0])
                chart += alt.Chart(pd.DataFrame({"y": [ns]})).mark_rule(color="grey", strokeDash=[5, 4]).encode(y="y:Q")
                st.caption(f"Dashed line = no-skill level (test fraud rate {ns:.2%}).")
            st.altair_chart(chart, width="stretch")
            missing = [m for m in chosen if m not in set(curves["model"])]
            if missing:
                st.caption(f"No saved scores (so no curve) for: {', '.join(missing)}.")

        num = [c for c in view.columns if view[c].dtype.kind in "fi"]
        st.dataframe(view.style.format({c: "{:.4f}" for c in num}, na_rep="-"), hide_index=True, width="stretch")
        st.warning("Supervised PR-AUC near 1.000 on the FULL feature set is a **realism gap**, not a real-world result: "
                   "post-transaction balances give the answer away. See the *Leakage & sampling* tab.")

# ----------------------------------------------------------------------------- tab 2
with tab2:
    if U.need(cost, "final_cost_comparison.csv", "It comes from Shoaib's notebook 09."):
        cols = [c for c in ["model", "features", "family", "PR-AUC", "recall@90%prec", "test alerts", "test precision", "test recall",
                            "test missed amount", "test false alarms", "test cost", "test savings vs no model", "regret"] if c in cost.columns]
        num = [c for c in cols if cost[c].dtype.kind in "fi"]
        st.dataframe(cost[cols].style.format({c: "{:,.4f}" if c in ("PR-AUC", "recall@90%prec", "test precision", "test recall", "test savings vs no model") else "{:,.0f}" for c in num}, na_rep="-"),
                     hide_index=True, width="stretch")
        st.caption("Threshold chosen on validation, applied unchanged to test. Cost = missed fraud amount + PKR 500 × false alarms (assumption).")
    sens = U.load_csv("final_cost_sensitivity.csv")
    if sens is not None:
        st.subheader("How much does the answer move if the review cost is wrong?")
        st.dataframe(sens[[c for c in ["model", "features", "review cost (PKR)", "test alerts", "test precision", "test recall", "test cost"] if c in sens.columns]],
                     hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- tab 3
with tab3:
    st.markdown("**Which catches what?** Overlap of frauds caught by supervised vs unsupervised models, and a rank-average hybrid.")
    shown = False
    for name, title in [("overlap_groups.csv", "Who catches which frauds"), ("overlap_by_type.csv", "By transaction type"),
                        ("overlap_by_amount_band.csv", "By amount band"), ("hybrid_results.csv", "Hybrid score experiment")]:
        d = U.load_csv(name)
        if d is not None:
            shown = True
            st.subheader(title)
            st.dataframe(d, hide_index=True, width="stretch")
    if not shown:
        st.info("Uzair's overlap/hybrid CSVs (`overlap_*.csv`, `hybrid_results.csv`) are not in `app/data/` yet.")
    txt = U.load_csv("overlap_draft_text.csv")
    if txt is not None:
        with st.expander("Draft results text (Uzair)"):
            for _, r in txt.iterrows():
                st.markdown(f"**{r.iloc[0]}** - {r.iloc[1]}")

# ----------------------------------------------------------------------------- tab 4
with tab4:
    st.markdown("**Leakage ablation** (with vs without post-transaction balance columns) and **sampling sensitivity** (5% vs 10% of normals).")
    shown = False
    for name, title in [("ablation_results.csv", "Ablation: with and without balance columns"), ("ablation_realism_gap.csv", "Realism gap"),
                        ("sampling_summary.csv", "Sampling sensitivity, 5% vs 10%"), ("sampling_test_set_demo.csv", "Why the test set stays at the natural rate")]:
        d = U.load_csv(name)
        if d is not None:
            shown = True
            st.subheader(title)
            st.dataframe(d, hide_index=True, width="stretch")
    if not shown:
        st.info("Uzair's `ablation_*.csv` and `sampling_*.csv` (notebook 10) are not in `app/data/` yet.")

# ----------------------------------------------------------------------------- tab 5
with tab5:
    st.markdown("**Calibration** makes a score of 0.30 mean about a 30% chance. **SHAP** shows which inputs drive the XGBoost score. (Notebook 06b.)")
    cc = U.load_csv("calibration_curve.csv")
    if U.need(cc, "calibration_curve.csv", "Run notebook 06b and copy its CSVs into `app/data/`."):
        sp = st.radio("Period", sorted(cc["split"].unique(), reverse=True), horizontal=True)
        d = cc[cc["split"] == sp]
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="grey", strokeDash=[5, 4]).encode(x="x:Q", y="y:Q")
        pts = alt.Chart(d).mark_line(point=True).encode(
            x=alt.X("predicted:Q", title="predicted probability", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("observed:Q", title="observed fraud share", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("model:N", scale=alt.Scale(range=["#1B7F8C", "#C0392B"]), legend=alt.Legend(orient="bottom", title=None)))
        st.altair_chart((diag + pts).properties(height=340), width="stretch")
        st.caption("On the diagonal = perfectly calibrated. The test period has more fraud than validation, so even calibrated scores drift low there.")
    cm = U.load_csv("calibration_metrics.csv")
    if cm is not None:
        st.dataframe(cm, hide_index=True, width="stretch")
    rl = U.load_csv("risk_level_summary.csv")
    if rl is not None:
        st.subheader("Low / Medium / High risk levels")
        st.dataframe(rl, hide_index=True, width="stretch")
    sg = U.load_csv("shap_global_importance.csv")
    if sg is not None:
        st.subheader("What drives the XGBoost score (mean |SHAP|)")
        st.altair_chart(alt.Chart(sg).mark_bar().encode(
            x=alt.X("mean_abs_shap:Q", title="mean |SHAP| (log-odds)"), y=alt.Y("feature:N", sort="-x", title=None),
            color=alt.Color("post_transaction:N", scale=alt.Scale(domain=[False, True], range=["#1B7F8C", "#C0392B"]),
                            legend=alt.Legend(orient="bottom", title="uses post-transaction values"))).properties(height=320), width="stretch")
U.footer()
