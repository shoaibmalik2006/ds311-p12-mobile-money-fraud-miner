"""Shared helpers for the P12 Mobile-Money Fraud Miner Streamlit app.

Owner: Salman Hussian (Product lead).  Rules from the handbook (Section 8):
  * load a saved model (joblib) and small pre-computed tables - NEVER train in the app
  * keep the app light so it starts fast on Streamlit Community Cloud
  * every page carries a short note on sampling, synthetic data and the cost assumption
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- paths
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA_DIRS = [APP_DIR / "data", ROOT / "data" / "processed"]   # small result tables live in app/data
MODELS_DIR = ROOT / "models"                                  # saved joblib pipelines (small)

# --------------------------------------------------------------------------- team settings
SEED = 42
REVIEW_COST_DEFAULT = 500.0          # PKR per false alarm - TEAM ASSUMPTION (cost_assumptions.json overrides it)
RATIO_CAP = 100.0                    # amountToBalanceRatio cap (only used by the fallback feature code)
TYPES = ["TRANSFER", "CASH_OUT"]     # all fraud lives in these two types (EDA)
RAW_COLS = ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
NUM_COLS = RAW_COLS[1:]
RISK_COLORS = {"Low": "#2E8B57", "Medium": "#E69F00", "High": "#C0392B"}
UNUSUAL_HOURS = range(0, 6)          # night hours (00-05): in the test period half the rows at these hours are fraud

MODEL_GLOBS = {                      # label -> filename pattern inside models/
    "XGBoost": "*xgboost*.joblib",
    "Random Forest": "*random_forest*.joblib",
    "Decision tree (baseline)": "*decision_tree*.joblib",
}
# label -> model name used in the team's CSV files
CSV_NAME = {"XGBoost": "XGBoost", "Random Forest": "Random Forest", "Decision tree (baseline)": "Decision tree"}


# --------------------------------------------------------------------------- page chrome
def setup(title: str, icon: str, wide: bool = True) -> None:
    st.set_page_config(page_title=f"{title} | P12 Fraud Miner", page_icon=icon,
                       layout="wide" if wide else "centered")
    st.title(f"{icon} {title}")


def footer() -> None:
    """Short note required on every page (handbook Section 8)."""
    st.divider()
    st.caption(
        "**Read this first.** Data: PaySim, a *synthetic* mobile-money simulator (not real customers). "
        "Models were trained on all frauds + 10% of normal rows from the training period only; "
        "validation and test keep the natural fraud rate. Money figures use a *team assumption* of "
        "PKR 500 review cost per false alarm (1 amount unit = 1 PKR). Scores from the full feature set "
        "use post-transaction balances, which a live system would not have at approval time."
    )


# --------------------------------------------------------------------------- data files
def find_file(name: str) -> Path | None:
    for d in DATA_DIRS:
        p = d / name
        if p.exists():
            return p
    return None


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame | None:
    p = find_file(name)
    return pd.read_csv(p) if p else None


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict | None:
    p = find_file(name)
    return json.loads(p.read_text()) if p else None


def need(df: pd.DataFrame | None, name: str, how: str = "") -> bool:
    """Show a friendly message when a results file is missing. Returns True when the file is there."""
    if df is None or len(df) == 0:
        st.info(f"`{name}` not found in `app/data/`. {how}".strip())
        return False
    return True


def review_cost_default() -> float:
    a = load_json("cost_assumptions.json") or {}
    return float(a.get("review_cost_per_false_alarm_PKR", REVIEW_COST_DEFAULT))


# --------------------------------------------------------------------------- models
def _model_file(label: str) -> Path | None:
    if not MODELS_DIR.exists():
        return None
    hits = sorted(MODELS_DIR.glob(MODEL_GLOBS[label]), key=lambda p: ("deployable" in p.name, p.name))
    return hits[0] if hits else None


def available_models() -> list[str]:
    return [m for m in MODEL_GLOBS if _model_file(m) is not None]


@st.cache_resource(show_spinner="Loading model...")
def load_model(label: str) -> dict | None:
    p = _model_file(label)
    if p is None:
        return None
    obj = joblib.load(p)
    if isinstance(obj, dict):                       # xgboost_pipeline.joblib = {"pipeline", "columns", "threshold", ...}
        return {"label": label, "pipeline": obj["pipeline"], "threshold": obj.get("threshold"),
                "features": obj.get("features"), "file": p.name,
                "calibrated": obj.get("calibrated"),                  # CalibratedClassifierCV from notebook 06b (optional)
                "method": obj.get("calibration_method")}
    return {"label": label, "pipeline": obj, "threshold": None, "features": None, "file": p.name}


def default_threshold(label: str, bundle: dict) -> float:
    """Saved threshold -> validation-chosen cost threshold from Shoaib's table -> 0.5."""
    if bundle.get("threshold") is not None:
        return float(bundle["threshold"])
    t = load_csv("final_cost_comparison.csv")
    if t is not None and "threshold (chosen on validation)" in t.columns:
        r = t[(t["model"] == CSV_NAME[label]) & (t.get("features", "FULL") == "FULL")]
        r = r["threshold (chosen on validation)"].dropna()
        if len(r):
            return float(r.iloc[0])
    return 0.5


def risk_bands(threshold: float, use_config: bool = True) -> tuple[float, float]:
    """(low_max, high_min). app/data/risk_levels.json (written by notebook 06b) holds cut-offs on the
    CALIBRATED probability scale, so pass use_config=True only for a calibrated model.
    Fallback: High = at/above the alert threshold, Low = below min(0.10, half the threshold)."""
    cfg = (load_json("risk_levels.json") or {}) if use_config else {}
    high = float(cfg.get("high_min", threshold))
    low = float(cfg.get("low_max", min(0.10, high / 2)))
    return low, high


def risk_level(p, low_max: float, high_min: float):
    p = np.asarray(p, dtype=float)
    out = np.where(p >= high_min, "High", np.where(p >= low_max, "Medium", "Low"))
    return out if out.ndim else str(out)


# --------------------------------------------------------------------------- features
@st.cache_resource
def _repo_feature_fn():
    """Prefer Uzair's src/features.py so the app computes features exactly like training."""
    try:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from src import features as F  # type: ignore
        return getattr(F, "add_features")
    except Exception:
        return None


ENGINEERED = ["errorBalanceOrig", "errorBalanceDest", "origEmptied", "destZeroBefore",
              "origBalanceZero", "amountToBalanceRatio"]


def _local_features(d: pd.DataFrame) -> pd.DataFrame:
    """Fallback copy of the handbook Section 4.9 features (same formulas as notebook 02)."""
    d["errorBalanceOrig"] = d["oldbalanceOrg"] - d["amount"] - d["newbalanceOrig"]
    d["errorBalanceDest"] = d["oldbalanceDest"] + d["amount"] - d["newbalanceDest"]
    d["origEmptied"] = ((d["oldbalanceOrg"] > 0) & (d["newbalanceOrig"] == 0)).astype(int)
    d["destZeroBefore"] = (d["oldbalanceDest"] == 0).astype(int)
    d["origBalanceZero"] = (d["oldbalanceOrg"] == 0).astype(int)
    safe = d["oldbalanceOrg"].where(d["oldbalanceOrg"] > 0, 1.0)
    d["amountToBalanceRatio"] = np.clip(np.where(d["oldbalanceOrg"] > 0, d["amount"] / safe, 0.0), 0, RATIO_CAP)
    d["type_is_transfer"] = (d["type"] == "TRANSFER").astype(int)
    return d


def engineer(raw: pd.DataFrame) -> pd.DataFrame:
    """raw columns -> model inputs. Needs RAW_COLS plus `hour` or `step`."""
    d = raw.copy()
    d["type"] = d["type"].astype(str).str.upper().str.strip()
    for c in NUM_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if "hour" not in d.columns:
        d["hour"] = ((pd.to_numeric(d["step"], errors="coerce") - 1) % 24)
    if "step" not in d.columns:
        d["step"] = d["hour"] + 1                      # (step-1) % 24 == hour
    d["hour"] = d["hour"].astype(int)

    fn, out, source = _repo_feature_fn(), None, "app fallback (utils._local_features)"
    if fn is not None:
        try:
            tmp = d.copy()
            res = fn(tmp)
            res = tmp if res is None else res
            if all(c in res.columns for c in ENGINEERED):
                out, source = res, "src/features.py (same code as training)"
        except Exception:
            out = None
    if out is None:
        out = _local_features(d.copy())
    out.attrs["feature_source"] = source
    return out


def predict(bundle: dict, feats: pd.DataFrame) -> np.ndarray:
    """Calibrated probability when the bundle has a calibrated model, else the raw model score."""
    X = feats.copy()
    X["type"] = X["type"].astype(str)
    model = bundle.get("calibrated")
    model = bundle["pipeline"] if model is None else model
    return model.predict_proba(X)[:, 1]


def score_label(bundle: dict) -> str:
    return (f"calibrated probability ({bundle.get('method') or 'calibrated'})" if bundle.get("calibrated") is not None
            else "raw model score (not calibrated)")


# --------------------------------------------------------------------------- anomaly flags (handbook 4.8)
FLAG_TEXT = {
    "Account drained": "sender balance went from positive to zero",
    "Destination balance was zero": "recipient account was empty before the transaction",
    "Balance mismatch": "balances do not add up with the amount",
    "Amount large vs balance": "amount is 90%+ of the sender's balance",
    "Unusual hour": "transaction between 00:00 and 05:59",
}


def anomaly_flags(f: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Account drained": f["origEmptied"].astype(int) == 1,
        "Destination balance was zero": f["destZeroBefore"].astype(int) == 1,
        "Balance mismatch": (f["errorBalanceOrig"].abs() > 1) | (f["errorBalanceDest"].abs() > 1),
        "Amount large vs balance": (f["oldbalanceOrg"] > 0) & (f["amountToBalanceRatio"] >= 0.9),
        "Unusual hour": f["hour"].isin(list(UNUSUAL_HOURS)),
    }, index=f.index)


def flags_text(flags: pd.DataFrame) -> pd.Series:
    cols = list(flags.columns)
    return flags.apply(lambda r: ", ".join(c for c in cols if r[c]) or "-", axis=1)


# --------------------------------------------------------------------------- reasons (SHAP-style)
def explain(bundle: dict, feats_row: pd.DataFrame, top: int = 6) -> pd.DataFrame | None:
    """Per-feature contribution to the score (log-odds) for ONE row, using XGBoost's built-in
    TreeSHAP (pred_contribs) - no extra `shap` package needed. Returns None for non-XGBoost models."""
    pipe = bundle["pipeline"]
    try:
        import xgboost as xgb
        model = pipe.named_steps["xgb"]
        prep = pipe.named_steps["prep"]
        X = feats_row.copy()
        X["type"] = X["type"].astype(str)
        Xt = prep.transform(X)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        contrib = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0][:-1]
        names = [n.split("__", 1)[-1] for n in prep.get_feature_names_out()]
    except Exception:
        return None
    row = feats_row.iloc[0]
    labels = []
    for n in names:
        if n.startswith("type_"):
            labels.append(f"type is {n[5:]}" if row["type"] == n[5:] else f"type is not {n[5:]}")
        elif n in row.index:
            v = float(row[n])
            labels.append(f"{n} = {v:,.0f}" if abs(v) >= 100 else f"{n} = {v:,.2f}")
        else:
            labels.append(n)
    df = pd.DataFrame({"reason": labels, "effect": contrib})
    df["direction"] = np.where(df["effect"] >= 0, "raises fraud score", "lowers fraud score")
    return df.reindex(df["effect"].abs().sort_values(ascending=False).index).head(top).reset_index(drop=True)


def reasons_chart(df: pd.DataFrame) -> alt.Chart:
    return (alt.Chart(df).mark_bar().encode(
        x=alt.X("effect:Q", title="effect on fraud score (log-odds)"),
        y=alt.Y("reason:N", sort=None, title=None),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises fraud score", "lowers fraud score"],
                                                       range=["#C0392B", "#1B7F8C"]), legend=alt.Legend(orient="bottom")),
        tooltip=["reason", alt.Tooltip("effect:Q", format=".3f")]).properties(height=240))


# --------------------------------------------------------------------------- demo / sample rows
DEMO_ROWS = pd.DataFrame([
    # illustrative rows made up for the demo - NOT taken from PaySim
    {"step": 10, "type": "TRANSFER", "amount": 181000.0, "oldbalanceOrg": 181000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0},
    {"step": 11, "type": "CASH_OUT", "amount": 230000.0, "oldbalanceOrg": 230000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 21000.0, "newbalanceDest": 21000.0},
    {"step": 14, "type": "CASH_OUT", "amount": 9500.0, "oldbalanceOrg": 120000.0, "newbalanceOrig": 110500.0, "oldbalanceDest": 40000.0, "newbalanceDest": 49500.0},
    {"step": 15, "type": "TRANSFER", "amount": 15000.0, "oldbalanceOrg": 300000.0, "newbalanceOrig": 285000.0, "oldbalanceDest": 60000.0, "newbalanceDest": 75000.0},
    {"step": 3, "type": "CASH_OUT", "amount": 420000.0, "oldbalanceOrg": 420000.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 420000.0},
])
