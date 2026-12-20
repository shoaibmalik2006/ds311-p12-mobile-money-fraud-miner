# Week 13 — deploy the app to a public link (checklist)

"Done when": the app is live at a public link **and** has been opened from another device.

## 1. Files that must be in the GitHub repo (the deployed app cannot read Google Drive)
| Path | From |
|---|---|
| `app/app.py`, `app/utils.py`, `app/pages/*.py`, `app/requirements.txt` | this package |
| `models/xgboost_calibrated.joblib` (and `models/xgboost_pipeline.joblib` as fallback) | notebook 06b / 06 |
| `app/data/*.csv`, `app/data/*.json` (all small; `final_cost_curves.csv` is ~300 KB) | notebooks 01, 06b, 07, 08, 09, 10, `snippets/save_app_tables.py` |
| `src/features.py` | Uzair (the app imports it so features match training) |

Never commit: the full dataset, `data/processed/*.parquet`, Kaggle keys.

## 2. Commit on your own branch and open a pull request
```
git checkout -b salman/week13-app-beta
git add app/ models/xgboost_calibrated.joblib models/xgboost_pipeline.joblib
git commit -m "Streamlit app: dashboard, analyst console, threshold slider, model comparison, batch scoring"
git push -u origin salman/week13-app-beta
```
Ask a teammate to review the PR (handbook rule), merge to `main`.

## 3. Deploy on Streamlit Community Cloud
1. Go to share.streamlit.io, sign in with GitHub, **Create app** → *Deploy a public app from GitHub*.
2. Repository: the team repo · Branch: `main` · **Main file path: `app/app.py`**.
3. Advanced settings → pick Python 3.12 or 3.13. No secrets are needed.
4. Dependencies: `app/requirements.txt` keeps the install light. (Streamlit looks for a requirements file next to the main file first, then in the repo root. If the deploy log shows the root file being used, check the file location.)
5. Deploy and copy the URL into the README and the report.

If loading the model fails with a pickle / version error, pin the exact versions printed in notebook 06 (`scikit-learn==1.6.1`, `xgboost`, `joblib`, and the `numpy` version) in `app/requirements.txt`.

## 4. Test from another device (milestone requirement)
Open the link on a phone using mobile data (not your Wi-Fi) and tick off:
- [ ] Home page loads; headline numbers show
- [ ] Dashboard: all four tabs show charts
- [ ] Analyst console: both example presets give different risk levels; reasons chart appears
- [ ] Threshold slider: moving the slider changes alerts, precision, recall, cost
- [ ] Model comparison: PR curves and the Calibration & SHAP tab load
- [ ] Batch scoring: download the sample CSV, upload it, download the scored table
- [ ] First load after idle takes how long? (Free apps go to sleep: open the link a few minutes before any demo.)

## 5. Demo safety (handbook Section 11)
Keep an offline backup: a short screen recording of each page, and `streamlit run app/app.py` working on your laptop with the same files.

## 6. README lines to add
- Public app link and how to run locally: `pip install -r app/requirements.txt` then `streamlit run app/app.py`
- Data note: PaySim is synthetic; license as shown on its Kaggle page
- Your entry in `CONTRIBUTIONS.md`: XGBoost, calibration, SHAP, Streamlit app
