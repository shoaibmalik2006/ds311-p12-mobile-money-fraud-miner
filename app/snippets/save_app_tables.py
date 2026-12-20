# ONE COLAB CELL (run after notebook 01/03 so the parquet exists). Creates the two small files the app still needs:
#   app/data/amount_distribution.csv   -> Dashboard "Amounts" tab
#   app/data/sample_transactions.csv   -> Batch scoring sample (test period, no account names)
import numpy as np, pandas as pd, os
from google.colab import drive
drive.mount("/content/drive")

ROOT = "/content/drive/MyDrive/ds311-p12-mobile-money-fraud-miner"
df = pd.read_parquet(ROOT + "/data/processed/paysim_transfer_cashout.parquet")
APP_DATA = ROOT + "/app/data"; os.makedirs(APP_DATA, exist_ok=True)

# 1) amount distribution: share of rows and frauds in 40 log10 bins
bins = np.linspace(0, np.log10(df["amount"].max() + 1), 41)
b = pd.cut(np.log10(df["amount"] + 1), bins, include_lowest=True)
amt = df.groupby(b, observed=False)["isFraud"].agg(transactions="count", frauds="sum").reset_index(drop=True)
amt.insert(0, "log10_amount", ((bins[:-1] + bins[1:]) / 2).round(3))
amt.to_csv(APP_DATA + "/amount_distribution.csv", index=False)

# 2) sample file: 300 test-period rows, keeps all columns the app needs (+ isFraud for a demo check)
test = df[df["step"] > 600]
keep = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"]
sample = pd.concat([test[test.isFraud == 1].sample(30, random_state=42), test[test.isFraud == 0].sample(270, random_state=42)])
sample[keep].sample(frac=1, random_state=42).to_csv(APP_DATA + "/sample_transactions.csv", index=False)
print("saved to", APP_DATA)
