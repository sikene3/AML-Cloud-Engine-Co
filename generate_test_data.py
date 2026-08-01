import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

N = 50_000
SUSPICIOUS_FRAC = 0.015

TRANSACTION_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]
TYPE_WEIGHTS = [0.25, 0.25, 0.20, 0.15, 0.15]

step = np.random.randint(1, 745, size=N)
tx_type = np.random.choice(TRANSACTION_TYPES, size=N, p=TYPE_WEIGHTS)

oldbalanceOrg = np.zeros(N)
oldbalanceDest = np.zeros(N)
amount = np.zeros(N)

is_outgoing = np.isin(tx_type, ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"])
is_incoming = tx_type == "CASH_IN"
has_destination = np.isin(tx_type, ["TRANSFER", "CASH_OUT"])

oldbalanceOrg[is_outgoing] = np.round(
    np.random.lognormal(mean=10.0, sigma=1.5, size=is_outgoing.sum()), 2
)
oldbalanceOrg[is_incoming] = np.round(
    np.random.lognormal(mean=9.0, sigma=1.2, size=is_incoming.sum()), 2
)

oldbalanceDest[has_destination] = np.round(
    np.random.lognormal(mean=9.5, sigma=1.8, size=has_destination.sum()), 2
)

amount[tx_type == "PAYMENT"] = np.round(
    np.random.lognormal(mean=4.5, sigma=1.0, size=(tx_type == "PAYMENT").sum()), 2
)
amount[tx_type == "TRANSFER"] = np.round(
    np.random.lognormal(mean=7.5, sigma=1.5, size=(tx_type == "TRANSFER").sum()), 2
)
amount[tx_type == "CASH_OUT"] = np.round(
    np.random.lognormal(mean=7.0, sigma=1.6, size=(tx_type == "CASH_OUT").sum()), 2
)
amount[tx_type == "DEBIT"] = np.round(
    np.random.lognormal(mean=3.5, sigma=0.8, size=(tx_type == "DEBIT").sum()), 2
)
amount[tx_type == "CASH_IN"] = np.round(
    np.random.lognormal(mean=6.5, sigma=1.3, size=(tx_type == "CASH_IN").sum()), 2
)

amount = np.minimum(amount, oldbalanceOrg * 0.95)

newbalanceOrig = np.zeros(N)
newbalanceDest = np.zeros(N)

newbalanceOrig[is_outgoing] = np.round(oldbalanceOrg[is_outgoing] - amount[is_outgoing], 2)
newbalanceOrig[is_incoming] = np.round(oldbalanceOrg[is_incoming] + amount[is_incoming], 2)

newbalanceDest[has_destination] = np.round(
    oldbalanceDest[has_destination] + amount[has_destination], 2
)

n_suspicious = int(N * SUSPICIOUS_FRAC)
suspicious_idx = np.random.choice(N, size=n_suspicious, replace=False)

suspicious_patterns = np.random.choice(
    ["empty_origin", "overdraft", "massive_transfer", "round_large_amount"],
    size=n_suspicious,
    p=[0.35, 0.20, 0.30, 0.15],
)

for i, pattern in zip(suspicious_idx, suspicious_patterns):
    if pattern == "empty_origin":
        tx_type[i] = np.random.choice(["TRANSFER", "CASH_OUT"])
        oldbalanceOrg[i] = round(np.random.lognormal(mean=11.0, sigma=1.0), 2)
        amount[i] = oldbalanceOrg[i]
        newbalanceOrig[i] = 0.0
        oldbalanceDest[i] = round(np.random.lognormal(mean=8.0, sigma=1.5), 2)
        newbalanceDest[i] = round(oldbalanceDest[i] + amount[i], 2)

    elif pattern == "overdraft":
        tx_type[i] = np.random.choice(["TRANSFER", "CASH_OUT"])
        oldbalanceOrg[i] = round(np.random.lognormal(mean=8.0, sigma=1.0), 2)
        amount[i] = round(oldbalanceOrg[i] * np.random.uniform(1.5, 5.0), 2)
        newbalanceOrig[i] = round(oldbalanceOrg[i] - amount[i], 2)
        oldbalanceDest[i] = round(np.random.lognormal(mean=9.0, sigma=1.5), 2)
        newbalanceDest[i] = round(oldbalanceDest[i] + amount[i], 2)

    elif pattern == "massive_transfer":
        tx_type[i] = "TRANSFER"
        oldbalanceOrg[i] = round(np.random.lognormal(mean=12.0, sigma=0.8), 2)
        amount[i] = round(np.random.lognormal(mean=11.5, sigma=0.5), 2)
        amount[i] = min(amount[i], oldbalanceOrg[i] * 0.98)
        newbalanceOrig[i] = round(oldbalanceOrg[i] - amount[i], 2)
        oldbalanceDest[i] = round(np.random.lognormal(mean=7.0, sigma=1.5), 2)
        newbalanceDest[i] = round(oldbalanceDest[i] + amount[i], 2)

    elif pattern == "round_large_amount":
        tx_type[i] = np.random.choice(["TRANSFER", "CASH_OUT"])
        oldbalanceOrg[i] = round(np.random.lognormal(mean=11.0, sigma=1.0), 2)
        amount[i] = round(np.random.choice([100_000, 200_000, 500_000, 1_000_000]), 2)
        amount[i] = min(amount[i], oldbalanceOrg[i])
        newbalanceOrig[i] = round(oldbalanceOrg[i] - amount[i], 2)
        oldbalanceDest[i] = round(np.random.lognormal(mean=8.0, sigma=1.5), 2)
        newbalanceDest[i] = round(oldbalanceDest[i] + amount[i], 2)

df = pd.DataFrame({
    "step": step,
    "type": tx_type,
    "amount": amount,
    "oldbalanceOrg": oldbalanceOrg,
    "newbalanceOrig": newbalanceOrig,
    "oldbalanceDest": oldbalanceDest,
    "newbalanceDest": newbalanceDest,
})

output_path = Path(__file__).resolve().parent / "aml_large_test_data.csv"
df.to_csv(output_path, index=False)

print(f"Generated {N:,} rows ({n_suspicious} suspicious, {SUSPICIOUS_FRAC*100:.1f}%)")
print(f"Saved to: {output_path}")
print(f"File size: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print(f"\nType distribution:\n{df['type'].value_counts().to_string()}")
print(f"\nAmount stats:\n{df['amount'].describe().to_string()}")
