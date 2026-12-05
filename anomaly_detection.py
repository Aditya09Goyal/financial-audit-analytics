"""
anomaly_detection.py
--------------------
Two independent detection layers:

1. Rule-based audit checks (explainable, every flag has a human-readable reason)
      R1 Duplicate payment          same vendor + invoice + amount paid more than once
      R2 Unusually high amount      IQR fence AND Z-score vs the vendor's spending baseline
      R3 Suspicious timing          weekend or outside 08:00-20:00
      R4 Approval violation         paid above INR 50,000 without "Approved" status
      R5 Unusual vendor frequency   7-day payment count far above the vendor's past rate

2. Isolation Forest (unsupervised ML) on simple numeric features.
   Historical features only look BACKWARDS in time (no future information / leakage).
   The model is trained on Jan-Aug and evaluated on Sep-Dec (chronological split).

Flags are POTENTIAL audit concerns, not confirmed fraud.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from analytics import format_inr

APPROVAL_THRESHOLD = 50_000
BUSINESS_HOURS = (8, 20)          # 08:00 - 19:59 is normal
IQR_K = 3.0                       # "far out" Tukey fence
Z_THRESHOLD = 3.0
MIN_VENDOR_HISTORY = 15           # vendors with fewer transactions use their category baseline
FREQ_WINDOW_DAYS = 7
FREQ_MIN_COUNT = 6
FREQ_MULTIPLIER = 4.0
FREQ_WARMUP_DAYS = 28             # need ~1 month of history before judging frequency

DEFAULT_CONTAMINATION = 0.04
RANDOM_STATE = 42
TRAIN_END = "2025-08-31"          # chronological split: train Jan-Aug, evaluate Sep-Dec

# Amounts are right-skewed (a few very large payments), so amount features use log values.
ML_FEATURES = ["Log_Amount",              # transaction amount (log)
               "Hour",                    # transaction hour
               "Day_of_Week",             # 0 = Monday ... 6 = Sunday
               "Is_Weekend",              # 1 if Saturday/Sunday
               "Log_Vendor_Hist_Avg",     # historical average vendor payment (log)
               "Log_Amount_vs_Vendor_Avg",  # deviation from the vendor's historical average (log ratio)
               "Vendor_Txn_Count_7D",     # recent vendor payment frequency (last 7 days)
               "Vendor_Freq_Ratio"]       # recent frequency vs the vendor's own past rate

RULE_COLUMNS = {
    "flag_duplicate": "Duplicate payment",
    "flag_high_amount": "Unusually high amount",
    "flag_timing": "Suspicious timing",
    "flag_approval": "Approval violation",
    "flag_frequency": "Unusual vendor frequency",
}


# ---------------------------------------------------------------------------
# Feature engineering (backward-looking only)
# ---------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["Datetime", "Transaction_ID"]).reset_index(drop=True).copy()
    g = df.groupby("Vendor_ID")["Amount"]

    # average of the vendor's PREVIOUS payments (shift(1) excludes the current one)
    prev_sum = g.cumsum() - df["Amount"]
    prev_cnt = g.cumcount()
    df["Vendor_Hist_Avg"] = np.where(prev_cnt > 0, prev_sum / prev_cnt.replace(0, 1), df["Amount"])
    df["Amount_vs_Vendor_Avg"] = df["Amount"] / df["Vendor_Hist_Avg"]

    # number of payments to the same vendor in the last 7 days (including this one)
    df["_one"] = 1
    counts = (df.set_index("Datetime").groupby("Vendor_ID")["_one"]
              .rolling(f"{FREQ_WINDOW_DAYS}D").sum())
    # rolling() returns rows grouped by vendor in time order -> align back by position
    order = df.sort_values(["Vendor_ID", "Datetime", "Transaction_ID"]).index
    df.loc[order, "Vendor_Txn_Count_7D"] = counts.to_numpy()

    # expected 7-day count from the vendor's history BEFORE the current window
    start = df["Datetime"].min().normalize()
    window_start = df["Datetime"] - pd.Timedelta(days=FREQ_WINDOW_DAYS)
    days_hist = (window_start - start).dt.total_seconds() / 86400
    txns_before_window = df.groupby("Vendor_ID").cumcount() + 1 - df["Vendor_Txn_Count_7D"]
    df["Days_History"] = days_hist
    df["Expected_Count_7D"] = np.where(days_hist > 0,
                                       txns_before_window / days_hist.clip(lower=1) * FREQ_WINDOW_DAYS,
                                       np.nan)
    df["Vendor_Freq_Ratio"] = df["Vendor_Txn_Count_7D"] / np.maximum(df["Expected_Count_7D"].fillna(1), 1)

    df["Log_Amount"] = np.log(df["Amount"])
    df["Log_Vendor_Hist_Avg"] = np.log(df["Vendor_Hist_Avg"])
    df["Log_Amount_vs_Vendor_Avg"] = np.log(df["Amount_vs_Vendor_Avg"])
    return df.drop(columns="_one")


# ---------------------------------------------------------------------------
# Rule-based checks
# ---------------------------------------------------------------------------
def check_duplicates(df):
    paid = df["Payment_Status"] == "Paid"
    key = ["Vendor_ID", "Invoice_ID", "Amount"]
    sub = df[paid].sort_values("Datetime")
    occurrence = sub.groupby(key).cumcount()
    first = sub.groupby(key)[["Transaction_ID", "Date"]].transform("first")
    flag = pd.Series(False, index=df.index)
    reason = pd.Series("", index=df.index)
    dup_idx = occurrence[occurrence > 0].index
    flag[dup_idx] = True
    reason[dup_idx] = [
        f"Possible duplicate payment: invoice {df.at[i, 'Invoice_ID']} for {format_inr(df.at[i, 'Amount'])} "
        f"was already paid to this vendor on {first.at[i, 'Date']:%d-%b-%Y} ({first.at[i, 'Transaction_ID']})"
        for i in dup_idx]
    return flag, reason


def amount_baselines(df):
    """Per-vendor (or per-category for small vendors) statistics used by the IQR / Z-score check."""
    def stats(s):
        q1, q3 = s.quantile([0.25, 0.75])
        return pd.Series({"n": len(s), "q1": q1, "q3": q3, "median": s.median(),
                          "mean": s.mean(), "std": s.std(ddof=0)})

    vendor = df.groupby("Vendor_ID")["Amount"].apply(stats).unstack()
    category = df.groupby("Expense_Category")["Amount"].apply(stats).unstack()
    base = vendor.loc[df["Vendor_ID"]].reset_index(drop=True)
    cat = category.loc[df["Expense_Category"]].reset_index(drop=True)
    use_cat = (base["n"] < MIN_VENDOR_HISTORY).to_numpy()
    base[use_cat] = cat[use_cat]
    base.index = df.index
    base["level"] = np.where(use_cat, "category", "vendor")
    return base


def check_high_amount(df):
    b = amount_baselines(df)
    iqr = b["q3"] - b["q1"]
    upper_fence = b["q3"] + IQR_K * iqr
    z = (df["Amount"] - b["mean"]) / b["std"].replace(0, np.nan)
    flag = (df["Amount"] > upper_fence) & (z > Z_THRESHOLD)
    reason = pd.Series("", index=df.index)
    for i in df.index[flag]:
        reason[i] = (f"Unusually high amount: {format_inr(df.at[i, 'Amount'])} is "
                     f"{df.at[i, 'Amount'] / b.at[i, 'median']:.1f}x the {b.at[i, 'level']} median "
                     f"({format_inr(b.at[i, 'median'])}); above IQR fence {format_inr(upper_fence[i])}, "
                     f"Z-score {z[i]:.1f}")
    return flag, reason, z


def check_timing(df):
    weekend = df["Is_Weekend"] == 1
    after_hours = (df["Hour"] < BUSINESS_HOURS[0]) | (df["Hour"] >= BUSINESS_HOURS[1])
    flag = weekend | after_hours
    reason = pd.Series("", index=df.index)
    reason[weekend & ~after_hours] = "Suspicious timing: processed on a " + df.loc[weekend & ~after_hours, "Day_Name"]
    reason[after_hours & ~weekend] = ("Suspicious timing: processed at " + df.loc[after_hours & ~weekend, "Time"]
                                      + " (outside 08:00-20:00)")
    both = weekend & after_hours
    reason[both] = ("Suspicious timing: processed on a " + df.loc[both, "Day_Name"] + " at "
                    + df.loc[both, "Time"])
    return flag, reason


def check_approval(df):
    flag = ((df["Amount"] > APPROVAL_THRESHOLD) & (df["Payment_Status"] == "Paid")
            & (df["Approval_Status"] != "Approved"))
    reason = pd.Series("", index=df.index)
    reason[flag] = [f"Approval violation: {format_inr(a)} paid with approval status '{s}' "
                    f"(approval required above {format_inr(APPROVAL_THRESHOLD)})"
                    for a, s in zip(df.loc[flag, "Amount"], df.loc[flag, "Approval_Status"])]
    return flag, reason


def check_frequency(df):
    expected = df["Expected_Count_7D"]
    enough_history = df["Days_History"] >= FREQ_WARMUP_DAYS
    threshold = np.maximum(FREQ_MIN_COUNT, FREQ_MULTIPLIER * expected.fillna(0))
    flag = enough_history & (df["Vendor_Txn_Count_7D"] >= threshold)
    reason = pd.Series("", index=df.index)
    reason[flag] = [f"Unusual vendor frequency: {int(c)} payments to this vendor in 7 days vs "
                    f"~{e:.1f} expected from its history"
                    for c, e in zip(df.loc[flag, "Vendor_Txn_Count_7D"], df.loc[flag, "Expected_Count_7D"])]
    return flag, reason


def run_rule_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Adds flag_* columns, a Z_Score column and a combined Rule_Reasons column."""
    df = df.copy()
    reasons = []
    df["flag_duplicate"], r = check_duplicates(df); reasons.append(r)
    df["flag_high_amount"], r, df["Z_Score"] = check_high_amount(df); reasons.append(r)
    df["flag_timing"], r = check_timing(df); reasons.append(r)
    df["flag_approval"], r = check_approval(df); reasons.append(r)
    df["flag_frequency"], r = check_frequency(df); reasons.append(r)
    combined = pd.concat(reasons, axis=1)
    df["Rule_Reasons"] = combined.apply(lambda row: " | ".join([x for x in row if x]), axis=1)
    df["Rules_Triggered"] = df[list(RULE_COLUMNS)].sum(axis=1)
    return df


# ---------------------------------------------------------------------------
# Isolation Forest
# ---------------------------------------------------------------------------
def train_isolation_forest(df: pd.DataFrame, contamination: float = DEFAULT_CONTAMINATION):
    """Train on the chronological training window, score every transaction."""
    train_mask = df["Datetime"] <= pd.Timestamp(TRAIN_END) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    X = df[ML_FEATURES].astype(float)
    model = IsolationForest(n_estimators=200, contamination=contamination,
                            random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X[train_mask])

    df = df.copy()
    df["Split"] = np.where(train_mask, "Train", "Test")
    # score_samples: lower = more abnormal. Flip the sign so that higher = more anomalous.
    df["ML_Anomaly_Score"] = -model.score_samples(X)
    df["ML_Anomaly"] = (model.predict(X) == -1).astype(int)

    train_scores = df.loc[train_mask, "ML_Anomaly_Score"]
    info = {"contamination": contamination, "n_train": int(train_mask.sum()),
            "n_test": int((~train_mask).sum()), "score_median": float(train_scores.median()),
            "score_max": float(train_scores.max()), "features": ML_FEATURES}
    return df, model, info


def evaluate(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),          # [[TN, FP], [FN, TP]]
        "support_anomalies": int(np.sum(y_true)),
        "n": int(len(y_true)),
    }


def detect_anomalies(clean_df: pd.DataFrame, contamination: float = DEFAULT_CONTAMINATION):
    df = build_features(clean_df)
    df = run_rule_checks(df)
    df, model, info = train_isolation_forest(df, contamination)
    return df, model, info


if __name__ == "__main__":
    from generate_dataset import RAW_CSV
    from data_processing import clean_transactions
    raw = pd.read_csv(RAW_CSV)
    clean, _ = clean_transactions(raw)
    out, _, meta = detect_anomalies(clean)
    print({k: int(out[k].sum()) for k in RULE_COLUMNS})
    print("ML anomalies:", int(out["ML_Anomaly"].sum()), meta)
