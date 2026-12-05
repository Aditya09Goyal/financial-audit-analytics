"""
risk_scoring.py
---------------
Combines rule findings and the Isolation Forest score into one 0-100 risk score.

    Duplicate payment            30 points
    Missing required approval    30 points
    Unusually high amount        20 points
    Unusual vendor frequency     15 points
    Suspicious timing             5 points
    ML anomaly score         up to 20 points
    ------------------------------------------
    Final score capped at 100

    Low 0-29 | Medium 30-59 | High 60-100

The score is an INVESTIGATION PRIORITY (what to look at first), not a fraud probability.
The weights are illustrative and would be agreed with the audit team in a real setting.
Duplicate payments and approval violations get 30 (not 25) so that one confirmed control
breach on its own is already "Medium" priority instead of falling into "Low".
"""

import numpy as np
import pandas as pd

from anomaly_detection import (
    RULE_COLUMNS,
    detect_anomalies,
    evaluate,
    DEFAULT_CONTAMINATION,
)
from data_processing import clean_transactions
from generate_dataset import GROUND_TRUTH_CSV, RAW_CSV, ensure_data

RULE_WEIGHTS = {
    "flag_duplicate": 30,
    "flag_approval": 30,
    "flag_high_amount": 20,
    "flag_frequency": 15,
    "flag_timing": 5,
}
ML_MAX_POINTS = 20
RISK_BINS = [-1, 29, 59, 100]
RISK_LABELS = ["Low", "Medium", "High"]


def ml_points(scores: pd.Series, score_median: float, score_max: float) -> pd.Series:
    """0 points at (or below) the typical training score, rising linearly to 20 at the most
    anomalous training score. Scores above the training max are capped at 20."""
    scaled = (scores - score_median) / (score_max - score_median)
    return (scaled.clip(0, 1) * ML_MAX_POINTS).round(1)


def score_transactions(df: pd.DataFrame, ml_info: dict) -> pd.DataFrame:
    df = df.copy()
    df["Rule_Points"] = sum(df[col].astype(int) * w for col, w in RULE_WEIGHTS.items())
    df["ML_Points"] = ml_points(
        df["ML_Anomaly_Score"], ml_info["score_median"], ml_info["score_max"]
    )
    df["Risk_Score"] = (
        np.minimum(df["Rule_Points"] + df["ML_Points"], 100).round(0).astype(int)
    )
    df["Risk_Level"] = pd.cut(
        df["Risk_Score"], bins=RISK_BINS, labels=RISK_LABELS
    ).astype(str)
    df["Is_Flagged"] = ((df["Rules_Triggered"] > 0) | (df["ML_Anomaly"] == 1)).astype(
        int
    )

    ml_reason = np.where(
        df["ML_Anomaly"] == 1,
        "ML: Isolation Forest marked this as a statistical outlier (score "
        + df["ML_Anomaly_Score"].round(3).astype(str)
        + ")",
        "",
    )
    df["Reasons"] = [
        " | ".join([x for x in (r, m) if x])
        for r, m in zip(df["Rule_Reasons"], ml_reason)
    ]
    return df


def evaluation_report(df: pd.DataFrame) -> dict:
    """Compare ML-only, rules-only and hybrid results against the synthetic labels.
    Uses only the TEST period (Sep-Dec), which the Isolation Forest never saw during training.
    """
    test = df[df["Split"] == "Test"]
    y = test["Is_Anomaly"]
    methods = {
        "Isolation Forest (ML only)": test["ML_Anomaly"],
        "Rule-based checks only": (test["Rules_Triggered"] > 0).astype(int),
        "Hybrid (rules OR ML)": test["Is_Flagged"],
    }
    results = {name: evaluate(y, pred) for name, pred in methods.items()}

    # recall per injected anomaly type (whole year) - shows what each layer is good at
    anomalies = df[df["Is_Anomaly"] == 1]
    by_type = (
        anomalies.groupby("Anomaly_Type")
        .agg(
            Count=("Transaction_ID", "size"),
            ML_Recall=("ML_Anomaly", "mean"),
            Rules_Recall=("Rules_Triggered", lambda s: (s > 0).mean()),
            Hybrid_Recall=("Is_Flagged", "mean"),
        )
        .round(2)
        .reset_index()
    )

    # how well the risk score prioritises: share of real anomalies in each risk level (flagged only)
    flagged = test[test["Is_Flagged"] == 1]
    by_level = (
        flagged.groupby("Risk_Level")["Is_Anomaly"]
        .agg(Flagged="size", True_Anomalies="sum")
        .reindex(["High", "Medium", "Low"])
        .fillna(0)
        .astype(int)
        .reset_index()
    )
    by_level["Hit_Rate"] = (
        by_level["True_Anomalies"] / by_level["Flagged"].replace(0, np.nan)
    ).round(2)
    return {
        "methods": results,
        "recall_by_type": by_type,
        "risk_level_hit_rate": by_level,
        "test_period": f"{test['Date'].min():%d-%b-%Y} to {test['Date'].max():%d-%b-%Y}",
        "n_test": int(len(test)),
    }


def run_pipeline(contamination: float = DEFAULT_CONTAMINATION) -> dict:
    """Full pipeline: raw CSV -> clean -> features -> rules -> Isolation Forest -> risk score -> evaluation."""
    ensure_data()
    raw = pd.read_csv(RAW_CSV)
    clean, quality = clean_transactions(raw)
    detected, model, ml_info = detect_anomalies(clean, contamination)
    scored = score_transactions(detected, ml_info)

    # labels are joined ONLY after detection, purely for evaluation
    labels = pd.read_csv(GROUND_TRUTH_CSV)
    scored = scored.merge(labels, on="Transaction_ID", how="left")
    scored["Is_Anomaly"] = scored["Is_Anomaly"].fillna(0).astype(int)
    scored["Anomaly_Type"] = scored["Anomaly_Type"].fillna("None")

    return {
        "data": scored,
        "quality": quality,
        "ml_info": ml_info,
        "model": model,
        "evaluation": evaluation_report(scored),
    }


if __name__ == "__main__":
    out = run_pipeline()
    d = out["data"]
    print("Flagged:", int(d["Is_Flagged"].sum()), "of", len(d))
    print(d["Risk_Level"].value_counts().to_string())
    print("Rule flags:", {RULE_COLUMNS[c]: int(d[c].sum()) for c in RULE_COLUMNS})
    ev = out["evaluation"]
    print(
        "\nEvaluation on test period",
        ev["test_period"],
        f"({ev['n_test']} transactions)",
    )
    for name, m in ev["methods"].items():
        print(
            f"  {name:32s} precision={m['precision']:.3f} recall={m['recall']:.3f} "
            f"f1={m['f1']:.3f} cm={m['confusion_matrix']}"
        )
    print(ev["recall_by_type"].to_string(index=False))
    print(ev["risk_level_hit_rate"].to_string(index=False))
