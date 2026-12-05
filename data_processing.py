"""
data_processing.py
------------------
Cleans the raw transaction export with Pandas and NumPy.

Key audit-specific decision:
    * ACCIDENTAL duplicate RECORDS (the exact same row exported twice, same Transaction_ID)
      are removed - they are a data problem.
    * Duplicate PAYMENTS (different Transaction_IDs paying the same vendor + invoice + amount)
      are KEPT - they are audit evidence and are flagged later by the rules engine.
"""

import numpy as np
import pandas as pd

TEXT_COLUMNS = [
    "Vendor_ID",
    "Vendor_Name",
    "Invoice_ID",
    "Department",
    "Expense_Category",
    "Payment_Method",
    "Approval_Status",
    "Payment_Status",
]

# canonical spellings for categorical columns (keys are lower-case)
CANONICAL = {
    "Department": {
        "finance": "Finance",
        "hr": "HR",
        "it": "IT",
        "operations": "Operations",
        "procurement": "Procurement",
        "marketing": "Marketing",
        "administration": "Administration",
    },
    "Payment_Method": {
        "neft": "NEFT",
        "rtgs": "RTGS",
        "upi": "UPI",
        "cheque": "Cheque",
        "corporate card": "Corporate Card",
    },
    "Approval_Status": {
        "approved": "Approved",
        "pending": "Pending",
        "rejected": "Rejected",
        "not required": "Not Required",
    },
    "Payment_Status": {"paid": "Paid", "pending": "Pending", "cancelled": "Cancelled"},
}


def data_quality_summary(df: pd.DataFrame) -> dict:
    """Simple data-quality snapshot used before and after cleaning."""
    amount = pd.to_numeric(df["Amount"], errors="coerce")
    nonstandard = 0
    for col, mapping in CANONICAL.items():
        vals = df[col].dropna().astype(str)
        nonstandard += int((~vals.isin(list(mapping.values()) + ["Unknown"])).sum())
    iso_date = pd.to_datetime(
        df["Date"].astype(str), format="%Y-%m-%d", errors="coerce"
    )
    return {
        "Rows": int(len(df)),
        "Exact duplicate records": int(df.duplicated().sum()),
        "Missing values (all columns)": int(df.isna().sum().sum()),
        "Invalid amounts (missing / zero / negative)": int(
            (amount.isna() | (amount <= 0)).sum()
        ),
        "Non-standard category labels": nonstandard,
        "Dates not in YYYY-MM-DD format": int(iso_date.isna().sum()),
        "Times not in HH:MM:SS format": int(
            (df["Time"].astype(str).str.len() != 8).sum()
        ),
    }


def _standardize_text(df: pd.DataFrame) -> pd.DataFrame:
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"": pd.NA})
    for col, mapping in CANONICAL.items():
        df[col] = df[col].str.lower().map(mapping).fillna(df[col])
    return df


def _parse_dates_and_times(df: pd.DataFrame) -> pd.DataFrame:
    date_str = df["Date"].astype(str).str.strip()
    parsed = pd.to_datetime(date_str, format="%Y-%m-%d", errors="coerce")
    alt = pd.to_datetime(
        date_str, format="%d/%m/%Y", errors="coerce"
    )  # Indian DD/MM/YYYY exports
    df["Date"] = parsed.fillna(alt)

    time_str = df["Time"].astype(str).str.strip()
    time_str = np.where(time_str.str.len() == 5, time_str + ":00", time_str)
    df["Time"] = pd.to_datetime(
        pd.Series(time_str, index=df.index), format="%H:%M:%S", errors="coerce"
    ).dt.strftime("%H:%M:%S")
    return df


def _fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing Department / Category with the vendor's most common value."""
    for col in ["Department", "Expense_Category"]:
        vendor_mode = (
            df.dropna(subset=[col])
            .groupby("Vendor_ID")[col]
            .agg(lambda s: s.value_counts().index[0])
        )
        df[col] = df[col].fillna(df["Vendor_ID"].map(vendor_mode)).fillna("Unknown")
    df["Payment_Method"] = df["Payment_Method"].fillna("Unknown")
    return df


def clean_transactions(raw: pd.DataFrame):
    """Return (clean_df, report). report holds before/after quality summaries and step counts."""
    df = raw.copy()
    df.columns = [c.strip() for c in df.columns]
    before = data_quality_summary(df)
    steps = {}

    # 1. remove accidental duplicate records (identical rows incl. Transaction_ID)
    n0 = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="Transaction_ID", keep="first")
    steps["Accidental duplicate records removed"] = n0 - len(df)

    # 2. standardise categorical text
    df = _standardize_text(df)

    # 3. dates and times
    df = _parse_dates_and_times(df)
    bad_dt = df["Date"].isna() | df["Time"].isna()
    steps["Rows with unparseable date/time removed"] = int(bad_dt.sum())
    df = df[~bad_dt]

    # 4. invalid amounts - cannot be audited without a valid positive amount
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    invalid = df["Amount"].isna() | (df["Amount"] <= 0)
    steps["Invalid amounts removed (missing / zero / negative)"] = int(invalid.sum())
    invalid_records = df[invalid].copy()
    df = df[~invalid].copy()
    df["Amount"] = df["Amount"].round(2)

    # 5. missing categorical values
    steps["Missing values filled"] = int(
        df[["Department", "Expense_Category", "Payment_Method"]].isna().sum().sum()
    )
    df = _fill_missing(df)

    # 6. helper columns used throughout the project
    df["Datetime"] = pd.to_datetime(
        df["Date"].dt.strftime("%Y-%m-%d") + " " + df["Time"]
    )
    df["Month"] = df["Date"].dt.strftime("%Y-%m")
    df["Hour"] = df["Datetime"].dt.hour
    df["Day_of_Week"] = df["Date"].dt.day_of_week  # 0 = Monday
    df["Day_Name"] = df["Date"].dt.day_name()
    df["Is_Weekend"] = (df["Day_of_Week"] >= 5).astype(int)

    for col in TEXT_COLUMNS:
        df[col] = df[col].astype(str)
    df = df.sort_values(["Datetime", "Transaction_ID"]).reset_index(drop=True)

    after = data_quality_summary(df[raw.columns.str.strip()])
    report = {
        "before": before,
        "after": after,
        "steps": steps,
        "invalid_records": invalid_records,
    }
    return df, report


def quality_table(report: dict) -> pd.DataFrame:
    """Before/after comparison as a small DataFrame (for the notebook and dashboard)."""
    return pd.DataFrame(
        {"Before cleaning": report["before"], "After cleaning": report["after"]}
    )


if __name__ == "__main__":
    from generate_dataset import RAW_CSV

    raw_df = pd.read_csv(RAW_CSV)
    clean, rep = clean_transactions(raw_df)
    print(quality_table(rep).to_string())
    print()
    for k, v in rep["steps"].items():
        print(f"{k}: {v}")
