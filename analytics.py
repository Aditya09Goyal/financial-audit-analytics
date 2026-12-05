"""
analytics.py
------------
SQLite + SQL analytics layer.

* build_database()  -> writes cleaned transactions and master tables into data/financial.db
* run_query(name)   -> runs one named query from sql/analytics_queries.sql
* kpis()            -> headline numbers used by the dashboard and the notebook
"""

import re
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "financial.db"
SQL_FILE = ROOT / "sql" / "analytics_queries.sql"

DB_COLUMNS = [
    "Transaction_ID",
    "Date",
    "Time",
    "Vendor_ID",
    "Vendor_Name",
    "Invoice_ID",
    "Department",
    "Expense_Category",
    "Amount",
    "Payment_Method",
    "Approval_Status",
    "Payment_Status",
    "Month",
    "Hour",
    "Day_Name",
    "Is_Weekend",
]


def build_database(
    clean_df: pd.DataFrame,
    vendors: pd.DataFrame,
    departments: pd.DataFrame,
    db_path: Path = DB_PATH,
) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tx = clean_df[DB_COLUMNS].copy()
    tx["Date"] = tx["Date"].dt.strftime("%Y-%m-%d")
    # closing() makes sure the database file is closed properly after use
    with closing(sqlite3.connect(db_path)) as conn:
        tx.to_sql("transactions", conn, if_exists="replace", index=False)
        vendors.to_sql("vendors", conn, if_exists="replace", index=False)
        departments.to_sql("departments", conn, if_exists="replace", index=False)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_tx_vendor ON transactions(Vendor_ID)"
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_tx_month ON transactions(Month)")
        conn.commit()


def load_queries(sql_file: Path = SQL_FILE) -> dict:
    """Parse the .sql file. Each query starts with a line like:  -- name: monthly_trend"""
    text = sql_file.read_text(encoding="utf-8")
    parts = re.split(r"^--\s*name:\s*(\w+)\s*$", text, flags=re.MULTILINE)
    queries = {}
    for i in range(1, len(parts), 2):
        body = parts[i + 1].strip().rstrip(";")
        queries[parts[i]] = body
    return queries


def run_query(name: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    sql = load_queries()[name]
    with closing(sqlite3.connect(db_path)) as conn:
        return pd.read_sql_query(sql, conn)


def run_all_queries(db_path: Path = DB_PATH) -> dict:
    with closing(sqlite3.connect(db_path)) as conn:
        return {
            name: pd.read_sql_query(sql, conn) for name, sql in load_queries().items()
        }


def kpis(df: pd.DataFrame) -> dict:
    """Headline financial KPIs (computed in pandas on the cleaned data)."""
    return {
        "total_value": float(df["Amount"].sum()),
        "total_count": int(len(df)),
        "average": float(df["Amount"].mean()),
        "median": float(df["Amount"].median()),
    }


# ---------------------------------------------------------------------------
# INR formatting helpers (Indian digit grouping: 12,34,567)
# ---------------------------------------------------------------------------
def format_inr(value: float, decimals: int = 0) -> str:
    neg = value < 0
    value = abs(value)
    whole = int(round(value)) if decimals == 0 else int(value)
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        head = ",".join(
            [head[max(i - 2, 0) : i] for i in range(len(head), 0, -2)][::-1]
        )
        s = f"{head},{tail}"
    if decimals:
        s += f"{value - whole:.{decimals}f}"[1:]
    return f"{'-' if neg else ''}₹{s}"


def format_inr_short(value: float) -> str:
    """₹ in Crore / Lakh, e.g. ₹12.45 Cr or ₹3.20 L."""
    if abs(value) >= 1e7:
        return f"₹{value / 1e7:,.2f} Cr"
    if abs(value) >= 1e5:
        return f"₹{value / 1e5:,.2f} L"
    return format_inr(value)


if __name__ == "__main__":
    for qname, result in run_all_queries().items():
        print(f"\n=== {qname} ===")
        print(result.head(10).to_string(index=False))
