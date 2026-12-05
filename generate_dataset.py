"""
generate_dataset.py
-------------------
Creates a SYNTHETIC corporate financial transaction dataset (INR, Jan-Dec 2025).

Outputs (in ./data):
    transactions.csv  -> raw transactions, intentionally a little "dirty"
                         (missing values, mixed formats, accidental duplicate rows)
    ground_truth.csv  -> hidden anomaly labels, used ONLY for model evaluation
    financial.db      -> SQLite database (cleaned transactions + vendor and
                         department master tables) for SQL analysis

All data is fictional. Vendor names are made up and do not refer to real companies.

Run:  python generate_dataset.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
YEAR = 2025
DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_CSV = DATA_DIR / "transactions.csv"
GROUND_TRUTH_CSV = DATA_DIR / "ground_truth.csv"
DB_PATH = DATA_DIR / "financial.db"

APPROVAL_THRESHOLD = 50_000  # illustrative INR policy threshold

N_NORMAL = 9_560

# ---------------------------------------------------------------------------
# Master data
# ---------------------------------------------------------------------------
# category: (typical amount in INR, {department: weight})
CATEGORIES = {
    "Software & Licenses": (45_000, {"IT": 0.85, "Finance": 0.05, "Marketing": 0.10}),
    "IT Hardware": (80_000, {"IT": 0.90, "Administration": 0.10}),
    "Cloud & Hosting": (60_000, {"IT": 1.00}),
    "Office Supplies": (
        6_000,
        {"Administration": 0.70, "HR": 0.10, "Finance": 0.10, "Operations": 0.10},
    ),
    "Facilities & Maintenance": (25_000, {"Administration": 0.70, "Operations": 0.30}),
    "Utilities": (40_000, {"Administration": 0.80, "Operations": 0.20}),
    "Travel & Accommodation": (
        18_000,
        {
            "Marketing": 0.25,
            "Operations": 0.20,
            "Procurement": 0.20,
            "Finance": 0.15,
            "HR": 0.10,
            "IT": 0.10,
        },
    ),
    "Consulting & Professional Fees": (
        120_000,
        {"Finance": 0.45, "Procurement": 0.25, "IT": 0.30},
    ),
    "Marketing & Advertising": (75_000, {"Marketing": 1.00}),
    "Training & Development": (30_000, {"HR": 0.80, "IT": 0.20}),
    "Recruitment Services": (55_000, {"HR": 1.00}),
    "Logistics & Freight": (35_000, {"Operations": 0.80, "Procurement": 0.20}),
    "Raw Materials": (150_000, {"Procurement": 0.70, "Operations": 0.30}),
    "Audit & Legal Fees": (90_000, {"Finance": 1.00}),
    "Catering & Events": (
        15_000,
        {"HR": 0.50, "Marketing": 0.40, "Administration": 0.10},
    ),
}

# Fictional vendor names grouped by category
VENDOR_NAMES = {
    "Software & Licenses": [
        "Nimbus Softworks Pvt Ltd",
        "Codevista Technologies",
        "Bytecraft Solutions LLP",
        "Pixelgrid Software",
    ],
    "IT Hardware": [
        "Silicon Ridge Traders",
        "Kavach Computer Systems",
        "Deccan Digital Hardware",
    ],
    "Cloud & Hosting": [
        "Skyvault Cloud Services",
        "Stratonet Hosting Pvt Ltd",
        "Cirrus Datacenters India",
    ],
    "Office Supplies": [
        "Shree Ganesh Stationers",
        "Paperleaf Office Mart",
        "Sundaram Office Needs",
        "Quickdesk Supplies",
        "Modern Stationery House",
    ],
    "Facilities & Maintenance": [
        "Sparkle Facility Services",
        "Urban Fixit Maintenance",
        "Greenleaf Housekeeping",
        "Prime Buildcare Services",
    ],
    "Utilities": [
        "Metro Power Distribution",
        "Jaldhara Water Works",
        "Swift Broadband Networks",
    ],
    "Travel & Accommodation": [
        "Safar Ease Travels",
        "Comfort Stay Hotels",
        "Skyline Air Ticketing",
        "Roadways Cab Services",
        "Heritage Inn Group",
    ],
    "Consulting & Professional Fees": [
        "Mehta & Iyer Consulting",
        "Vertex Advisory LLP",
        "Kapoor Strategy Partners",
        "Insightbridge Consultants",
    ],
    "Marketing & Advertising": [
        "Brandwave Media",
        "Adorbit Digital",
        "Spotlight Events & Ads",
        "Printpoint Publicity",
    ],
    "Training & Development": [
        "Skillforge Academy",
        "Learnsphere Training",
        "Mentora Corporate Learning",
    ],
    "Recruitment Services": [
        "Talentbridge Placements",
        "Hirewell Staffing",
        "Peoplefirst HR Services",
    ],
    "Logistics & Freight": [
        "Rapidmove Logistics",
        "Bharat Cargo Carriers",
        "Swiftline Freight",
        "Coastal Shipping Agency",
    ],
    "Raw Materials": [
        "Jamshedpur Steel Traders",
        "Rathi Polymers",
        "Narmada Chemicals",
        "Shakti Metal Industries",
    ],
    "Audit & Legal Fees": [
        "Rao & Associates Chartered Accountants",
        "Lexpoint Legal LLP",
        "Desai Law Chambers",
    ],
    "Catering & Events": [
        "Annapurna Caterers",
        "Tasty Bites Corporate Catering",
        "Utsav Event Planners",
    ],
}

CITIES = [
    "Mumbai",
    "Bengaluru",
    "Delhi",
    "Pune",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Ahmedabad",
    "Noida",
    "Jaipur",
]

DEPARTMENTS = [
    "Finance",
    "HR",
    "IT",
    "Operations",
    "Procurement",
    "Marketing",
    "Administration",
]

# Relative monthly activity (financial-year-end rush in March, festive season in Oct/Nov)
MONTH_WEIGHTS = {
    1: 0.95,
    2: 0.95,
    3: 1.30,
    4: 0.90,
    5: 0.95,
    6: 0.95,
    7: 1.00,
    8: 1.00,
    9: 1.05,
    10: 1.20,
    11: 1.15,
    12: 0.90,
}


def build_vendor_master(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    vid = 1
    for category, names in VENDOR_NAMES.items():
        base = CATEGORIES[category][0]
        for name in names:
            rows.append(
                {
                    "Vendor_ID": f"V{vid:03d}",
                    "Vendor_Name": name,
                    "Primary_Category": category,
                    "City": rng.choice(CITIES),
                    "Vendor_Since": int(rng.integers(2012, 2024)),
                    # hidden generator parameters (not written to the DB)
                    "typical_amount": base * float(rng.lognormal(0, 0.30)),
                    "activity": float(rng.lognormal(0, 0.70)),
                }
            )
            vid += 1
    return pd.DataFrame(rows)


def build_department_master(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Illustrative annual budgets (some departments slightly over budget)."""
    budget_factor = {
        "Finance": 1.06,
        "HR": 0.94,
        "IT": 1.10,
        "Operations": 1.02,
        "Procurement": 1.08,
        "Marketing": 0.92,
        "Administration": 1.15,
    }
    spend = clean_df.groupby("Department")["Amount"].sum()
    rows = []
    for dept in DEPARTMENTS:
        budget = round(spend.get(dept, 0) * budget_factor[dept] / 1_000_000) * 1_000_000
        rows.append(
            {
                "Department": dept,
                "Cost_Center": f"CC-{dept[:3].upper()}-01",
                "Annual_Budget": float(budget),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Helpers for random dates / times
# ---------------------------------------------------------------------------
def _business_days(year: int) -> pd.DatetimeIndex:
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    return days[days.day_of_week < 5]


def _weekend_days(year: int) -> pd.DatetimeIndex:
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    return days[days.day_of_week >= 5]


def random_business_dates(rng, n, year=YEAR):
    days = _business_days(year)
    w = np.array(
        [MONTH_WEIGHTS[d.month] * (1.35 if d.day >= 25 else 1.0) for d in days]
    )
    return days[rng.choice(len(days), size=n, p=w / w.sum())]


def random_business_times(rng, n):
    # office hours 09:00-18:59, with peaks late morning and mid afternoon
    hours = rng.choice(
        np.arange(9, 19), size=n, p=np.array([6, 10, 12, 11, 7, 9, 11, 12, 10, 6]) / 94
    )
    return hours, rng.integers(0, 60, n), rng.integers(0, 60, n)


def _fmt_time(h, m, s):
    return [f"{a:02d}:{b:02d}:{c:02d}" for a, b, c in zip(h, m, s)]


def _payment_method(rng, amount, category):
    if category == "Travel & Accommodation":
        return rng.choice(["Corporate Card", "UPI", "NEFT"], p=[0.65, 0.15, 0.20])
    if amount > 200_000:
        return rng.choice(["RTGS", "NEFT"], p=[0.70, 0.30])
    if amount > APPROVAL_THRESHOLD:
        return rng.choice(["NEFT", "RTGS", "Cheque"], p=[0.70, 0.10, 0.20])
    return rng.choice(
        ["NEFT", "UPI", "Corporate Card", "Cheque"], p=[0.40, 0.25, 0.25, 0.10]
    )


def _normal_statuses(rng, amount):
    """Statuses that follow company policy (no control breaches)."""
    r = rng.random()
    if amount > APPROVAL_THRESHOLD:
        if r < 0.03:
            return "Pending", "Pending"  # awaiting approval, not yet paid
        if r < 0.04:
            return "Rejected", "Cancelled"
        return "Approved", ("Paid" if rng.random() < 0.95 else "Pending")
    if r < 0.03:
        return "Pending", "Pending"
    if r < 0.045:
        return "Rejected", "Cancelled"
    if r < 0.15:
        return "Approved", "Paid"
    return "Not Required", ("Paid" if rng.random() < 0.97 else "Pending")


def _pick_department(rng, category):
    depts = CATEGORIES[category][1]
    return rng.choice(
        list(depts.keys()), p=np.array(list(depts.values())) / sum(depts.values())
    )


def _make_row(rng, vendor, date, time_str, amount=None, approval=None, payment=None):
    category = vendor["Primary_Category"]
    if amount is None:
        amount = vendor["typical_amount"] * rng.lognormal(0, 0.45)
    amount = round(float(max(amount, 150)), 2)
    if approval is None:
        approval, payment = _normal_statuses(rng, amount)
    return {
        "Date": pd.Timestamp(date),
        "Time": time_str,
        "Vendor_ID": vendor["Vendor_ID"],
        "Vendor_Name": vendor["Vendor_Name"],
        "Department": _pick_department(rng, category),
        "Expense_Category": category,
        "Amount": amount,
        "Payment_Method": _payment_method(rng, amount, category),
        "Approval_Status": approval,
        "Payment_Status": payment,
        "Is_Anomaly": 0,
        "Anomaly_Type": "None",
        "dup_of": None,
        "row_key": None,
    }


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------
def generate(seed: int = SEED):
    rng = np.random.default_rng(seed)
    vendors = build_vendor_master(rng)
    vrecs = vendors.to_dict("records")
    p_vendor = vendors["activity"].to_numpy() / vendors["activity"].sum()

    rows = []

    # 1) Normal business transactions -------------------------------------
    dates = random_business_dates(rng, N_NORMAL)
    h, m, s = random_business_times(rng, N_NORMAL)
    times = _fmt_time(h, m, s)
    vidx = rng.choice(len(vrecs), size=N_NORMAL, p=p_vendor)
    for i in range(N_NORMAL):
        v = vrecs[vidx[i]]
        amount = v["typical_amount"] * rng.lognormal(0, 0.45)
        # seasonal boost for marketing spend in the festive season
        if v["Primary_Category"] == "Marketing & Advertising" and dates[i].month in (
            10,
            11,
        ):
            amount *= 1.5
        rows.append(_make_row(rng, v, dates[i], times[i], amount=amount))

    # a few legitimate Saturday operations payments (realistic false positives for the timing rule)
    ops_vendors = vendors[
        vendors["Primary_Category"].isin(["Logistics & Freight", "Raw Materials"])
    ]
    sat = _weekend_days(YEAR)
    sat = sat[sat.day_of_week == 5]
    for _ in range(30):
        v = ops_vendors.sample(1, random_state=int(rng.integers(1e9))).iloc[0].to_dict()
        hh, mm, ss = random_business_times(rng, 1)
        row = _make_row(rng, v, sat[rng.integers(len(sat))], _fmt_time(hh, mm, ss)[0])
        row["Department"] = "Operations"
        rows.append(row)

    for k, r in enumerate(rows):
        r["row_key"] = k

    def new_key():
        return len(rows)

    paid_idx = [i for i, r in enumerate(rows) if r["Payment_Status"] == "Paid"]

    # 2) Legitimate partial payments (same invoice, different amount) -------
    partial_src = rng.choice(
        [i for i in paid_idx if rows[i]["Amount"] > 20_000], size=20, replace=False
    )
    for i in partial_src:
        src = rows[i]
        total = src["Amount"]
        src["Amount"] = round(total * 0.6, 2)
        later = min(
            src["Date"] + pd.Timedelta(days=int(rng.integers(10, 40))),
            pd.Timestamp(f"{YEAR}-12-31"),
        )
        while later.day_of_week >= 5:
            later -= pd.Timedelta(days=1)
        hh, mm, ss = random_business_times(rng, 1)
        new = dict(
            src,
            Date=later,
            Time=_fmt_time(hh, mm, ss)[0],
            Amount=round(total * 0.4, 2),
            dup_of=src["row_key"],
            row_key=new_key(),
        )
        rows.append(new)
    used_as_source = set(int(i) for i in partial_src)

    # 3) ANOMALY: duplicate invoice payments --------------------------------
    candidates = [i for i in paid_idx if i not in used_as_source]
    dup_src = rng.choice(candidates, size=80, replace=False)
    used_as_source |= set(int(i) for i in dup_src)
    for i in dup_src:
        src = rows[i]
        later = src["Date"] + pd.Timedelta(days=int(rng.integers(1, 25)))
        if later.year > YEAR:
            later = src["Date"] + pd.Timedelta(days=1)
        while later.day_of_week >= 5:
            later += pd.Timedelta(days=1)
        if later.year > YEAR:
            later = src["Date"]
        hh, mm, ss = random_business_times(rng, 1)
        rows.append(
            dict(
                src,
                Date=later,
                Time=_fmt_time(hh, mm, ss)[0],
                Is_Anomaly=1,
                Anomaly_Type="Duplicate Payment",
                dup_of=src["row_key"],
                row_key=new_key(),
            )
        )

    # 4) ANOMALY: unusually high amounts ------------------------------------
    for _ in range(95):
        v = vrecs[rng.choice(len(vrecs), p=p_vendor)]
        d = random_business_dates(rng, 1)[0]
        hh, mm, ss = random_business_times(rng, 1)
        amt = v["typical_amount"] * rng.uniform(6, 15)
        row = _make_row(
            rng,
            v,
            d,
            _fmt_time(hh, mm, ss)[0],
            amount=amt,
            approval="Approved",
            payment="Paid",
        )
        row.update(Is_Anomaly=1, Anomaly_Type="High Amount", row_key=new_key())
        rows.append(row)

    # 5) ANOMALY: weekend / after-hours payments ----------------------------
    weekend = _weekend_days(YEAR)
    for k in range(90):
        v = vrecs[rng.choice(len(vrecs), p=p_vendor)]
        if k % 2 == 0:
            d = weekend[rng.integers(len(weekend))]
            hh = int(rng.integers(10, 18))
        else:
            d = random_business_dates(rng, 1)[0]
            hh = int(rng.choice([0, 1, 2, 3, 4, 5, 21, 22, 23]))
        row = _make_row(
            rng, v, d, f"{hh:02d}:{rng.integers(60):02d}:{rng.integers(60):02d}"
        )
        row.update(
            Approval_Status=(
                "Approved" if row["Amount"] > APPROVAL_THRESHOLD else "Not Required"
            ),
            Payment_Status="Paid",
            Is_Anomaly=1,
            Anomaly_Type="Off-Hours",
            row_key=new_key(),
        )
        rows.append(row)

    # 6) ANOMALY: high-value payments without required approval -------------
    big_vendors = [v for v in vrecs if v["typical_amount"] >= 30_000]
    for _ in range(70):
        v = big_vendors[rng.integers(len(big_vendors))]
        d = random_business_dates(rng, 1)[0]
        hh, mm, ss = random_business_times(rng, 1)
        amt = max(
            v["typical_amount"] * rng.lognormal(0, 0.35), rng.uniform(52_000, 95_000)
        )
        status = rng.choice(
            ["Pending", "Not Required", "Rejected"], p=[0.5, 0.35, 0.15]
        )
        row = _make_row(
            rng,
            v,
            d,
            _fmt_time(hh, mm, ss)[0],
            amount=amt,
            approval=status,
            payment="Paid",
        )
        row.update(Is_Anomaly=1, Anomaly_Type="Approval Bypass", row_key=new_key())
        rows.append(row)

    # 7) ANOMALY: combined red flags (high amount + no approval + odd hours) -
    for _ in range(20):
        v = vrecs[rng.choice(len(vrecs), p=p_vendor)]
        d = random_business_dates(rng, 1)[0]
        hh = int(rng.choice([1, 2, 3, 22, 23]))
        amt = max(v["typical_amount"] * rng.uniform(6, 12), 60_000)
        row = _make_row(
            rng,
            v,
            d,
            f"{hh:02d}:{rng.integers(60):02d}:{rng.integers(60):02d}",
            amount=amt,
            approval=rng.choice(["Pending", "Not Required"]),
            payment="Paid",
        )
        row.update(
            Is_Anomaly=1,
            Anomaly_Type="High Amount; Approval Bypass; Off-Hours",
            row_key=new_key(),
        )
        rows.append(row)

    # 8) ANOMALY: unusual vendor payment frequency (payment bursts) --------
    quiet = vendors.sort_values("activity").head(6)
    quiet = quiet[quiet["typical_amount"] < 60_000].head(3)
    for _, v in quiet.iterrows():
        v = v.to_dict()
        start = pd.Timestamp(
            f"{YEAR}-{int(rng.integers(4, 12)):02d}-{int(rng.integers(1, 15)):02d}"
        )
        burst_days = pd.date_range(start, start + pd.Timedelta(days=13))
        burst_days = burst_days[burst_days.day_of_week < 5]
        for _ in range(int(rng.integers(18, 24))):
            d = burst_days[rng.integers(len(burst_days))]
            hh, mm, ss = random_business_times(rng, 1)
            amt = v["typical_amount"] * rng.lognormal(0, 0.25)
            amt = min(amt, 49_500)  # deliberately kept under the approval threshold
            row = _make_row(
                rng,
                v,
                d,
                _fmt_time(hh, mm, ss)[0],
                amount=amt,
                approval="Not Required",
                payment="Paid",
            )
            row.update(
                Is_Anomaly=1, Anomaly_Type="Vendor Frequency Spike", row_key=new_key()
            )
            rows.append(row)

    df = pd.DataFrame(rows)

    # ---- order chronologically and assign IDs ------------------------------
    df["_dt"] = pd.to_datetime(df["Date"].dt.strftime("%Y-%m-%d") + " " + df["Time"])
    df = df.sort_values(["_dt", "row_key"]).reset_index(drop=True)
    df["Transaction_ID"] = [f"TXN{i:06d}" for i in range(1, len(df) + 1)]

    # vendor-wise sequential invoice numbers; duplicates/partials reuse the source invoice
    df["Invoice_ID"] = None
    originals = df[df["dup_of"].isna()].copy()
    originals["seq"] = originals.groupby("Vendor_ID").cumcount() + 1
    df.loc[originals.index, "Invoice_ID"] = [
        f"INV-{v[1:]}-{s:05d}" for v, s in zip(originals["Vendor_ID"], originals["seq"])
    ]
    key_to_invoice = dict(zip(df["row_key"], df["Invoice_ID"]))
    mask = df["dup_of"].notna()
    df.loc[mask, "Invoice_ID"] = df.loc[mask, "dup_of"].map(
        lambda k: key_to_invoice[int(k)]
    )

    ground_truth = df[["Transaction_ID", "Is_Anomaly", "Anomaly_Type"]].copy()

    cols = [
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
    ]
    raw = df[cols].copy()
    raw["Date"] = raw["Date"].dt.strftime("%Y-%m-%d")
    raw = _add_data_quality_issues(raw, df, rng)
    return raw, ground_truth, vendors


def _add_data_quality_issues(
    raw: pd.DataFrame, full: pd.DataFrame, rng
) -> pd.DataFrame:
    """Simulate typical ERP export problems so the cleaning step has real work to do."""
    raw = raw.copy()
    n = len(raw)
    protected = set(full.loc[full["Is_Anomaly"] == 1].index)
    protected |= set(full.loc[full["dup_of"].notna()].index)
    source_keys = set(full["dup_of"].dropna().astype(int))
    protected |= set(full.index[full["row_key"].isin(source_keys)])
    normal_idx = np.array([i for i in range(n) if i not in protected])

    # missing values
    raw.loc[rng.choice(n, 95, replace=False), "Department"] = np.nan
    raw.loc[rng.choice(n, 50, replace=False), "Expense_Category"] = np.nan
    raw.loc[rng.choice(n, 80, replace=False), "Payment_Method"] = np.nan

    # inconsistent text formatting
    for col, variants in {
        "Department": [str.lower, str.upper, lambda x: f"  {x} "],
        "Payment_Method": [str.lower, str.upper, lambda x: f"{x} "],
        "Approval_Status": [str.lower, str.upper],
        "Payment_Status": [str.lower, lambda x: f" {x}"],
    }.items():
        idx = rng.choice(n, int(n * 0.03), replace=False)
        for i in idx:
            if pd.notna(raw.at[i, col]):
                raw.at[i, col] = variants[rng.integers(len(variants))](raw.at[i, col])

    # mixed date (DD/MM/YYYY) and time (HH:MM) formats
    idx = rng.choice(n, int(n * 0.03), replace=False)
    raw.loc[idx, "Date"] = pd.to_datetime(raw.loc[idx, "Date"]).dt.strftime("%d/%m/%Y")
    idx = rng.choice(n, int(n * 0.03), replace=False)
    raw.loc[idx, "Time"] = raw.loc[idx, "Time"].str.slice(0, 5)

    # invalid amounts (missing, zero, negative) on normal records only
    bad = rng.choice(normal_idx, 18, replace=False)
    raw["Amount"] = raw["Amount"].astype(object)
    for j, i in enumerate(bad):
        raw.at[i, "Amount"] = [np.nan, 0, -abs(float(full.at[i, "Amount"]))][j % 3]

    # accidental duplicate records (exact same row exported twice)
    dup_rows = raw.loc[rng.choice(normal_idx, 45, replace=False)]
    raw = pd.concat([raw, dup_rows], ignore_index=True)
    raw = raw.sample(frac=1, random_state=SEED).reset_index(
        drop=True
    )  # export order is not sorted
    return raw


def main():
    # imported here (not at the top) because those files also import from this one
    from data_processing import clean_transactions
    from analytics import build_database

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw, ground_truth, vendors = generate()
    raw.to_csv(RAW_CSV, index=False)
    ground_truth.to_csv(GROUND_TRUTH_CSV, index=False)

    clean, _ = clean_transactions(raw)
    vendor_master = vendors[
        ["Vendor_ID", "Vendor_Name", "Primary_Category", "City", "Vendor_Since"]
    ]
    build_database(clean, vendor_master, build_department_master(clean), DB_PATH)

    n_anom = int(ground_truth["Is_Anomaly"].sum())
    print("SYNTHETIC dataset generated")
    print(f"  raw rows (incl. data quality issues): {len(raw):,}")
    print(f"  unique transactions:                  {len(ground_truth):,}")
    print(
        f"  injected anomalies:                   {n_anom} ({n_anom / len(ground_truth):.1%})"
    )
    print(f"  files: {RAW_CSV.name}, {GROUND_TRUTH_CSV.name}, {DB_PATH.name}")


def ensure_data():
    """Create the dataset and database only if they are missing (used by the app)."""
    if not (RAW_CSV.exists() and GROUND_TRUTH_CSV.exists() and DB_PATH.exists()):
        main()


if __name__ == "__main__":
    main()
