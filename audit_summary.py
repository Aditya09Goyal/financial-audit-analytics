"""
audit_summary.py
----------------
1. build_audit_summary()  -> default report written with Python templates + calculated numbers
                             (no API key, no internet needed)
2. generate_llm_summary() -> OPTIONAL: one API call to Groq or Gemini that rewrites the SAME
                             numbers in more natural language. Falls back gracefully on any error.

Only aggregated statistics are sent to the LLM - never the raw transaction file.
"""

import os
from pathlib import Path

import pandas as pd
import requests

from analytics import format_inr, format_inr_short
from anomaly_detection import RULE_COLUMNS

ROOT = Path(__file__).resolve().parent
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"


# ---------------------------------------------------------------------------
# Facts used by both the template and the LLM prompt
# ---------------------------------------------------------------------------
def collect_facts(df: pd.DataFrame) -> dict:
    monthly = df.groupby("Month")["Amount"].sum()
    mom = monthly.pct_change() * 100
    dept = df.groupby("Department")["Amount"].sum().sort_values(ascending=False)
    vendor = df.groupby("Vendor_Name")["Amount"].sum().sort_values(ascending=False)
    flagged = df[df["Is_Flagged"] == 1]

    risky_vendors = (
        flagged.groupby("Vendor_Name")
        .agg(
            Flagged=("Transaction_ID", "size"),
            High_Risk=("Risk_Level", lambda s: int((s == "High").sum())),
            Medium_Risk=("Risk_Level", lambda s: int((s == "Medium").sum())),
            Total_Risk_Points=("Risk_Score", "sum"),
            Flagged_Value=("Amount", "sum"),
        )
        .sort_values(["Total_Risk_Points"], ascending=False)
        .head(5)
        .reset_index()
    )

    top_tx = df.sort_values(["Risk_Score", "Amount"], ascending=False).head(10)[
        [
            "Transaction_ID",
            "Date",
            "Vendor_Name",
            "Department",
            "Amount",
            "Risk_Score",
            "Risk_Level",
            "Reasons",
        ]
    ]

    dup = df[df["flag_duplicate"]]
    appr = df[df["flag_approval"]]
    return {
        "period": f"{df['Date'].min():%d %b %Y} to {df['Date'].max():%d %b %Y}",
        "total_value": float(df["Amount"].sum()),
        "count": int(len(df)),
        "average": float(df["Amount"].mean()),
        "median": float(df["Amount"].median()),
        "peak_month": monthly.idxmax(),
        "peak_month_value": float(monthly.max()),
        "low_month": monthly.idxmin(),
        "low_month_value": float(monthly.min()),
        "largest_mom_increase": (mom.idxmax(), float(mom.max())),
        "largest_mom_decrease": (mom.idxmin(), float(mom.min())),
        "top_department": (
            dept.index[0],
            float(dept.iloc[0]),
            float(dept.iloc[0] / dept.sum() * 100),
        ),
        "top_vendor": (
            vendor.index[0],
            float(vendor.iloc[0]),
            float(vendor.iloc[0] / vendor.sum() * 100),
        ),
        "top5_vendor_share": float(vendor.head(5).sum() / vendor.sum() * 100),
        "flagged": int(len(flagged)),
        "flagged_value": float(flagged["Amount"].sum()),
        "risk_counts": df.loc[df["Is_Flagged"] == 1, "Risk_Level"]
        .value_counts()
        .to_dict(),
        "rule_counts": {
            label: int(df[col].sum()) for col, label in RULE_COLUMNS.items()
        },
        "ml_count": int(df["ML_Anomaly"].sum()),
        "duplicate_value": float(dup["Amount"].sum()),
        "approval_value": float(appr["Amount"].sum()),
        "high_amount_value": float(df.loc[df["flag_high_amount"], "Amount"].sum()),
        "risky_vendors": risky_vendors,
        "top_transactions": top_tx,
    }


def _month_name(m: str) -> str:
    return pd.Timestamp(m + "-01").strftime("%B %Y")


def build_audit_summary(df: pd.DataFrame) -> str:
    """Template-based audit report in Markdown."""
    f = collect_facts(df)
    rc = f["rule_counts"]
    risk = f["risk_counts"]
    inc_m, inc_p = f["largest_mom_increase"]
    dec_m, dec_p = f["largest_mom_decrease"]
    lines = [
        "## Audit Summary - Financial Transactions",
        f"*Review period: {f['period']} · Synthetic data · Generated automatically from calculated statistics*",
        "",
        "### 1. Key financial observations",
        f"- **{f['count']:,} transactions** worth **{format_inr_short(f['total_value'])}** were reviewed. "
        f"The average payment is {format_inr(f['average'])} but the median is only {format_inr(f['median'])}, "
        "so spending is driven by a smaller number of large payments.",
        f"- Spending peaked in **{_month_name(f['peak_month'])}** ({format_inr_short(f['peak_month_value'])}) and was lowest in "
        f"{_month_name(f['low_month'])} ({format_inr_short(f['low_month_value'])}). The largest month-over-month rise was "
        f"{inc_p:+.1f}% in {_month_name(inc_m)}; the largest fall was {dec_p:+.1f}% in {_month_name(dec_m)}.",
        f"- **{f['top_department'][0]}** is the highest-spending department "
        f"({format_inr_short(f['top_department'][1])}, {f['top_department'][2]:.1f}% of total).",
        f"- **{f['top_vendor'][0]}** is the largest vendor ({format_inr_short(f['top_vendor'][1])}, "
        f"{f['top_vendor'][2]:.1f}% of spend); the top 5 vendors account for {f['top5_vendor_share']:.1f}% of spend "
        "(vendor concentration risk).",
        "",
        "### 2. Major detected anomalies",
        f"- **{f['flagged']} transactions** ({f['flagged'] / f['count']:.1%}) worth "
        f"{format_inr_short(f['flagged_value'])} were flagged for review: "
        f"{risk.get('High', 0)} High, {risk.get('Medium', 0)} Medium and {risk.get('Low', 0)} Low risk.",
        f"- **Duplicate payments:** {rc['Duplicate payment']} repeat payments of the same invoice and amount, "
        f"worth {format_inr_short(f['duplicate_value'])} of potential overpayment.",
        f"- **Approval violations:** {rc['Approval violation']} payments above ₹50,000 were paid without approval "
        f"({format_inr_short(f['approval_value'])}).",
        f"- **Unusually high amounts:** {rc['Unusually high amount']} payments far above the vendor's normal range "
        f"(IQR fence and Z-score > 3), worth {format_inr_short(f['high_amount_value'])}.",
        f"- **Suspicious timing:** {rc['Suspicious timing']} weekend or after-hours payments.",
        f"- **Unusual vendor frequency:** {rc['Unusual vendor frequency']} payments made during short bursts of "
        "unusually frequent payments to the same vendor.",
        f"- **Isolation Forest:** {f['ml_count']} transactions identified as statistical outliers by the ML model.",
        "",
        "### 3. Highest-risk vendors",
        "| Vendor | Flagged | High | Medium | Flagged value |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, r in f["risky_vendors"].iterrows():
        lines.append(
            f"| {r['Vendor_Name']} | {r['Flagged']} | {r['High_Risk']} | {r['Medium_Risk']} | "
            f"{format_inr_short(r['Flagged_Value'])} |"
        )
    lines += [
        "",
        "### 4. Highest-risk transactions",
        "| Transaction | Date | Vendor | Amount | Score | Main reasons |",
        "|---|---|---|---:|---:|---|",
    ]
    for _, r in f["top_transactions"].head(5).iterrows():
        reasons = "; ".join(x.split(":")[0] for x in r["Reasons"].split(" | "))
        lines.append(
            f"| {r['Transaction_ID']} | {r['Date']:%d-%b-%Y} | {r['Vendor_Name']} | "
            f"{format_inr(r['Amount'])} | {r['Risk_Score']} ({r['Risk_Level']}) | {reasons} |"
        )

    lines += ["", "### 5. Recommended investigation priorities"]
    numbered = [
        f"Start with the {risk.get('High', 0)} High-risk transactions listed above - they combine several red flags.",
        f"Recover potential duplicate payments: confirm the {rc['Duplicate payment']} repeated invoices "
        f"({format_inr_short(f['duplicate_value'])}) with vendors and request refunds or credit notes.",
        f"Review the {rc['Approval violation']} unapproved high-value payments "
        f"({format_inr_short(f['approval_value'])}): identify who released them and test the approval workflow.",
        f"Obtain invoices and contracts for the {rc['Unusually high amount']} unusually large payments to confirm "
        "the goods or services were received.",
        "Check vendor master data and recent bank-detail changes for vendors with payment bursts.",
        "Review who processes payments outside office hours and whether system access controls allow it.",
    ]
    lines += [f"{i}. {t}" for i, t in enumerate(numbered, 1)]
    lines += [
        "",
        "> **Note:** flags indicate *potential* audit concerns that need investigation, not confirmed fraud. "
        "The risk score ranks investigation priority; it is not a probability of fraud.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Optional LLM summary (single API call)
# ---------------------------------------------------------------------------
def load_env_file(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader (KEY=value lines) so no extra dependency is needed."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def available_provider() -> str | None:
    load_env_file()
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    return None


def generate_llm_summary(template_summary: str, timeout: int = 60) -> tuple[bool, str]:
    """Returns (success, text). On failure returns (False, error message)."""
    provider = available_provider()
    if provider is None:
        return (
            False,
            "No GROQ_API_KEY or GEMINI_API_KEY found. Showing the default summary instead.",
        )

    prompt = (
        "You are an internal audit analyst. Rewrite the audit findings below as a concise executive summary "
        "for the Head of Internal Audit (about 250 words, short paragraphs, then 3-5 prioritised actions).\n"
        "Rules: use ONLY the numbers given below; do not invent figures, names or causes; keep amounts in INR; "
        "describe flags as potential concerns, not confirmed fraud.\n\n"
        f"FINDINGS:\n{template_summary}"
    )
    try:
        if provider == "groq":
            resp = requests.post(
                GROQ_URL,
                timeout=timeout,
                headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                json={
                    "model": os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
                    "temperature": 0.2,
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
        else:
            model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
            resp = requests.post(
                GEMINI_URL.format(model=model),
                timeout=timeout,
                headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.2},
                },
            )
            resp.raise_for_status()
            text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        return True, text.strip()
    except requests.HTTPError as e:
        detail = e.response.text[:300] if e.response is not None else ""
        return False, f"{provider.title()} API error ({e}). {detail}"
    except Exception as e:  # network problems, unexpected response format, etc.
        return False, f"Could not generate the AI summary ({type(e).__name__}: {e})."


if __name__ == "__main__":
    from risk_scoring import run_pipeline

    report = build_audit_summary(run_pipeline()["data"])
    print(report.encode("ascii", "replace").decode())  # console-safe print on Windows
