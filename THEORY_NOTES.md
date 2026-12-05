# Theory Notes — Financial Transaction Risk & Audit Analytics

Simple explanations of every concept used in this project, each tied to where it appears in the code.
Industry terms are followed by their meaning in brackets the first time they appear.
All numbers come from the project's **synthetic** dataset.

---

## Part 1 — Finance and Internal Audit

### Internal audit
**What:** an independent team *inside* a company that checks whether money, processes and controls (rules that prevent
mistakes or fraud) work properly, and reports problems to senior management and the Audit Committee (a board-level group that
oversees financial reporting).
**Example:** an internal auditor at an insurance company reviews a year of vendor payments to check that every large payment
was approved and nothing was paid twice.
**In this project:** the whole dashboard is a tool for that auditor — it reviews 10,008 payments and points to the
643 that need a closer look.

### Financial transaction
**What:** one recorded movement of money. Here, a payment from the company to a vendor (supplier).
**In this project:** one row in `transactions.csv` — Transaction_ID, date, time, vendor, invoice, department,
expense category, amount (INR), payment method, approval status and payment status.

### Invoice and payment processing (Procure-to-Pay)
**What:** the usual flow is **Purchase order → Goods/services received → Vendor sends invoice (a bill) → Invoice is approved →
Payment is released** (via NEFT, RTGS, cheque, UPI or corporate card). This end-to-end flow is called **P2P (Procure-to-Pay)**.
**In this project:** `Invoice_ID` identifies the bill, `Approval_Status` records the approval step and `Payment_Status`
records whether money actually left the bank (`Paid`, `Pending`, `Cancelled`).

### Financial controls
**What:** rules built into a process to prevent or detect errors and fraud. Two types:
- **Preventive** control (stops a problem before it happens) — e.g. the system blocks payment until a manager approves.
- **Detective** control (finds a problem after it happens) — e.g. a monthly report of duplicate invoices.
**In this project:** the five audit rules are **detective controls**. The ₹50,000 approval rule tests whether a
**preventive** control (approval) actually worked.

### Duplicate payments
**What:** paying the same invoice twice — usually by mistake (invoice entered twice, re-sent PDF), sometimes deliberately.
It is one of the most common and easiest-to-recover losses in accounts payable (the team that pays vendors).
**In this project:** a payment is flagged if the **same vendor + same invoice + same amount** was already **paid** earlier.
80 were found (≈ ₹42.5 lakh).
**Important detail:** a *partial* payment of the same invoice with a *different* amount (e.g. 60% now, 40% later) is legitimate,
so amount is part of the matching key. And the *first* payment is not flagged — only the repeat.

### Approval thresholds
**What:** a limit above which a payment needs approval from an authorised person (Delegation of Authority (DoA) — the
company document that says who can approve how much).
**In this project:** illustrative threshold of **₹50,000**. 90 payments above it were *paid* while approval was Pending,
Rejected or "Not Required" → control breach.
**Related red flag — invoice splitting:** breaking one large purchase into several smaller invoices just below the threshold to
avoid approval. The vendor-frequency bursts in this dataset (many payments kept under ₹50,000) look like this.

### Financial risk
**What:** the chance of losing money or making wrong decisions. In audit, we talk about **inherent risk** (risk before controls)
and **control risk** (risk that controls fail).
**In this project:** a duplicate payment is a direct financial loss; a missing approval is a control failure that *could* lead to loss.

### Fraud vs anomaly
- **Anomaly** = something *unusual* compared with normal behaviour (a ₹33 lakh payment at 2 a.m.).
- **Fraud** = *intentional* deception for gain. Proving fraud needs investigation, documents and intent.
An anomaly can be innocent (a genuine urgent payment), and some fraud looks completely normal.
**In this project:** every output says "**potential audit concern**", never "fraud". The tool finds *where to look*; auditors decide what happened.

### Risk-based auditing
**What:** auditors cannot check every transaction, so they spend effort where risk is highest.
**In this project:** the **0–100 risk score** sorts 643 flagged payments so the auditor starts with the 20 High-risk ones
(e.g. TXN008176: ₹33.7 lakh, paid at 02:01, approval Pending, 8.8× the vendor's median → score 73).

---

## Part 2 — Data Analytics

### Data cleaning
**What:** fixing data problems before analysis — "garbage in, garbage out".
**In this project (`data_processing.py`):**

| Problem in raw file | Fix |
|---|---|
| 45 accidental duplicate rows (same Transaction_ID twice) | removed |
| 18 invalid amounts (missing, 0, negative) | removed — cannot audit a payment without a valid amount |
| 225 missing Department / Category / Payment method | filled with the vendor's most common value, or `Unknown` |
| Mixed dates (`2025-03-14` and `14/03/2025`), times (`14:05`) | standardised to `YYYY-MM-DD` and `HH:MM:SS` |
| Labels like `it`, `FINANCE`, `  hr ` | mapped to one standard spelling |

**Key audit decision:** duplicate *records* (same ID) are deleted, but duplicate *payments* (different IDs, same invoice) are
**kept** — deleting them would destroy the evidence the audit is looking for.

### EDA (Exploratory Data Analysis)
**What:** looking at data with summaries and charts to understand it *before* modelling.
**In this project:** `notebooks/financial_eda.ipynb` — trends, departments, vendors, categories, payment methods, approvals,
amount distribution and timing heatmap, each with a written observation.

### Financial KPIs (Key Performance Indicators — the headline numbers that summarise performance)
**In this project:** total transaction value (₹73.52 Cr), transaction count (10,008), average (₹73,458), median (₹43,954),
flagged transactions (643), high-risk transactions (20), budget utilisation % per department.

### Trend analysis
**What:** how a number changes over time. **Month-over-Month (MoM) change** = (this month − last month) ÷ last month × 100.
**In this project:** March spend was ₹8.17 Cr vs ₹5.41 Cr in February → **+51.1% MoM** (financial-year-end spike).
Computed in SQL with the `LAG()` window function.

### Pattern identification
**What:** spotting regular behaviour (and breaks from it).
**In this project:** payments happen on weekdays 09:00–19:00; Office Supplies are frequent but small; RTGS is used for big payments;
three vendors suddenly got 3.5–4× their usual monthly payments.

### Root-cause analysis
**What:** asking "*why* did this happen?" instead of stopping at "*what* happened". A common tool is the **5 Whys**.
**In this project (example):** 90 unapproved payments → why? → payment could be released while approval was pending → why? →
the system does not block payment on approval status → recommendation: make approval a system-enforced (preventive) control.

### Business insights
**What:** a finding + why it matters + what to do. Example from the summary:
"80 invoices were paid twice (≈ ₹42.5 lakh) → direct cash loss → contact vendors for refunds/credit notes and add a duplicate check
before payment."

---

## Part 3 — Statistics

Use this small example of five vendor payments: **₹10k, ₹12k, ₹11k, ₹13k, ₹90k**.

### Mean and median
- **Mean (average)** = sum ÷ count = 136k ÷ 5 = **₹27.2k**.
- **Median** = middle value after sorting (10, 11, **12**, 13, 90) = **₹12k**.
The single ₹90k payment drags the mean up; the median stays "typical".
**In this project:** mean ₹73,458 vs median ₹43,954 → the data is **right-skewed** (a long tail of big payments).

### Variance and standard deviation
- **Variance** = average of squared distances from the mean (how spread out the numbers are, in squared units).
- **Standard deviation (SD)** = √variance — spread in the original units (₹).
**In this project:** SD of all amounts ≈ ₹1.16 lakh — larger than the mean, again showing heavy skew.

### Quartiles and IQR
- **Q1** = 25th percentile, **Q3** = 75th percentile (the middle 50% of values lies between them).
- **IQR (Interquartile Range)** = Q3 − Q1.
- **Tukey fence** (outlier boundary): upper fence = Q3 + k × IQR. k = 1.5 is the usual "outlier"; **k = 3 is "far out"**.
**In this project:** each vendor gets its own fence. E.g. Silicon Ridge Traders: median ₹99,180, fence ₹3.37 lakh →
a ₹11.6 lakh payment is far beyond it.

### Z-score
**What:** how many standard deviations a value is from the mean: **z = (x − mean) ÷ SD**. |z| > 3 is rare in normal data.
**In this project:** the high-amount rule requires **IQR fence AND z > 3** (using the vendor's own mean/SD). Using both reduces false alarms.

### Statistical outlier detection — why a vendor baseline?
A single company-wide fence would flag **~6% of all payments**, simply because raw-material invoices are naturally larger than
stationery. Comparing a payment with *its own vendor's* history asks the right question: "is this unusual **for this vendor**?"
Vendors with fewer than 15 payments use their **expense category** baseline instead (too little history otherwise).

---

## Part 4 — Machine Learning

### Supervised vs unsupervised learning
- **Supervised** = learns from labelled examples ("this one was fraud, this one was not"). Needs many labels.
- **Unsupervised** = finds structure without labels.
**Why unsupervised here:** in real audit data, confirmed fraud labels are rare, late and incomplete. Isolation Forest needs
no labels. In this project the labels exist only because the data is synthetic, and they are used **only to evaluate**.

### Anomaly detection
Finding data points that differ strongly from the majority. Three approaches in this project:
statistics (IQR/Z-score), business rules, and ML (Isolation Forest).

### Isolation Forest — the idea
"**Anomalies are few and different, so they are easy to isolate.**"
Imagine playing *20 questions* to single out one payment: a ₹33 lakh payment at 2 a.m. is isolated in 2–3 questions
("amount > ₹20 lakh?", "hour < 6?"), while a normal ₹40k Tuesday-noon payment needs many questions because many payments look like it.

### Internal working — isolation trees and average path length
1. Take a random sample of transactions (256 by default).
2. Build an **isolation tree**: pick a **random feature** (e.g. hour) and a **random split value** between its min and max;
   split the data in two; repeat on each side until every point is alone (or a depth limit is hit).
3. The **path length** = number of splits needed to isolate a point. **Short path → anomaly.**
4. Build many trees (this project: **200**) and take the **average path length** for each transaction.
5. Convert to an **anomaly score** (normalised against the expected path length for that sample size, written c(n)):
   score ≈ 2^(−average path / c(n)). Close to 1 → anomaly; around 0.5 or below → normal.
   *(In scikit-learn, `score_samples()` returns the negative of this; the project flips the sign so higher = more anomalous.)*

### Contamination parameter
The share of data you *expect* to be anomalous. It does not change the trees — it only sets the **cut-off** that turns scores
into "anomaly / normal" labels. Here default **0.04** (4%), adjustable with the dashboard slider: higher → more flags, more false positives.

### Anomaly scores
A continuous number, so we can **rank** transactions instead of only saying yes/no. The risk score converts it to 0–20 points:
0 at the typical (median) training score, 20 at the most anomalous training score.

### Feature engineering
Turning raw columns into numbers a model can use. Features in this project:

| Feature | Why |
|---|---|
| log(Amount) | amounts are skewed; log makes big and small values comparable |
| Hour, Day of week, Weekend flag | odd timing |
| Vendor's historical average payment (log) | what is normal for this vendor |
| Amount ÷ vendor's historical average (log) | how far this payment deviates from normal |
| Payments to vendor in last 7 days | recent frequency |
| Last-7-day count ÷ vendor's past 7-day rate | frequency compared with the vendor's own history |

### Data leakage
Using information in training that would not be available at prediction time — it makes results look better than reality.
**Two leaks this project avoids:**
1. **Future leakage:** vendor averages and frequencies use **only earlier transactions** (cumulative sums minus the current row,
   rolling windows that look backwards).
2. **Label leakage:** the anomaly labels are never features; they are joined only *after* detection for evaluation.
Also, the model is trained on **Jan–Aug** and tested on **Sep–Dec** (chronological split), like using last year to judge this year.
A random split would let the model "see the future".

### Precision, recall, F1-score
Using the Isolation Forest test results (TP 57, FP 64, FN 106, TN 3,296):
- **Precision** = TP ÷ (TP + FP) = 57 ÷ 121 = **0.47** → "of the payments I flagged, how many were really anomalies?"
- **Recall** = TP ÷ (TP + FN) = 57 ÷ 163 = **0.35** → "of all real anomalies, how many did I catch?"
- **F1-score** = 2 × P × R ÷ (P + R) = **0.40** → one number balancing both.
**Accuracy is misleading here:** a model that says "normal" for everything would be 95% accurate and catch nothing.

### Confusion matrix
A 2×2 table: **TN** (normal, said normal), **FP** (normal, wrongly flagged), **FN** (anomaly, missed), **TP** (anomaly, caught).
Shown in the dashboard for ML, rules and hybrid.

### False positives and false negatives in audit
- **False positive** = auditor wastes time checking a legitimate payment (e.g. a genuine Saturday logistics payment).
- **False negative** = a real problem is missed — usually **more costly** in audit.
That is why auditors accept some false positives for higher recall, and why the risk score is used to sort the queue.

### Rule-based vs ML-based detection

| | Rules | Isolation Forest |
|---|---|---|
| Explainability | very high ("approval missing") | lower ("statistical outlier") |
| Needs domain knowledge | yes | no |
| Finds *known* patterns | excellent | weak for duplicates / approvals |
| Finds *new* patterns | no | yes |
| Labels needed | no | no |

On this data the ML catches 65% of high-amount, 57% of odd-timing and 54% of frequency anomalies, but **0%** of duplicates and
approval breaches (those look normal numerically). Rules catch the known ones but cannot discover new patterns.

### Hybrid risk scoring
Combine both into one priority score: rule points (30/30/20/15/5) + ML points (0–20), capped at 100.
More independent red flags → higher score. On the test period, 8/8 High and 73/74 Medium items were real anomalies,
so the ranking works. The score is a **priority**, not a probability.

---

## Part 5 — SQL and Application Development

### SQL joins
Combine tables on a common column. `INNER JOIN` keeps matches only; `LEFT JOIN` keeps all rows of the left table.
**In this project:** `transactions JOIN vendors` (vendor name, city, category) and `departments LEFT JOIN transactions`
(department spend vs annual budget).

### GROUP BY and HAVING
`GROUP BY` makes groups and aggregates them (SUM, COUNT, AVG). `WHERE` filters **rows before** grouping; `HAVING` filters
**groups after** grouping.
**In this project:** duplicate payments = `GROUP BY Vendor_ID, Invoice_ID, Amount HAVING COUNT(*) > 1`.

### CTEs (Common Table Expressions)
A named temporary result written with `WITH name AS (...)` — makes long queries readable, like variables in code.
**In this project:** `monthly_trend` builds a `monthly` CTE first, then computes MoM change from it.

### Window functions
Calculate across related rows **without collapsing them** into one row (unlike GROUP BY).
- `LAG(x) OVER (ORDER BY Month)` — previous month's value → MoM change.
- `RANK() OVER (ORDER BY spend DESC)` — vendor ranking.
- `SUM(x) OVER (PARTITION BY Department ORDER BY Month)` — running total per department.
- `SUM(SUM(x)) OVER ()` — grand total for "% of total".
- `ROW_NUMBER()` — used to compute the median (SQLite has no MEDIAN function).

### SQLite
A complete SQL database stored in **one file** (`data/financial.db`), no server to install — ideal for a portable project.
Built-in to Python via the `sqlite3` module. Tables: `transactions`, `vendors`, `departments`.

### Streamlit
A Python library that turns a script into a web app. The whole script re-runs on every interaction (filter change, button click),
so expensive steps are cached with `@st.cache_data`.
**In this project:** 3 tabs, KPI cards (`st.metric`), filters, an interactive table, CSV download, a contamination slider.

### Plotly
Library for **interactive** charts (hover tooltips, zoom). Used in the dashboard; Matplotlib/Seaborn are used for static
charts in the notebook.

### LLM API integration and hallucinations
- **API (Application Programming Interface)** = a defined way for one program to call another over the internet.
  Here: one HTTPS POST request (with the `requests` library) to Groq's chat-completions endpoint or Gemini's `generateContent`
  endpoint, authenticated with an API key stored in `.env` (never committed to Git).
- **LLM (Large Language Model)** rewrites the computed findings in natural language.
- **Hallucination** = the LLM states something confident but false (e.g. invents a number or a cause).
  **Mitigations in this project:** (1) only pre-computed figures are sent, (2) the prompt says "use only these numbers",
  (3) low temperature (0.2, less random output), (4) a warning to verify figures, (5) the template summary built from real
  calculations is always shown and works without any API. Sending only aggregates also protects data privacy.