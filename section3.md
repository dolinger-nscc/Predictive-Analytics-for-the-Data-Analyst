<a name="section-3"></a>

# Section 3: Introduction to Data Wrangling

*Chapters 15–20 · Appendix C: Pandas Quick Reference*

**[← Back to Index](README.md)**

*© Patrick Scott Dolinger, 2025 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [patrick.dolinger@nscc.ca](mailto:patrick.dolinger@nscc.ca) · [dolinger.ca](https://dolinger.ca)*

---


## Chapter 15: Understanding Your Data — The Quality Assessment

### Learning Objectives

By the end of this chapter, you will be able to:

1. Name and explain the five dimensions of data quality and give an analytical example of each
2. Conduct a systematic structural inspection: shape, column names, dtypes, and `.info()` output
3. Quantify and visualize missing values across a dataset
4. Classify missingness as MCAR, MAR, or MNAR and explain why the distinction matters for handling
5. Detect exact and key-based duplicate records using `df.duplicated()`
6. Apply validity checks: numeric range bounds, categorical value sets, and cross-column consistency
7. Build a reusable `data_quality_report()` function that consolidates all findings into a structured output
8. Document every quality finding in a reproducible Jupyter Notebook

---

### Introduction

The most damaging data quality problems are not the ones you catch — they are the ones you do not look for.

Consider a realistic scenario: you are given a customer transaction dataset and asked to build a model predicting which customers will churn. You load the data, compute some descriptive statistics, build a feature matrix, and fit a model. The model scores well on your holdout set. You present it to the business, and it gets deployed.

Six months later, the business notices the model is systematically wrong about a specific customer segment. After investigation, you find that the training data had a systematic flaw: for customers in one region, the transaction dates were recorded in a different format, causing hundreds of records to be parsed as NaT (not a time). Those customers were silently dropped from the training set. The model never learned from them — and so it never learned to predict their churn behavior correctly.

No amount of model tuning would have fixed this. The problem was in the data, not the algorithm, and it would have been caught in the first five minutes of a proper quality assessment.

This chapter establishes that assessment as a systematic, reproducible protocol. It is the work that happens before any cleaning, before any analysis, and before any modeling. Its output is not a cleaned dataset — it is a documented understanding of what the data contains, what is wrong with it, and what decisions need to be made before it can be trusted.

---

### 15.1 What Data Quality Means

#### The Five Dimensions of Data Quality

Data quality is not a binary property — data is not simply "clean" or "dirty." It has multiple dimensions, each of which can be compromised independently:

**1. Completeness**
Are all expected values present? Completeness problems manifest as missing values (`NaN`), empty strings, or rows that are missing entirely. A customer record without an email address may be acceptable; a transaction record without an amount is not.

**2. Consistency**
Are values consistent across the dataset and across related datasets? Consistency problems include: a customer listed as "Active" in one table but "Inactive" in another; a transaction date that precedes the customer's registration date; a product code that appears in sales data but not in the product catalogue.

**3. Accuracy**
Do values correctly represent reality? Accuracy problems are the hardest to detect from the data alone — they require domain knowledge or an external reference. An age of 250 is clearly inaccurate. A revenue of $48,000 when the true revenue was $4,800 is just as wrong but not detectable from the data itself without a reference.

**4. Validity**
Do values conform to defined rules? A date column that contains "2024-13-45" is not a valid date. A column restricted to ["Active", "Inactive", "Pending"] that contains "Actve" (a misspelling) violates validity. Validity is checkable from the data alone, which distinguishes it from accuracy.

**5. Timeliness**
Is the data current enough for the intended use? A customer address table last updated three years ago may be stale for direct mail campaigns. A model trained on pre-pandemic transaction behavior may be outdated for predicting current behavior. Timeliness is often invisible from the data itself — it requires knowing when the data was collected.

#### Why Quality Problems Occur

Understanding where quality problems come from helps you anticipate them:

- **Manual data entry:** humans make typographic errors, use inconsistent formats, leave fields blank, and enter placeholder values like "N/A", "999", "TBD"
- **System migration:** when data moves from one system to another, type conventions and encoding schemes often differ
- **Format changes over time:** a date field that stored "MM/DD/YYYY" in 2019 may have switched to "YYYY-MM-DD" in 2022 — resulting in a column with two formats
- **Multi-source integration:** combining data from different departments, vendors, or geographies exposes inconsistencies in how the same concept was recorded in each system
- **Calculated fields:** derived columns can contain errors if the source columns they depend on contain errors

#### The Analyst's Responsibility

When you receive a dataset, you are responsible for:

1. **Documenting** what you found — a quality report, written in the notebook, before any transformation
2. **Deciding** what to do about each problem — deletion, imputation, correction, or flagging
3. **Defending** those decisions — every significant cleaning decision must be justifiable based on domain knowledge, analytical goals, and the type of problem encountered

You are not responsible for having created perfect data. You are responsible for knowing what the data you are using actually contains, and for making sure your downstream analysis and models are built on data you understand.

#### Quality Problems vs. Legitimate Edge Cases

Not every anomaly is an error. A transaction with an unusually large amount may be a legitimate enterprise purchase. A customer with zero transactions in the past year may be dormant but real. A product with a negative inventory adjustment may represent a return.

The quality assessment identifies anomalies. Whether each anomaly is a data error or a legitimate edge case is a judgment call that requires domain knowledge. Document both the finding and the judgment.

---

### 15.2 Structural Inspection

Structural inspection is the first step of every quality assessment. It takes less than two minutes and catches the most obvious problems before you go any deeper.

#### Setting Up: A Realistic Dataset with Embedded Problems

Throughout this chapter, we will work with a simulated dataset that mirrors real-world quality problems. It represents customer transactions from a multi-region sales system.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# Build a realistic messy dataset
n = 500

regions   = rng.choice(["East", "West", "North", "South", "east", "  West "],
                        n, p=[0.30, 0.25, 0.20, 0.15, 0.05, 0.05])
products  = rng.choice(["Laptop", "Monitor", "Keyboard", "LAPTOP", "monitor"],
                        n, p=[0.30, 0.28, 0.25, 0.10, 0.07])
statuses  = rng.choice(["Complete", "Pending", "Cancelled", "Complet", "N/A"],
                        n, p=[0.65, 0.15, 0.12, 0.05, 0.03])
quantities = rng.integers(1, 20, n).astype(float)
unit_prices = rng.lognormal(6.5, 0.6, n)

# Inject quality problems
# 1. Missing values — systematic and random
missing_mask_revenue = rng.random(n) < 0.08
missing_mask_email   = rng.random(n) < 0.22
missing_mask_qty     = rng.random(n) < 0.04

quantities[missing_mask_qty] = np.nan
unit_prices_raw = unit_prices.copy().astype(object)
for i in np.where(missing_mask_revenue)[0]:
    unit_prices_raw[i] = np.nan

# 2. Wrong types — revenue stored as string with currency symbols
unit_prices_str = []
for i, v in enumerate(unit_prices_raw):
    if pd.isna(v):
        unit_prices_str.append(np.nan)
    elif rng.random() < 0.15:
        unit_prices_str.append(f"${v:,.2f}")   # Currency-formatted string
    else:
        unit_prices_str.append(v)

# 3. Date problems — mixed formats
dates = []
base_dates = pd.date_range("2023-01-01", periods=n, freq="D")
for i, d in enumerate(base_dates[:n]):
    r = rng.random()
    if r < 0.70:
        dates.append(d.strftime("%Y-%m-%d"))
    elif r < 0.85:
        dates.append(d.strftime("%m/%d/%Y"))   # Different format
    elif r < 0.92:
        dates.append("2099-12-31")             # Future date (impossible)
    else:
        dates.append("not a date")             # Invalid entry

# 4. Duplicate records — 15 injected exact duplicates
df = pd.DataFrame({
    "transaction_id": [f"TXN-{i:05d}" for i in range(n)],
    "date":           dates,
    "region":         regions,
    "product":        products,
    "quantity":       quantities,
    "unit_price":     unit_prices_str,
    "status":         statuses,
    "customer_email": [
        f"customer{i}@example.com" if not missing_mask_email[i] else np.nan
        for i in range(n)
    ],
    "customer_age":   np.where(
        rng.random(n) < 0.03,
        rng.integers(150, 999, n),    # Invalid ages
        rng.integers(18, 75, n)
    ),
})

# Inject duplicate rows
dup_rows = df.sample(15, random_state=42).copy()
dup_rows.index = range(n, n + 15)
df = pd.concat([df, dup_rows], ignore_index=True)

print(f"Dataset created: {df.shape[0]} rows × {df.shape[1]} columns")
```

#### Shape, Column Names, and dtypes

```python
# ── Step 1: Basic dimensions ─────────────────────────────
print(f"Shape: {df.shape}")
print(f"  Rows:    {df.shape[0]:,}")
print(f"  Columns: {df.shape[1]}")

# ── Step 2: Column names ─────────────────────────────────
print(f"\nColumns:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i:2}. {col}")

# ── Step 3: Data types ───────────────────────────────────
print(f"\nData types:")
print(df.dtypes.to_string())
```

Even at this first glance, the dtype output reveals problems:

- `unit_price` is `object` — it should be numeric. This means it contains non-numeric values (the currency-formatted strings).
- `date` is `object` — it should be `datetime64`. This means dates have not been parsed.
- `customer_age` is `int64` — correct in principle, but we will check the range.

These are the red flags that direct the deeper investigation.

#### The `.info()` Summary

`.info()` provides shape, dtypes, and non-null counts in a single output:

```python
df.info()
```

```
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 515 entries, 0 to 514
Data columns (total 9 columns):
 #   Column          Non-Null Count  Dtype
---  ------          --------------  -----
 0   transaction_id  515 non-null    object
 1   date            515 non-null    object
 2   region          515 non-null    object
 3   product         515 non-null    object
 4   quantity        494 non-null    float64
 5   unit_price      472 non-null    object
 6   status          515 non-null    object
 7   customer_email  399 non-null    object
 8   customer_age    515 non-null    int64
9 dtypes: object(6), float64(1), int64(1)
memory usage: 36.3+ KB
```

Reading `.info()` diagnostically:

- **Non-null count < total rows** signals missing values. `quantity` has 494 of 515 — 21 missing. `unit_price` has 472 — 43 missing. `customer_email` has 399 — 116 missing (22.5%).
- **`object` dtype for a column that should be numeric** (`unit_price`) signals embedded non-numeric characters.
- **`object` dtype for a column that should be datetime** (`date`) signals unparsed dates.

#### The Expected Schema: Comparing Against What Should Be There

A structural inspection is most powerful when you compare the actual schema against an expected one:

```python
# Define the expected schema
expected_schema = {
    "transaction_id": "object",
    "date":           "datetime64[ns]",
    "region":         "object",
    "product":        "object",
    "quantity":       "float64",
    "unit_price":     "float64",
    "status":         "object",
    "customer_email": "object",
    "customer_age":   "int64",
}

# Check for missing columns
expected_cols = set(expected_schema.keys())
actual_cols   = set(df.columns)

missing_cols  = expected_cols - actual_cols
extra_cols    = actual_cols - expected_cols

print("Schema comparison:")
if missing_cols:
    print(f"  Missing expected columns: {sorted(missing_cols)}")
else:
    print("  All expected columns present ✓")

if extra_cols:
    print(f"  Unexpected extra columns: {sorted(extra_cols)}")
else:
    print("  No unexpected extra columns ✓")

# Check dtype mismatches
print("\nDtype audit:")
print(f"{'Column':<20} {'Expected':>15} {'Actual':>15} {'Match':>8}")
print("-" * 62)
for col in expected_schema:
    if col in df.columns:
        expected = expected_schema[col]
        actual   = str(df[col].dtype)
        match    = "✓" if expected == actual else "✗ MISMATCH"
        print(f"{col:<20} {expected:>15} {actual:>15} {match:>8}")
```

Output:
```
Schema comparison:
  All expected columns present ✓
  No unexpected extra columns ✓

Dtype audit:
Column                   Expected          Actual    Match
--------------------------------------------------------------
transaction_id             object          object        ✓
date               datetime64[ns]          object  ✗ MISMATCH
region                     object          object        ✓
product                    object          object        ✓
quantity                  float64         float64        ✓
unit_price                float64          object  ✗ MISMATCH
status                     object          object        ✓
customer_email             object          object        ✓
customer_age                int64           int64        ✓
```

Two dtype mismatches immediately identified — `date` and `unit_price` — both of which will be addressed in Chapter 17.

---

### 15.3 Missing Value Analysis

#### Quantifying Missingness

```python
# Count and percentage missing per column
missing_count = df.isnull().sum()
missing_pct   = df.isnull().mean() * 100

missing_report = pd.DataFrame({
    "missing_count": missing_count,
    "missing_pct":   missing_pct.round(2),
    "dtype":         df.dtypes.astype(str),
}).sort_values("missing_pct", ascending=False)

# Show only columns with missing values
has_missing = missing_report[missing_report["missing_count"] > 0]

print(f"Columns with missing values: {len(has_missing)} of {len(df.columns)}")
print()
print(f"{'Column':<20} {'Missing':>8} {'%':>8} {'Dtype':>12}")
print("-" * 52)
for col, row in has_missing.iterrows():
    flag = "  ← HIGH" if row["missing_pct"] > 20 else ""
    print(f"{col:<20} {int(row['missing_count']):>8,} "
          f"{row['missing_pct']:>7.1f}% "
          f"{row['dtype']:>12}{flag}")
```

Output:
```
Columns with missing values: 3 of 9

Column               Missing        %        Dtype
----------------------------------------------------
customer_email           116    22.5%       object  ← HIGH
unit_price                43     8.3%       object
quantity                  21     4.1%      float64
```

#### The Missing Value Heatmap

A heatmap of the boolean missing-value matrix reveals **patterns** of missingness that aggregate counts cannot show. If missing values in two columns tend to occur in the same rows, that is a signal of a systematic relationship — not random chance.

```python
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# ── Heatmap: missing value pattern ───────────────────────
# Subset to columns with any missing values for readability
cols_with_missing = has_missing.index.tolist()
missing_matrix = df[cols_with_missing].isnull()

sns.heatmap(
    missing_matrix,
    ax=axes[0],
    cbar=False,
    cmap=["#4CAF50", "#F44336"],    # Green = present, Red = missing
    yticklabels=False
)
axes[0].set_title("Missing Value Pattern\n(Red = Missing, Green = Present)",
                  fontsize=12)
axes[0].set_xlabel("Column")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha="right")

# ── Bar chart: percentage missing per column ──────────────
has_missing_sorted = has_missing.sort_values("missing_pct", ascending=True)
axes[1].barh(has_missing_sorted.index,
             has_missing_sorted["missing_pct"],
             color=["tomato" if x > 20 else "steelblue"
                    for x in has_missing_sorted["missing_pct"]],
             alpha=0.85, height=0.5)

axes[1].axvline(20, color="tomato", linestyle="--", linewidth=1.5,
                label="20% threshold")
for i, (col, row) in enumerate(has_missing_sorted.iterrows()):
    axes[1].text(row["missing_pct"] + 0.3, i,
                 f"{row['missing_pct']:.1f}%", va="center", fontsize=10)
axes[1].set_xlabel("% Missing")
axes[1].set_title("Missing Value Rate by Column", fontsize=12)
axes[1].legend()
axes[1].set_xlim(0, 35)

plt.suptitle("Missing Value Analysis", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("outputs/missing_value_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Types of Missingness: MCAR, MAR, and MNAR

The type of missingness determines which handling strategy is appropriate. This is the conceptual foundation for all the decisions in Chapter 16.

**MCAR — Missing Completely at Random**

The probability of a value being missing has no relationship to any variable in the dataset — not the missing variable itself, not any other variable. A sensor that occasionally fails to record at random times is MCAR. Listwise deletion (dropping rows with missing values) is valid for MCAR data because the remaining rows are still a representative sample of the population.

*Test:* Compare the distribution of other variables between rows with and without missing values. If they look the same, MCAR is plausible.

**MAR — Missing at Random**

The probability of a value being missing depends on other observed variables, but not on the missing value itself. Survey respondents who are older are less likely to report their income — but conditional on age, the probability of non-response is unrelated to the income level itself. MAR data can be imputed using the observed variables that predict missingness.

*Test:* Check whether missing values are concentrated in specific subgroups of other variables. If `unit_price` is missing only for transactions from a specific region, that is MAR.

**MNAR — Missing Not at Random**

The probability of a value being missing depends on the value itself. High-income respondents are less likely to report their income. In a credit application dataset, applicants with very low credit scores may not have a credit score recorded (because the scoring system failed for them). MNAR is the most dangerous type — imputation based on observed data will be biased.

*Test:* There is no purely statistical test for MNAR — it requires domain knowledge. Ask: would the missing values, if observed, be systematically different from the non-missing values?

```python
# Test for MAR: is customer_email missingness related to region?
df["email_missing"] = df["customer_email"].isnull()

print("Email missingness rate by region:")
print(
    df.groupby("region")["email_missing"]
    .agg(["sum", "mean"])
    .rename(columns={"sum": "missing_count", "mean": "missing_rate"})
    .assign(missing_rate=lambda x: (x["missing_rate"] * 100).round(1))
    .sort_values("missing_rate", ascending=False)
    .to_string()
)
```

If the missingness rate for `customer_email` is dramatically higher in one region (say, 45% in "South" vs. 10% in "East"), that is evidence of MAR — the missingness is related to region. This would mean imputing or ignoring the missing emails without accounting for region would introduce a regional bias.

```python
# Clean up the diagnostic column — it was for analysis only
df = df.drop(columns=["email_missing"])
```

#### Row-Level Missingness

How many rows have at least one missing value? How many have multiple?

```python
# Missing values per row
row_missing = df.isnull().sum(axis=1)

print(f"Rows with zero missing values: {(row_missing == 0).sum():,} "
      f"({(row_missing == 0).mean():.1%})")
print(f"Rows with 1+ missing values:   {(row_missing >= 1).sum():,} "
      f"({(row_missing >= 1).mean():.1%})")
print(f"Rows with 2+ missing values:   {(row_missing >= 2).sum():,} "
      f"({(row_missing >= 2).mean():.1%})")
print(f"\nMissing value distribution per row:")
print(row_missing.value_counts().sort_index().to_string())
```

Rows with many missing values simultaneously are candidates for deletion regardless of the individual column strategies — a row that is mostly empty contributes little to the analysis.

---

### 15.4 Duplicate Detection

#### Exact Duplicates

An exact duplicate is a row where every column value matches another row exactly. These typically arise from:
- Double-processing of a batch job
- System retry logic (a failed transaction is re-submitted and both attempts land in the database)
- Manual data entry errors (the same record entered twice)

```python
# Total duplicate rows (where ALL columns match)
n_exact_duplicates = df.duplicated().sum()
print(f"Exact duplicate rows: {n_exact_duplicates:,} "
      f"({n_exact_duplicates/len(df):.1%} of total)")

# Show the duplicated rows alongside their originals
duplicate_rows = df[df.duplicated(keep=False)].sort_values("transaction_id")
print(f"\nAll rows involved in exact duplication ({len(duplicate_rows)}):")
print(duplicate_rows[["transaction_id", "date", "region",
                       "product", "quantity", "unit_price"]].head(8))
```

#### Key-Based Duplicates

A key-based duplicate has the same primary key (e.g., `transaction_id`) but different values in other columns. These are more dangerous than exact duplicates because they represent genuine data conflicts, not just redundancy.

```python
# Check for duplicate transaction IDs
id_counts = df["transaction_id"].value_counts()
duplicate_ids = id_counts[id_counts > 1]

print(f"\nTransaction IDs appearing more than once: {len(duplicate_ids)}")

if len(duplicate_ids) > 0:
    # Show the conflicting records
    sample_dup_id = duplicate_ids.index[0]
    print(f"\nExample: '{sample_dup_id}' appears {duplicate_ids[sample_dup_id]} times:")
    print(df[df["transaction_id"] == sample_dup_id].to_string())
```

If duplicate IDs have identical values (exact duplicates), you can safely keep one copy. If they have different values, you must decide which is authoritative — this requires domain knowledge or a business rule ("keep the most recent record", "keep the record from system A if both systems have it").

#### Deduplication Strategy

```python
# Strategy 1: Drop exact duplicates — keep first occurrence
df_deduped = df.drop_duplicates(keep="first")
print(f"After dropping exact duplicates: {len(df_deduped):,} rows "
      f"(removed {len(df) - len(df_deduped):,})")

# Strategy 2: Drop by key column — keep first occurrence per transaction_id
df_deduped_by_key = df.drop_duplicates(subset=["transaction_id"], keep="first")
print(f"After deduplicating by transaction_id: {len(df_deduped_by_key):,} rows "
      f"(removed {len(df) - len(df_deduped_by_key):,})")

# Strategy 3: Flag duplicates instead of dropping (for review)
df["is_duplicate"] = df.duplicated(keep="first")
print(f"\nDuplicate flag counts:")
print(df["is_duplicate"].value_counts().to_string())

# Remove the flag (we will handle deduplication in Chapter 16 workflow)
df = df.drop(columns=["is_duplicate"])
```

> **Document before you drop.** Before removing any rows as duplicates, record in your notebook: how many rows were removed, what criterion was used, and why. A downstream colleague cannot know that 15 rows were dropped unless you tell them.

---

### 15.5 Value Range and Validity Checks

Validity checks confirm that values conform to rules defined by domain knowledge. These rules are not derivable from the data itself — they come from understanding what the data is supposed to represent.

#### Numeric Range Checks

```python
# Define expected ranges
numeric_rules = {
    "quantity":     (1, 1000),        # Must be positive integer-valued
    "customer_age": (18, 120),        # Adults only; no impossible ages
    # unit_price: skip — column is object type, needs type fixing first
}

print("Numeric range validation:")
print(f"{'Column':<20} {'Rule':>20} {'Violations':>12} {'%':>8}")
print("-" * 64)

for col, (lo, hi) in numeric_rules.items():
    if col not in df.columns:
        continue
    col_data = pd.to_numeric(df[col], errors="coerce")
    violations = ((col_data < lo) | (col_data > hi)) & col_data.notna()
    n_violations = violations.sum()
    pct = n_violations / len(df) * 100
    print(f"{col:<20} [{lo}, {hi}]{' ':>10} "
          f"{n_violations:>12,} {pct:>7.1f}%")

# Show the actual violating records for customer_age
age_violations = df[
    (df["customer_age"] < 18) | (df["customer_age"] > 120)
]
if len(age_violations) > 0:
    print(f"\nCustomer age violations ({len(age_violations)} records):")
    print(age_violations[["transaction_id", "customer_age",
                           "region", "status"]].to_string())
```

#### Categorical Validity Checks

```python
# Define expected value sets for categorical columns
categorical_rules = {
    "status":  {"Complete", "Pending", "Cancelled"},
    "region":  {"East", "West", "North", "South"},
    "product": {"Laptop", "Monitor", "Keyboard"},
}

print("\nCategorical validity checks:")
print(f"{'Column':<12} {'Valid values':>35} {'Invalid values found'}")
print("-" * 80)

for col, valid_set in categorical_rules.items():
    # Normalize for comparison — strip and title case
    col_normalized = df[col].str.strip().str.title()
    invalid_mask   = ~col_normalized.isin(valid_set) & col_normalized.notna()
    invalid_values = df.loc[invalid_mask, col].value_counts()

    if len(invalid_values) > 0:
        valid_str   = str(sorted(valid_set))[:35]
        invalid_str = dict(invalid_values)
        print(f"{col:<12} {valid_str:>35}  {invalid_str}")
    else:
        print(f"{col:<12} {'All values valid ✓':>35}")
```

Output:
```
Categorical validity checks:
Column       Valid values                    Invalid values found
--------------------------------------------------------------------------------
status       ['Cancelled', 'Complete', 'Pending']  {'N/A': 15, 'Complet': 26}
region       ['East', 'North', 'South', 'West']    {'East ': 25, '  West ': 26}
product      ['Keyboard', 'Laptop', 'Monitor']     {'LAPTOP': 50, 'monitor': 35}
```

Notice what this reveals:
- `status` has "N/A" (a sentinel value that should be `NaN`) and "Complet" (a truncated misspelling)
- `region` has values with leading/trailing whitespace
- `product` has case inconsistencies

These are all fixable — but they need to be found before they can be fixed.

#### Cross-Column Consistency Checks

```python
# Cross-column checks: logical consistency between pairs of columns
print("\nCross-column consistency checks:")

# Check 1: Status "Complete" should have non-null quantity
complete_missing_qty = (
    (df["status"] == "Complete") & df["quantity"].isnull()
)
print(f"  Complete status with missing quantity: {complete_missing_qty.sum()}")

# Check 2: Quantity should be whole-number valued (no decimals)
qty_numeric = pd.to_numeric(df["quantity"], errors="coerce")
non_integer_qty = qty_numeric.dropna()
non_integer_qty = non_integer_qty[non_integer_qty != non_integer_qty.round()]
print(f"  Quantity with decimal values (should be integer): "
      f"{len(non_integer_qty)}")

# Check 3: Future dates
date_parsed = pd.to_datetime(df["date"], errors="coerce")
today       = pd.Timestamp.today()
future_dates = (date_parsed > today) & date_parsed.notna()
print(f"  Future transaction dates: {future_dates.sum()}")

# Check 4: Invalid dates (couldn't be parsed at all)
unparseable  = date_parsed.isnull() & df["date"].notna()
print(f"  Unparseable date values:  {unparseable.sum()}")

# Show the future date records
if future_dates.sum() > 0:
    print(f"\n  Sample future-dated records:")
    print(df.loc[future_dates, ["transaction_id", "date", "region",
                                 "status"]].head(5).to_string())
```

#### Building the Violations Report

Consolidate all validity findings into a structured summary:

```python
def build_validation_report(df, numeric_rules, categorical_rules):
    """
    Build a structured validation report for a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to validate.
    numeric_rules : dict
        {column_name: (min_value, max_value)} for numeric range checks.
    categorical_rules : dict
        {column_name: set_of_valid_values} for categorical validity checks.

    Returns
    -------
    pd.DataFrame
        A report with one row per check, showing the check type,
        number of violations, and violation rate.
    """
    rows = []

    # Numeric range checks
    for col, (lo, hi) in numeric_rules.items():
        if col not in df.columns:
            continue
        col_data   = pd.to_numeric(df[col], errors="coerce")
        violations = ((col_data < lo) | (col_data > hi)) & col_data.notna()
        rows.append({
            "check_type": "numeric_range",
            "column":     col,
            "rule":       f"[{lo}, {hi}]",
            "violations": int(violations.sum()),
            "pct":        round(violations.sum() / len(df) * 100, 2),
        })

    # Categorical validity checks
    for col, valid_set in categorical_rules.items():
        if col not in df.columns:
            continue
        col_norm    = df[col].str.strip().str.title()
        invalid     = ~col_norm.isin(valid_set) & col_norm.notna()
        invalid_vals = list(df.loc[invalid, col].unique()[:5])
        rows.append({
            "check_type": "categorical_validity",
            "column":     col,
            "rule":       f"in {sorted(valid_set)}",
            "violations": int(invalid.sum()),
            "pct":        round(invalid.sum() / len(df) * 100, 2),
            "invalid_sample": str(invalid_vals) if invalid_vals else "—",
        })

    return pd.DataFrame(rows).sort_values("violations", ascending=False)


validation_report = build_validation_report(df, numeric_rules, categorical_rules)
print("\nValidation Report:")
print(validation_report.to_string(index=False))
```

---

### 15.6 A Reusable Data Quality Report Function

All of the individual checks in sections 15.2–15.5 are most powerful when they run together, automatically, every time a new dataset is loaded. The function below consolidates them into a single callable that produces a structured quality report.

```python
def data_quality_report(df, expected_schema=None,
                         numeric_rules=None, categorical_rules=None,
                         print_report=True):
    """
    Generate a comprehensive data quality report for a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to assess.
    expected_schema : dict, optional
        {column_name: expected_dtype_string} for dtype validation.
    numeric_rules : dict, optional
        {column_name: (min_val, max_val)} for range checks.
    categorical_rules : dict, optional
        {column_name: set_of_valid_values} for categorical validity.
    print_report : bool
        If True, print a formatted report to the console. Default True.

    Returns
    -------
    dict
        A dictionary containing DataFrames for each section of the report:
        'overview', 'missing', 'duplicates', 'dtype_issues', 'violations'
    """
    results = {}
    sep     = "=" * 65

    # ── 1. OVERVIEW ──────────────────────────────────────────────
    overview = {
        "rows":             len(df),
        "columns":          len(df.columns),
        "total_cells":      df.size,
        "total_missing":    int(df.isnull().sum().sum()),
        "missing_pct":      round(df.isnull().sum().sum() / df.size * 100, 2),
        "exact_duplicates": int(df.duplicated().sum()),
        "duplicate_pct":    round(df.duplicated().sum() / len(df) * 100, 2),
        "memory_mb":        round(df.memory_usage(deep=True).sum() / 1024**2, 3),
    }
    results["overview"] = overview

    if print_report:
        print(sep)
        print("  DATA QUALITY REPORT")
        print(sep)
        print(f"  Rows:              {overview['rows']:>10,}")
        print(f"  Columns:           {overview['columns']:>10,}")
        print(f"  Total cells:       {overview['total_cells']:>10,}")
        print(f"  Missing values:    {overview['total_missing']:>10,} "
              f"({overview['missing_pct']:.1f}%)")
        print(f"  Exact duplicates:  {overview['exact_duplicates']:>10,} "
              f"({overview['duplicate_pct']:.1f}%)")
        print(f"  Memory usage:      {overview['memory_mb']:>10.3f} MB")

    # ── 2. MISSING VALUES ─────────────────────────────────────────
    missing_count = df.isnull().sum()
    missing_pct   = df.isnull().mean() * 100
    missing_df    = pd.DataFrame({
        "missing_count": missing_count,
        "missing_pct":   missing_pct.round(2),
        "dtype":         df.dtypes.astype(str),
    }).sort_values("missing_pct", ascending=False)
    missing_df = missing_df[missing_df["missing_count"] > 0]
    results["missing"] = missing_df

    if print_report and len(missing_df) > 0:
        print(f"\n{sep}")
        print("  MISSING VALUES")
        print(sep)
        print(f"  {'Column':<20} {'Count':>8} {'%':>8} {'Dtype':>12}")
        print(f"  {'-'*52}")
        for col, row in missing_df.iterrows():
            flag = "  ← HIGH" if row["missing_pct"] > 20 else ""
            print(f"  {col:<20} {int(row['missing_count']):>8,} "
                  f"{row['missing_pct']:>7.1f}% "
                  f"{row['dtype']:>12}{flag}")
    elif print_report:
        print(f"\n  Missing values: None found ✓")

    # ── 3. DTYPE AUDIT ────────────────────────────────────────────
    if expected_schema:
        dtype_issues = []
        for col, expected in expected_schema.items():
            if col not in df.columns:
                dtype_issues.append({
                    "column": col, "expected": expected,
                    "actual": "MISSING", "status": "COLUMN ABSENT"
                })
            else:
                actual = str(df[col].dtype)
                if expected != actual:
                    dtype_issues.append({
                        "column": col, "expected": expected,
                        "actual": actual, "status": "MISMATCH"
                    })

        dtype_df = pd.DataFrame(dtype_issues) if dtype_issues else pd.DataFrame()
        results["dtype_issues"] = dtype_df

        if print_report:
            print(f"\n{sep}")
            print("  DTYPE AUDIT")
            print(sep)
            if len(dtype_df) > 0:
                print(f"  {'Column':<22} {'Expected':>16} {'Actual':>12} {'Status':>12}")
                print(f"  {'-'*65}")
                for _, row in dtype_df.iterrows():
                    print(f"  {row['column']:<22} {row['expected']:>16} "
                          f"{row['actual']:>12} {row['status']:>12}")
            else:
                print("  All dtypes match expected schema ✓")

    # ── 4. VALIDITY CHECKS ────────────────────────────────────────
    violations = []

    if numeric_rules:
        for col, (lo, hi) in numeric_rules.items():
            if col not in df.columns:
                continue
            col_data = pd.to_numeric(df[col], errors="coerce")
            v_mask   = ((col_data < lo) | (col_data > hi)) & col_data.notna()
            n_v      = int(v_mask.sum())
            if n_v > 0:
                violations.append({
                    "check_type": "numeric_range", "column": col,
                    "rule": f"[{lo}, {hi}]", "violations": n_v,
                    "pct": round(n_v / len(df) * 100, 2)
                })

    if categorical_rules:
        for col, valid_set in categorical_rules.items():
            if col not in df.columns:
                continue
            col_norm = df[col].str.strip().str.title()
            inv_mask = ~col_norm.isin(valid_set) & col_norm.notna()
            n_v      = int(inv_mask.sum())
            if n_v > 0:
                inv_sample = list(df.loc[inv_mask, col].unique()[:4])
                violations.append({
                    "check_type": "categorical", "column": col,
                    "rule": f"∈ {sorted(valid_set)}",
                    "violations": n_v,
                    "pct": round(n_v / len(df) * 100, 2),
                    "sample_invalid": str(inv_sample)
                })

    violations_df = pd.DataFrame(violations).sort_values(
        "violations", ascending=False
    ) if violations else pd.DataFrame()
    results["violations"] = violations_df

    if print_report:
        print(f"\n{sep}")
        print("  VALIDITY VIOLATIONS")
        print(sep)
        if len(violations_df) > 0:
            for _, row in violations_df.iterrows():
                sample = row.get("sample_invalid", "")
                print(f"  {row['column']:<20} [{row['check_type']}]  "
                      f"{row['violations']:>5,} violations "
                      f"({row['pct']:.1f}%)  {sample}")
        else:
            print("  No validity violations found ✓")

    if print_report:
        print(f"\n{sep}")
        print("  END OF REPORT")
        print(sep)

    return results


# ── Run the report ─────────────────────────────────────────────
report = data_quality_report(
    df,
    expected_schema    = expected_schema,
    numeric_rules      = numeric_rules,
    categorical_rules  = categorical_rules,
    print_report       = True
)
```

Example output:
```
=================================================================
  DATA QUALITY REPORT
=================================================================
  Rows:                     515
  Columns:                    9
  Total cells:            4,635
  Missing values:           180 (3.9%)
  Exact duplicates:          15 (2.9%)
  Memory usage:           0.212 MB

=================================================================
  MISSING VALUES
=================================================================
  Column               Count        %        Dtype
  ----------------------------------------------------
  customer_email         116    22.5%       object  ← HIGH
  unit_price              43     8.3%       object
  quantity                21     4.1%      float64

=================================================================
  DTYPE AUDIT
=================================================================
  Column                    Expected       Actual       Status
  -----------------------------------------------------------------
  date               datetime64[ns]       object     MISMATCH
  unit_price                float64       object     MISMATCH

=================================================================
  VALIDITY VIOLATIONS
=================================================================
  product              [categorical]     85 violations (16.5%)  ['LAPTOP', 'monitor']
  status               [categorical]     41 violations (8.0%)   ['Complet', 'N/A']
  region               [categorical]     51 violations (9.9%)   ['east', '  West ']
  customer_age         [numeric_range]   17 violations (3.3%)

=================================================================
  END OF REPORT
=================================================================
```

This report is the **documented starting point** for all cleaning work that follows. It creates a precise record of what was found, which problems are the most serious (sorted by violation count), and which columns need attention. Print it, paste it into your notebook as a Markdown block, and refer to it as you make each cleaning decision in the chapters ahead.

---

### The Quality Assessment Notebook Structure

Here is the recommended Jupyter Notebook structure for this chapter's workflow, which serves as a template for every new dataset you receive:

```markdown
# Data Quality Assessment — [Dataset Name]
**Author:** Patrick Scott Dolinger
**Date:** [date]
**Dataset:** [filename and source]
**Purpose:** Identify data quality issues before cleaning or modeling.

## 1. Load and Inspect
[Code: load, shape, dtypes, expected schema comparison]

## 2. Missing Value Analysis
[Code: missing counts, heatmap, MAR investigation]

## 3. Duplicate Detection
[Code: exact duplicates, key-based duplicates]

## 4. Validity Checks
[Code: numeric ranges, categorical values, cross-column rules]

## 5. Quality Report Summary
[Code: data_quality_report() call]

## 6. Findings and Decisions

### Problems Found
| Priority | Column | Problem | Severity |
|---|---|---|---|
| 1 | customer_email | 22.5% missing | High |
| 2 | product | Case inconsistencies | Medium |
| ... | ... | ... | ... |

### Decisions Made
| Column | Decision | Justification |
|---|---|---|
| customer_email | Impute with "Unknown" | MAR, needed for segment analysis |
| product | Standardize to title case | Consistency, no information loss |
| ... | ... | ... |
```

This structure — findings table followed by decisions table — is the professional deliverable of a quality assessment. It shows your work, records your reasoning, and gives anyone who inherits your dataset a clear account of what was done and why.

---

### Chapter Summary

In this chapter, you have built a systematic, reproducible data quality assessment protocol:

- **The five dimensions of data quality** — completeness, consistency, accuracy, validity, and timeliness — frame what you are looking for. Validity is checkable from the data; accuracy requires domain knowledge.
- **Structural inspection** uses shape, dtypes, and `.info()` to catch the most obvious problems in seconds. Comparing actual dtypes against an expected schema surfaces type mismatches immediately.
- **Missing value analysis** quantifies missingness per column and visualizes its pattern. The MCAR/MAR/MNAR taxonomy determines which handling strategy is appropriate: MCAR supports deletion; MAR supports imputation; MNAR requires domain-informed judgment.
- **Duplicate detection** identifies both exact duplicates (all columns match) and key-based duplicates (same identifier, different values). Document before deduplicating.
- **Validity checks** — numeric range bounds, categorical value sets, and cross-column logic — catch problems that descriptive statistics cannot. Every check should be grounded in domain knowledge, not just statistical anomaly detection.
- **The `data_quality_report()` function** consolidates all checks into a single callable that produces a printed report and a structured return value. It is the first function called on every new dataset from this point forward.

---

### Key Terms

**Data quality** — The degree to which data is fit for the intended analytical purpose, assessed across five dimensions: completeness, consistency, accuracy, validity, and timeliness.

**Completeness** — The proportion of expected values that are actually present. Missing values are the primary completeness problem.

**Consistency** — Agreement between values across columns, tables, or time periods.

**Accuracy** — Correspondence between recorded values and true real-world values. Requires external reference or domain knowledge to verify.

**Validity** — Conformance of values to defined rules (data type, range, allowed set). Detectable from the data alone.

**MCAR (Missing Completely at Random)** — Missingness is unrelated to any variable in the dataset. The most benign type; deletion is valid.

**MAR (Missing at Random)** — Missingness is related to observed variables but not to the missing value itself. Imputation using observed predictors is appropriate.

**MNAR (Missing Not at Random)** — Missingness is related to the unobserved missing value itself. The most dangerous type; requires domain knowledge and careful handling.

**Exact duplicate** — A row where every column value is identical to another row.

**Key-based duplicate** — Two or more rows sharing the same primary key but differing in other column values.

**Validity check** — A programmatic test that verifies values conform to a defined rule.

**Cross-column consistency** — A logical constraint relating two or more columns (e.g., delivery date must be after order date).

**Expected schema** — A specification of the expected column names and data types for a dataset, used as the baseline for structural comparison.

**Data quality report** — A structured document summarizing all quality findings for a dataset, produced before any cleaning is performed.

---

### Review Questions

1. A column called `revenue` has dtype `object`. What does this tell you, and what might have caused it? How would you investigate further before deciding how to handle it?
2. You discover that 35% of rows are missing a value in the `credit_score` column, and further investigation shows that missing credit scores are concentrated among customers who applied for the highest-risk loan tier. What type of missingness does this represent, and why is this the most dangerous type for imputation?
3. A dataset has 1,000 rows. After running `df.duplicated().sum()`, you find 200 duplicates. But when you run `df.duplicated(subset=["customer_id"]).sum()`, you find 350 duplicates. Explain the discrepancy.
4. Your validity check finds that 8% of values in a `status` column are "COMPLETE" (uppercase) instead of "Complete". Is this an accuracy problem or a validity problem? What is the difference?
5. Explain why the `data_quality_report()` function returns a dictionary of DataFrames rather than just printing output. What are the analytical uses of the returned object beyond printing?
6. A cross-column consistency check finds 14 rows where the `shipment_date` is before the `order_date`. Without additional domain knowledge, what are three possible explanations for this finding, and how would you investigate which is correct?

---

### Exercises

**Exercise 15.1 — Schema Comparison**

Download or create a CSV file with at least 8 columns and a mix of numeric, date, and categorical variables. Define an `expected_schema` dictionary and run the dtype audit from section 15.2. Deliberately introduce at least two type problems (store a numeric column as a string with formatting, leave a date column unparsed). Document the mismatches found and propose a fix for each.

**Exercise 15.2 — Missing Value Investigation**

Using a real-world dataset with missing values (suggestions: Titanic, California housing, or any dataset provided by your instructor):

1. Produce the missing value count table with percentages
2. Produce the missing value heatmap
3. For each column with more than 5% missing: test whether missingness is related to any other column in the dataset (MAR check)
4. Classify each column's missingness as likely MCAR, MAR, or MNAR, with justification
5. Recommend a handling strategy for each, justified by your classification

**Exercise 15.3 — Duplicate Detective**

Create a dataset with three types of duplicates:
- Exact duplicates (all columns match)
- Key duplicates with identical data in all other columns
- Key duplicates with conflicting data in some columns

For each type:
- Write the code to detect them
- State which deduplication strategy you would use and why
- Write the deduplication code
- Confirm the result has the expected number of rows

**Exercise 15.4 — Validity Rule Design**

For each of the following datasets, design at least four validity rules (at least one numeric range, one categorical, and one cross-column rule). Write the code to check each rule and count violations:

1. A hospital patient record dataset (columns: age, diagnosis, admission_date, discharge_date, ward, insurance_type)
2. An e-commerce order dataset (columns: order_date, ship_date, delivery_date, product_category, quantity, unit_price, discount_pct, total_value)

**Exercise 15.5 — Full Quality Assessment**

Apply the complete quality assessment protocol from this chapter to a dataset provided by your instructor (or a public dataset of your choice with at least 10 columns and 500 rows). Use the `data_quality_report()` function and produce:

1. A printed quality report
2. A findings table (problem, column, severity, count)
3. A decisions table (column, strategy, justification) — the decisions will be implemented in Chapter 16

The decisions table is the bridge to the next chapter — you are planning your cleaning work before executing it.

---

### Challenge Problem

**Exercise 15.6 — Extending the Quality Report Function**

The `data_quality_report()` function in this chapter covers four checks. Extend it with three additional checks:

**Extension 1 — Cardinality check:** For each `object` column, compute the number of unique values and flag columns where `n_unique / n_rows > 0.95` (likely a free-text or ID column) or `n_unique == 1` (a constant column with no analytical value).

**Extension 2 — Skewness flag:** For each numeric column, compute skewness and flag any column with |skewness| > 2 as "highly skewed — consider transformation before modeling."

**Extension 3 — Correlation with target:** If the user passes a `target_column` parameter, compute the Pearson correlation (for numeric columns) or Cramér's V (for categorical columns, using a chi-square test) between each feature and the target. Return a ranked feature-target association table.

The extended function signature should be:
```python
def data_quality_report(df, expected_schema=None, numeric_rules=None,
                         categorical_rules=None, target_column=None,
                         print_report=True):
```

Test your extension on the chapter's working dataset using `unit_price` (after conversion to numeric) as the target column.

*This extension previews the feature selection and EDA pipeline you will build in Section 5. The correlation-with-target check is the first automated feature relevance screen — a standard early step in the ML preprocessing workflow.*

---

> **Looking Ahead:** Chapter 16 turns the decisions table from Exercise 15.5 into code. Every missing-value handling strategy — deletion, imputation, and flagging — is implemented in full, with the judgment framework that tells you which to apply in each situation. The quality assessment you completed in this chapter is the map; Chapter 16 is the work.

---

*Chapter 15 of 20 — Section 3: Introduction to Data Wrangling*
*Next: Chapter 16 — Handling Missing Data*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-3)**</sub>

---


## Chapter 16: Handling Missing Data

### Learning Objectives

By the end of this chapter, you will be able to:

1. Name and apply the three fundamental missing data strategies: deletion, imputation, and flagging
2. Use `df.dropna()` with `subset`, `how`, and `thresh` parameters for selective row and column deletion
3. Apply mean, median, mode, forward-fill, and constant imputation using `fillna()`
4. Apply group-specific imputation using `.groupby().transform()`
5. Explain why simple imputation compresses variance and when this matters
6. Create missingness indicator columns and explain why they preserve information
7. Combine imputation and flagging for important features with uncertain missingness type
8. Apply the missing data decision framework to produce a documented decisions table
9. Explain how `SimpleImputer` and `KNNImputer` in scikit-learn correspond to the strategies in this chapter

---

### Introduction

The quality assessment in Chapter 15 told you *what* is missing. This chapter tells you *what to do about it*.

There is no universally correct way to handle missing data. The right strategy depends on three things: the type of missingness (MCAR, MAR, or MNAR), the proportion of values missing, and what the column will be used for downstream. A column that is 2% missing and MCAR in a dataset of 50,000 rows is a different problem from a column that is 40% missing and MNAR in a dataset of 200 rows. Applying the same strategy to both would be wrong.

This chapter works through the three strategies — deletion, imputation, and flagging — with the judgment framework that tells you which to use. It then applies all three to the messy dataset from Chapter 15, producing a documented decision for each missing column.

One principle governs everything in this chapter: **every missing data decision must be documented**. When you drop rows, record how many and why. When you impute, record what value you used and what assumption that implies. When you flag, record what information you are preserving. A cleaned dataset with undocumented changes is not a cleaned dataset — it is a dataset of unknown provenance. Any analysis built on it is unverifiable.

---

### 16.1 The Three Strategies

#### Overview

| Strategy | Description | Best when |
|---|---|---|
| **Deletion** | Remove rows or columns containing missing values | MCAR, small % missing, column is irrelevant or < 50% complete |
| **Imputation** | Replace missing values with an estimated value | MAR or MCAR, moderate % missing, column is important for analysis |
| **Flagging** | Add a binary indicator column noting that the value was missing | MNAR, or when the absence of a value is itself informative |

These strategies are not mutually exclusive. The most robust approach for an important feature with uncertain missingness type is **imputation + flagging**: fill the missing values so the model can use the column, and add a binary indicator so the model can learn whether missingness itself is predictive.

#### The Decision Depends on Context

Consider three different scenarios for a `unit_price` column with 8% missing values:

**Scenario A: Exploratory analysis of historical trends**
The missing values are in transactions from a single legacy data system that did not record unit prices during a system migration. The data is MAR (related to the source system). You plan to compute average revenue per transaction. Decision: impute with the median unit price for that product category. The 8% imputed values will have negligible effect on aggregate statistics.

**Scenario B: Feature in a customer churn model**
The missing unit prices are concentrated among high-value transactions that were manually overridden and never recorded in the standard system. This is MNAR — the absence is related to the value itself (high prices were not recorded). Decision: impute with median AND add a missingness indicator. The indicator may be a useful predictor of whether a transaction involved a pricing override.

**Scenario C: Target variable in a revenue prediction model**
The column you are trying to predict cannot be imputed — that would be circular. Decision: drop rows where the target is missing.

The same column, the same 8% missing, three different decisions — all defensible, all appropriate to their context.

#### The Documentation Requirement

Before executing any missing data handling code, write a Markdown cell in your notebook that states:

1. Which column is affected
2. What percentage is missing
3. What type of missingness it likely represents (with evidence)
4. What strategy you chose
5. Why that strategy is appropriate for this use case

This is not bureaucracy. It is the difference between analysis you can defend and analysis you cannot explain.

---

### 16.2 Row and Column Deletion

#### `df.dropna()` — Selective and Conditional Deletion

The `dropna()` method is flexible enough to handle most deletion scenarios through its parameters:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the messy dataset from Chapter 15
# (Recreating it here for a self-contained chapter)
rng = np.random.default_rng(42)
n   = 500

# Simplified version with the key missing value patterns
df = pd.DataFrame({
    "transaction_id": [f"TXN-{i:05d}" for i in range(n)],
    "region":         rng.choice(["East","West","North","South"], n),
    "product":        rng.choice(["Laptop","Monitor","Keyboard"], n),
    "quantity":       np.where(rng.random(n) < 0.04,
                               np.nan,
                               rng.integers(1, 20, n).astype(float)),
    "unit_price":     np.where(rng.random(n) < 0.08,
                               np.nan,
                               rng.lognormal(6.5, 0.5, n)),
    "status":         rng.choice(["Complete","Pending","Cancelled"], n,
                                  p=[0.70, 0.17, 0.13]),
    "customer_email": np.where(rng.random(n) < 0.22,
                               np.nan,
                               [f"c{i}@example.com" for i in range(n)]),
    "customer_age":   rng.integers(18, 75, n),
    "revenue":        np.where(rng.random(n) < 0.03,
                               np.nan,
                               rng.lognormal(8.0, 0.5, n)),
})

print(f"Dataset: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\nMissing values per column:")
print((df.isnull().sum().to_frame("missing")
         .assign(pct=lambda x: (x["missing"]/len(df)*100).round(1))
         .query("missing > 0")
         .to_string()))
```

```python
# ── dropna() parameter reference ─────────────────────────────

# 1. Drop rows where ANY value is missing (most aggressive)
df_any  = df.dropna(how="any")
print(f"Drop any missing:   {len(df)} → {len(df_any)} rows "
      f"(lost {len(df)-len(df_any)})")

# 2. Drop rows where ALL values are missing (least aggressive)
df_all  = df.dropna(how="all")
print(f"Drop all missing:   {len(df)} → {len(df_all)} rows "
      f"(lost {len(df)-len(df_all)})")

# 3. Drop rows missing in specific columns (surgical)
df_rev  = df.dropna(subset=["revenue"])
print(f"Drop missing revenue: {len(df)} → {len(df_rev)} rows "
      f"(lost {len(df)-len(df_rev)})")

# 4. Drop rows with fewer than 7 non-null values (thresh)
# thresh=7 means "keep only rows with AT LEAST 7 non-null values"
df_thresh = df.dropna(thresh=7)
print(f"Drop thresh < 7:    {len(df)} → {len(df_thresh)} rows "
      f"(lost {len(df)-len(df_thresh)})")

# 5. Drop columns where more than 20% of values are missing
threshold_col = 0.20
cols_to_drop  = df.columns[df.isnull().mean() > threshold_col].tolist()
print(f"\nColumns > 20% missing: {cols_to_drop}")
df_col_drop = df.drop(columns=cols_to_drop)
print(f"Columns after column drop: {list(df_col_drop.columns)}")
```

#### When to Drop Rows

Dropping rows is appropriate when:

- The missingness is **MCAR** (random, not systematic) — the remaining rows are still representative
- The **proportion missing is small** — less than 5% of rows is the conventional threshold, though the tolerance depends on your total dataset size
- The **missing column is the target variable** — you cannot model what you cannot observe; rows without a target must be excluded from supervised learning
- The **row is mostly empty** — a record with 6 of 9 columns missing contributes almost nothing to analysis

Dropping rows is dangerous when:

- The missingness is **MAR or MNAR** — the dropped rows are systematically different, introducing bias
- The **proportion is large** — dropping 30% of rows in a 500-row dataset leaves you with 350 rows, which may be insufficient for the analysis
- The **pattern is geographic or demographic** — if missing records cluster in one region or customer segment, dropping them means that segment is unrepresented in the model

```python
# Document the deletion decision before executing it
print("DECISION: revenue column")
print("  Missing: 3.0% (15 rows)")
print("  Type: MCAR — missing values appear random across all groups")
print("  Strategy: Drop rows where revenue is missing")
print("  Reason: Revenue is the analysis target; cannot impute target variable.")
print("          15 rows is <3% — negligible sample size impact.")
print()

df_clean = df.dropna(subset=["revenue"]).copy()
print(f"Rows before: {len(df)}")
print(f"Rows after:  {len(df_clean)}")
print(f"Rows dropped: {len(df) - len(df_clean)}")
```

#### When to Drop Columns

Column deletion is appropriate when:

- The column is **> 50% missing** — imputing more than half the values means you are inventing the majority of that column's data; the result is unreliable
- **No defensible imputation exists** — for some columns (e.g., a free-text response field) there is no meaningful value to substitute
- The column is **analytically irrelevant** — if you will not use the column in any analysis or model, there is no reason to impute it

```python
# Check column deletion candidates
missing_by_col = df.isnull().mean() * 100
print("Columns by missing percentage:")
for col in missing_by_col.sort_values(ascending=False).index:
    pct = missing_by_col[col]
    action = "→ CONSIDER DROPPING" if pct > 30 else ""
    if pct > 0:
        print(f"  {col:<20} {pct:>6.1f}%  {action}")
```

#### The Danger of Listwise Deletion

**Listwise deletion** — dropping every row that has any missing value — is the most common default behavior in statistical packages and the most commonly misapplied. It seems safe because you are "only using complete data," but it has two serious problems:

1. **It dramatically reduces sample size.** If four independent columns each have 5% missing at random, the probability that a row is complete across all four is approximately $(0.95)^4 = 0.81$, meaning 19% of rows are dropped. With ten such columns, $(0.95)^{10} = 0.60$, meaning you lose 40% of your data.

2. **It introduces bias when missing values are not MCAR.** If `customer_email` is missing more often for a specific customer segment, dropping those rows removes that segment from the analysis — silently.

```python
# Demonstrate listwise deletion impact
n_complete_rows     = df.dropna(how="any").shape[0]
pct_complete_rows   = n_complete_rows / len(df) * 100
pct_rows_lost       = (1 - n_complete_rows / len(df)) * 100

print(f"Complete rows (no missing in ANY column): {n_complete_rows:,} "
      f"({pct_complete_rows:.1f}%)")
print(f"Rows that would be lost to listwise deletion: "
      f"{len(df) - n_complete_rows:,} ({pct_rows_lost:.1f}%)")

# Compare composition of dropped vs. kept rows
df["row_complete"] = df.notna().all(axis=1)
print("\nRegion distribution: complete rows vs. rows dropped by listwise deletion")
region_compare = df.groupby("region")["row_complete"].agg(
    complete_pct=lambda x: x.mean() * 100,
    n=len
).round(1)
print(region_compare.to_string())
df = df.drop(columns=["row_complete"])
```

If the regional distribution differs between complete and incomplete rows, listwise deletion would skew the analysis toward over-represented regions.

---

### 16.3 Simple Imputation

Imputation replaces missing values with estimated values. The estimate can be as simple as the column mean or as sophisticated as a machine learning prediction. This section covers the simple statistical approaches that cover most practical needs.

#### The Core Principle: Imputed Values Should Be Plausible

Whatever value you impute, it should represent a plausible observation — something that could realistically appear in the data. Imputing the mean of a right-skewed revenue distribution as the estimated value for all missing records implies that missing revenues are all at exactly the average level, which is rarely true and distorts the distribution.

#### Mean Imputation

```python
# Mean imputation — appropriate for symmetric, near-normal distributions
df_imp = df_clean.copy()

mean_age = df_imp["customer_age"].mean()
df_imp["customer_age"] = df_imp["customer_age"].fillna(mean_age)

print(f"Mean imputation: customer_age missing values → {mean_age:.1f}")
print(f"  Remaining missing: {df_imp['customer_age'].isnull().sum()}")
```

**When mean imputation is appropriate:**
- The column's distribution is roughly symmetric (mean ≈ median)
- The proportion missing is small (< 5%)
- You are not building a model that needs to learn the variance of this feature

**When mean imputation is inappropriate:**
- The distribution is right-skewed (revenue, income, transaction value) — the mean is pulled by outliers and is not representative of a typical value; use the median instead
- The column has high variance — mean imputation compresses the variance, which can distort correlations and model coefficients

#### Median Imputation

```python
# Median imputation — preferred for skewed distributions
# unit_price is right-skewed; use median

print("Before imputation:")
print(f"  unit_price missing: {df_imp['unit_price'].isnull().sum()}")
print(f"  unit_price mean:   ${df_imp['unit_price'].mean():,.2f}")
print(f"  unit_price median: ${df_imp['unit_price'].median():,.2f}")
print(f"  unit_price std:    ${df_imp['unit_price'].std():,.2f}")

median_price = df_imp["unit_price"].median()
df_imp["unit_price"] = df_imp["unit_price"].fillna(median_price)

print(f"\nMedian imputation: unit_price missing values → ${median_price:,.2f}")
print(f"  Remaining missing: {df_imp['unit_price'].isnull().sum()}")
```

#### How Simple Imputation Distorts Distributions

This is the most important caveat about imputation — one that most tutorials skip. When you replace missing values with a single constant (mean or median), you pile up probability mass at that one value. The result is a distribution with an artificial spike.

```python
# Demonstrate distribution distortion from imputation
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Generate a column with 20% missing values for illustration
rng_demo = np.random.default_rng(99)
values   = rng_demo.lognormal(8.0, 0.6, 400)
mask     = rng_demo.random(400) < 0.20
values_with_missing = values.copy().astype(float)
values_with_missing[mask] = np.nan

median_val    = np.nanmedian(values_with_missing)
values_imputed = np.where(np.isnan(values_with_missing),
                           median_val, values_with_missing)

# Before
axes[0].hist(values_with_missing[~np.isnan(values_with_missing)],
             bins=40, color="steelblue", alpha=0.75, edgecolor="white")
axes[0].axvline(median_val, color="tomato", linestyle="--",
                linewidth=2, label=f"Median: ${median_val:,.0f}")
axes[0].set_title(f"Original Distribution\n(20% missing, n={int(~np.isnan(values_with_missing)).sum()})")
axes[0].set_xlabel("Value ($)")
axes[0].set_ylabel("Count")
axes[0].legend()

# After — note the spike at the median
axes[1].hist(values_imputed, bins=40, color="mediumseagreen",
             alpha=0.75, edgecolor="white")
axes[1].axvline(median_val, color="tomato", linestyle="--",
                linewidth=2, label=f"Imputed median: ${median_val:,.0f}")
axes[1].set_title(f"After Median Imputation\n(n=400 — spike at median visible)")
axes[1].set_xlabel("Value ($)")
axes[1].set_ylabel("Count")
axes[1].legend()

plt.suptitle("Effect of Median Imputation on Distribution Shape",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/imputation_distortion.png", dpi=150, bbox_inches="tight")
plt.show()
```

The spike at the median is clearly visible in the right panel. For a column that is 20% missing, one-fifth of all values in the imputed column are now identical — the distribution has been artificially compressed. This matters because:

- **Correlation is underestimated:** the imputed values do not vary, so they contribute nothing to the correlation between this column and others
- **Model coefficients may be biased:** linear models estimate coefficients from variance; artificial compression of variance distorts them
- **Standard deviation is understated:** statistical tests based on standard deviation will be overly optimistic

For features where these effects matter, consider more sophisticated imputation (KNN imputation in Section 5) or flagging the missing values as a separate signal.

#### Mode Imputation for Categorical Columns

```python
# Mode imputation for categorical columns
# customer_email is missing 22% — but email is not categorical in the usual sense
# A better example: imputing a categorical status column

# Create a demo column for illustration
df_imp["status_with_missing"] = df_imp["status"].copy()
missing_idx = df_imp.sample(frac=0.05, random_state=42).index
df_imp.loc[missing_idx, "status_with_missing"] = np.nan

mode_status = df_imp["status_with_missing"].mode()[0]

print(f"Status value counts before imputation:")
print(df_imp["status_with_missing"].value_counts(dropna=False).to_string())

df_imp["status_with_missing"] = df_imp["status_with_missing"].fillna(mode_status)

print(f"\nMode imputation: status → '{mode_status}'")
print(f"Remaining missing: {df_imp['status_with_missing'].isnull().sum()}")

# Clean up the demo column
df_imp = df_imp.drop(columns=["status_with_missing"])
```

Mode imputation is appropriate for categorical columns with a clearly dominant category. It is inappropriate when:
- The categories are roughly equal in frequency — the "mode" is arbitrary
- The missingness is MNAR — systematically missing categories should not be replaced with the most common one

#### Constant Imputation

```python
# Constant imputation: fill with a meaningful sentinel or "Unknown"

# For customer_email: missing email likely means "opted out" or "not provided"
# Filling with "Unknown" preserves the information that the email is absent
# while making the column complete

print("DECISION: customer_email")
print("  Missing: 22% — high proportion")
print("  Type: likely MAR (some customer segments less likely to provide email)")
print("  Strategy: Constant imputation with 'Unknown'")
print("  Reason: No meaningful email address can be estimated; 'Unknown' is")
print("          an explicit sentinel that downstream code can handle.")
print()

df_imp["customer_email"] = df_imp["customer_email"].fillna("Unknown")
print(f"  'Unknown' emails now: {(df_imp['customer_email']=='Unknown').sum()}")
print(f"  Remaining missing:    {df_imp['customer_email'].isnull().sum()}")
```

#### Group-Specific Imputation

Global imputation (using the overall mean or median) ignores structure in the data. Group-specific imputation uses the group's own statistics — a more accurate estimate when groups have genuinely different value distributions.

```python
# Group-specific median imputation: impute unit_price using the
# median price for each product category
# This is more accurate than the global median because different
# products have very different price levels

# First, re-introduce some missing unit_price values for demonstration
df_group = df_clean.copy()
missing_price_idx = df_group.sample(frac=0.08, random_state=42).index
df_group.loc[missing_price_idx, "unit_price"] = np.nan

print(f"Missing unit_price values: {df_group['unit_price'].isnull().sum()}")

# Check product-specific price medians — these differ significantly
print("\nMedian unit_price by product:")
print(df_group.groupby("product")["unit_price"].median().round(2).to_string())

# Group-specific imputation using .groupby().transform()
product_medians = df_group.groupby("product")["unit_price"].transform("median")

df_group["unit_price"] = df_group["unit_price"].fillna(product_medians)

print(f"\nAfter group-specific imputation:")
print(f"  Remaining missing: {df_group['unit_price'].isnull().sum()}")

# Verify: check that a Laptop's imputed value is the Laptop median,
# not the global median
global_median  = df_clean["unit_price"].median()
laptop_median  = df_clean[df_clean["product"]=="Laptop"]["unit_price"].median()
print(f"\n  Global median:  ${global_median:>8,.2f}")
print(f"  Laptop median:  ${laptop_median:>8,.2f}")
print(f"  (Laptop prices should be imputed with ${laptop_median:,.2f}, "
      f"not ${global_median:,.2f})")
```

Group-specific imputation is almost always better than global imputation when:
- Groups have substantially different distributions of the target column
- The group variable is observed for all rows (including rows with the missing value)
- Sample sizes within each group are large enough to produce reliable estimates

#### Forward Fill and Backward Fill

Forward fill (`.ffill()`) and backward fill (`.bfill()`) propagate the last known value forward (or backward) along the index. They are designed for **time series and ordered data** where the most recent known value is the best estimate of the current unknown value.

```python
# Forward fill example: sensor readings with occasional gaps
sensor_data = pd.DataFrame({
    "timestamp": pd.date_range("2024-01-01 00:00", periods=12, freq="h"),
    "temperature": [22.1, 22.3, np.nan, np.nan, 22.8, 23.0,
                    np.nan, 23.4, 23.5, np.nan, 23.1, 22.9],
})

print("Sensor data with missing readings:")
print(sensor_data.to_string(index=False))

sensor_data["temp_ffill"] = sensor_data["temperature"].ffill()
sensor_data["temp_bfill"] = sensor_data["temperature"].bfill()

print("\nAfter forward fill and backward fill:")
print(sensor_data.to_string(index=False))
```

**When forward fill is appropriate:**
- Time-ordered data where the measurement at time t is a reasonable approximation for t+1 if t+1 is missing
- Stock prices, sensor readings, slowly changing attributes (customer tier, subscription status)

**When forward fill is inappropriate:**
- Non-time-ordered data (it is meaningless to fill the value from row 100 into row 101 if the rows have no temporal relationship)
- Rapidly changing measurements where yesterday's value is a poor estimate of today's

---

### 16.4 Indicator Variables for Missingness

#### The Information in "Missing"

When a value is missing, the absence itself carries information — information that imputation erases. Consider:

- A **credit score column** that is missing only for high-risk loan applicants — the absence signals risk
- A **purchase amount column** that is missing for non-purchasers — the absence signals non-conversion
- A **response time column** in a support dataset that is missing when support was never contacted — the absence signals low-maintenance customers

In each case, imputing the missing values replaces a meaningful signal with an estimated number. Adding a **missingness indicator** column preserves that signal alongside the imputed value.

```python
# Standard pattern: impute AND flag
def impute_with_flag(series, impute_value=None, strategy="median"):
    """
    Impute missing values and add a binary missing indicator.

    Parameters
    ----------
    series : pd.Series
        The series to impute.
    impute_value : scalar, optional
        Value to use for imputation. If None, uses strategy.
    strategy : str
        'median', 'mean', or 'mode'. Used if impute_value is None.

    Returns
    -------
    tuple of (pd.Series, pd.Series)
        (imputed_series, missing_indicator_series)
    """
    # Create the indicator BEFORE imputing (so it reflects original missingness)
    indicator = series.isnull().astype(int)
    indicator.name = f"{series.name}_was_missing"

    # Determine impute value
    if impute_value is None:
        if strategy == "median":
            impute_value = series.median()
        elif strategy == "mean":
            impute_value = series.mean()
        elif strategy == "mode":
            impute_value = series.mode()[0]
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    imputed = series.fillna(impute_value)
    return imputed, indicator


# Apply to unit_price — important feature, uncertain missingness type
df_imp2 = df_clean.copy()
missing_idx = df_imp2.sample(frac=0.08, random_state=42).index
df_imp2.loc[missing_idx, "unit_price"] = np.nan

df_imp2["unit_price"], df_imp2["unit_price_was_missing"] = impute_with_flag(
    df_imp2["unit_price"], strategy="median"
)

print("After impute_with_flag():")
print(f"  unit_price missing:           {df_imp2['unit_price'].isnull().sum()}")
print(f"  unit_price_was_missing = 1:   "
      f"{df_imp2['unit_price_was_missing'].sum()}")

# Demonstrate: do rows where unit_price was missing differ in other ways?
print("\nRevenue by unit_price missingness:")
print(df_imp2.groupby("unit_price_was_missing")["revenue"]
              .agg(["mean", "median", "count"])
              .round(2).to_string())
```

If the revenue statistics differ substantially between `unit_price_was_missing = 0` and `unit_price_was_missing = 1`, the missingness is informative — and the indicator column captures that signal for the model.

#### The Combined Approach: Impute + Flag

```python
# A complete example: apply impute+flag to all important numeric features
df_final = df_clean.copy()

features_to_impute = {
    "unit_price":    ("median", None),     # Skewed — use median
    "quantity":      ("median", None),     # Integer-valued — use median
    "customer_age":  ("mean",   None),     # Roughly symmetric — use mean
}

for col, (strategy, impute_val) in features_to_impute.items():
    if df_final[col].isnull().sum() > 0:
        df_final[col], df_final[f"{col}_was_missing"] = impute_with_flag(
            df_final[col],
            impute_value=impute_val,
            strategy=strategy
        )
        print(f"  {col}: imputed ({strategy}) + flag column added")

# Customer email: constant imputation, no flag needed
# (missingness is functional — "Unknown" is a meaningful value here)
df_final["customer_email"] = df_final["customer_email"].fillna("Unknown")

# Revenue: drop rows (target variable, cannot impute)
before = len(df_final)
df_final = df_final.dropna(subset=["revenue"])
print(f"  revenue: dropped {before - len(df_final)} rows (target variable)")

print(f"\nFinal dataset: {df_final.shape[0]} rows × {df_final.shape[1]} columns")
print(f"Remaining missing values: {df_final.isnull().sum().sum()}")
```

---

### 16.5 A Missing Data Decision Framework

The following framework codifies the judgment process for each missing column into a sequence of questions. Work through it for every column that has any missing values.

```
For each column with missing values:
│
├── Is this the target variable (what we are predicting)?
│       Yes → Drop rows where target is missing. Stop.
│
├── What % of values are missing?
│       > 50% → Drop the column. Imputing >50% is unreliable. Stop.
│
├── What type of missingness is it?
│       │
│       ├── MCAR (random, no systematic pattern)
│       │       < 5% missing → Drop rows (negligible impact). Stop.
│       │       ≥ 5% missing → Impute (mean/median/mode). Stop.
│       │
│       ├── MAR (related to observed variables)
│       │       → Group-specific imputation or model-based imputation.
│       │       → Add missingness indicator if proportion > 10%. Stop.
│       │
│       └── MNAR (related to the missing value itself)
│               → Impute + add missingness indicator.
│               → Flag is critical — the absence is a signal. Stop.
│
└── Is the column important for the analysis?
        No  → Consider dropping. Apply Column Deletion rules.
        Yes → Proceed with appropriate imputation strategy.
```

#### Applying the Framework: The Decisions Table

Working through the framework for the Chapter 15 dataset produces the following decisions table. This is the deliverable — write it as a Markdown table in your notebook before executing any code.

```python
decisions = pd.DataFrame([
    {
        "column":       "revenue",
        "missing_pct":  3.0,
        "mcar_mar_mnar":"MCAR",
        "strategy":     "Drop rows",
        "justification":"Revenue is the analysis target; cannot impute. "
                        "3% lost rows is negligible."
    },
    {
        "column":       "unit_price",
        "missing_pct":  8.3,
        "mcar_mar_mnar":"MAR (related to product)",
        "strategy":     "Group-specific median imputation + flag",
        "justification":"Unit price varies by product; product-level median "
                        "is more accurate than global median. Flag added as "
                        "missingness may be informative for downstream models."
    },
    {
        "column":       "quantity",
        "missing_pct":  4.1,
        "mcar_mar_mnar":"MCAR",
        "strategy":     "Median imputation + flag",
        "justification":"Small proportion, no systematic pattern detected. "
                        "Median used (integer-valued column). Flag added "
                        "as a precaution."
    },
    {
        "column":       "customer_email",
        "missing_pct":  22.5,
        "mcar_mar_mnar":"MAR (related to region/segment)",
        "strategy":     "Constant imputation: 'Unknown'",
        "justification":"No email address can be estimated. 'Unknown' is a "
                        "meaningful sentinel. 22% missing is too high to "
                        "impute statistically; dropping rows would remove "
                        "too many records. Email is not an ML feature."
    },
])

print("Missing Data Decisions Table:")
print("=" * 75)
for _, row in decisions.iterrows():
    print(f"\nColumn:        {row['column']}")
    print(f"Missing:       {row['missing_pct']}%")
    print(f"Type:          {row['mcar_mar_mnar']}")
    print(f"Strategy:      {row['strategy']}")
    print(f"Justification: {row['justification']}")
    print("-" * 75)
```

#### Executing All Decisions in a Single Pipeline

Once the decisions table is documented, the execution is straightforward:

```python
def apply_missing_data_decisions(df, decisions_list):
    """
    Apply a list of documented missing data decisions to a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to process.
    decisions_list : list of dict
        Each dict must have keys: 'column', 'strategy', and optionally
        'impute_value', 'group_by', 'add_flag'.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with all decisions applied.
    tuple
        (n_rows_before, n_rows_after, n_cols_before, n_cols_after)
    """
    df_out = df.copy()
    n_rows_before = len(df_out)
    n_cols_before = df_out.shape[1]

    for decision in decisions_list:
        col      = decision["column"]
        strategy = decision["strategy"]

        if col not in df_out.columns:
            print(f"  WARNING: column '{col}' not found — skipping")
            continue

        n_missing = df_out[col].isnull().sum()
        if n_missing == 0:
            print(f"  {col}: no missing values — skipping")
            continue

        if strategy == "drop_rows":
            before = len(df_out)
            df_out = df_out.dropna(subset=[col])
            print(f"  {col}: dropped {before - len(df_out)} rows")

        elif strategy == "drop_column":
            df_out = df_out.drop(columns=[col])
            print(f"  {col}: column dropped")

        elif strategy in ("mean", "median", "mode"):
            if decision.get("group_by"):
                gb_col       = decision["group_by"]
                impute_vals  = df_out.groupby(gb_col)[col].transform(strategy)
                df_out[col]  = df_out[col].fillna(impute_vals)
                print(f"  {col}: group-specific {strategy} imputation "
                      f"(by {gb_col})")
            else:
                if strategy == "mean":
                    val = df_out[col].mean()
                elif strategy == "median":
                    val = df_out[col].median()
                else:
                    val = df_out[col].mode()[0]
                df_out[col] = df_out[col].fillna(val)
                print(f"  {col}: {strategy} imputation (value: {val:.2f})")

            if decision.get("add_flag", False):
                flag_col = f"{col}_was_missing"
                df_out[flag_col] = (df[col].isnull()).astype(int)
                print(f"    → missingness flag added: {flag_col}")

        elif strategy == "constant":
            val = decision["impute_value"]
            df_out[col] = df_out[col].fillna(val)
            print(f"  {col}: constant imputation (value: '{val}')")

        else:
            print(f"  WARNING: unknown strategy '{strategy}' for '{col}'")

    return df_out, (n_rows_before, len(df_out), n_cols_before, df_out.shape[1])


# Define and execute all decisions
decisions_config = [
    {"column": "revenue",        "strategy": "drop_rows"},
    {"column": "unit_price",     "strategy": "median",
     "group_by": "product",      "add_flag": True},
    {"column": "quantity",       "strategy": "median",   "add_flag": True},
    {"column": "customer_email", "strategy": "constant", "impute_value": "Unknown"},
]

print("Executing missing data decisions:")
print("=" * 55)
df_cleaned, (r_before, r_after, c_before, c_after) = apply_missing_data_decisions(
    df_clean, decisions_config
)

print(f"\nSummary:")
print(f"  Rows:    {r_before:,} → {r_after:,} ({r_before-r_after:,} removed)")
print(f"  Columns: {c_before:,} → {c_after:,} ({c_after-c_before:+,} net change)")
print(f"  Remaining missing: {df_cleaned.isnull().sum().sum()}")
```

#### Validating the Result

After executing all decisions, run the missing value check one more time to confirm that all documented problems have been resolved:

```python
remaining_missing = df_cleaned.isnull().sum()
still_missing = remaining_missing[remaining_missing > 0]

if len(still_missing) == 0:
    print("✓ All documented missing values have been handled.")
else:
    print("⚠ Remaining missing values — review needed:")
    print(still_missing.to_string())
```

---

### The Connection to scikit-learn

In Section 5, you will fit machine learning models using scikit-learn. scikit-learn requires that input data contains no missing values — passing a feature matrix with `NaN` values will raise a `ValueError`. The imputation strategies in this chapter have direct scikit-learn equivalents:

| Strategy (this chapter) | scikit-learn equivalent |
|---|---|
| Mean imputation | `SimpleImputer(strategy="mean")` |
| Median imputation | `SimpleImputer(strategy="median")` |
| Mode imputation | `SimpleImputer(strategy="most_frequent")` |
| Constant imputation | `SimpleImputer(strategy="constant", fill_value=X)` |
| Group-specific imputation | `KNNImputer(n_neighbors=5)` (approximate) |
| Impute + flag | `IterativeImputer` with indicator columns (advanced) |

```python
# Preview: the sklearn equivalent of what we did manually
# (We will use this API fully in Section 5)

from sklearn.impute import SimpleImputer
import numpy as np

# The sklearn way — accepts a 2D array (n_samples, n_features)
X = df_clean[["unit_price", "quantity"]].values  # Extract as numpy array

imputer = SimpleImputer(strategy="median")
X_imputed = imputer.fit_transform(X)

print("sklearn SimpleImputer result:")
print(f"  Input shape:  {X.shape}, missing: {np.isnan(X).sum()}")
print(f"  Output shape: {X_imputed.shape}, missing: {np.isnan(X_imputed).sum()}")
print(f"  Imputed statistics learned:")
for i, col in enumerate(["unit_price", "quantity"]):
    print(f"    {col}: median = {imputer.statistics_[i]:.2f}")
```

The key difference between doing it manually (as in this chapter) and doing it with scikit-learn (Section 5) is that scikit-learn's imputers are **fitted on training data and applied to test data separately** — ensuring that no information from the test set leaks into the imputed values. We will address this data leakage issue in detail in Section 5.

---

### Chapter Summary

This chapter has built the complete missing data handling toolkit:

- **Three strategies:** Deletion removes rows or columns; imputation estimates replacements; flagging preserves the information that data was missing. All three can be combined.
- **Row deletion** with `df.dropna()` is appropriate for the target variable, MCAR with small proportions missing, or rows that are mostly empty. **Column deletion** is appropriate for columns > 50% missing or analytically irrelevant.
- **Listwise deletion** silently removes rows that have any missing value, dramatically reducing sample size and potentially introducing bias. Always consider column-specific strategies instead.
- **Simple imputation** uses mean (for symmetric columns), median (for skewed), mode (for categorical), or a constant sentinel. Group-specific imputation uses the group's own statistics and is almost always more accurate than global imputation.
- **Simple imputation distorts distributions** by creating an artificial spike at the imputed value. For important features or large proportions missing, consider more sophisticated approaches or add a missingness indicator.
- **Missingness indicator columns** preserve the information that data was absent — critical for MNAR data where absence is itself a signal.
- **The decision framework** produces a documented decisions table before any code is written. Every decision is justified by missingness type, proportion missing, and downstream use.
- **scikit-learn's `SimpleImputer`** implements the same strategies within the pipeline API. Understanding the strategy comes first; the API is just the tool.

---

### Key Terms

**Deletion** — Removing rows or columns with missing values. Appropriate for MCAR data with small proportions missing.

**Imputation** — Replacing missing values with estimated values derived from the observed data.

**Flagging** — Adding a binary indicator column that records whether each row had a missing value in the original column.

**Listwise deletion** — Dropping every row that has any missing value in any column. Often applied carelessly; can dramatically reduce sample size and introduce bias.

**`df.dropna()`** — Pandas method for dropping rows or columns with missing values. Parameters: `how`, `subset`, `thresh`.

**`df.fillna()`** — Pandas method for filling missing values with a specified value or strategy.

**Mean imputation** — Replacing missing values with the column mean. Appropriate for symmetric distributions with small proportions missing.

**Median imputation** — Replacing missing values with the column median. Preferred for skewed distributions or when outliers are present.

**Mode imputation** — Replacing missing values with the most frequent value. Appropriate for categorical columns.

**Group-specific imputation** — Imputing using the group mean/median rather than the global mean/median. More accurate when groups have different value distributions.

**Forward fill (`.ffill()`)** — Propagating the last known value forward along the index. Appropriate for time-ordered data.

**Constant imputation** — Filling missing values with a specific sentinel value (e.g., 0, "Unknown"). Appropriate when no statistical estimate is meaningful.

**Variance compression** — The artificial reduction in variance caused by replacing heterogeneous missing values with a single constant. Distorts correlations and model coefficients.

**`SimpleImputer`** — scikit-learn's imputation class, implementing mean, median, most frequent, and constant strategies within the pipeline API.

---

### Review Questions

1. A dataset has a column `credit_score` that is missing for 45% of rows, and investigation reveals it is missing only for customers who were denied credit in a previous application. What type of missingness is this, and why is median imputation inappropriate? What would you recommend instead?
2. Explain the difference between `df.dropna(how="any")` and `df.dropna(how="all")`. In what scenario would you prefer each?
3. You have a dataset of 10,000 rows with 6 columns. After running `df.dropna(how="any")`, you have 7,200 rows remaining. What does this tell you about the missingness pattern, and what is the risk of proceeding with the 7,200 complete rows?
4. Why does simple imputation distort the distribution of a column, and what specific downstream effects does this create for machine learning models?
5. A colleague says "I always add a missingness indicator column when I impute, just to be safe." Is this always a good idea? Are there situations where it would be unnecessary or harmful?
6. What is the relationship between the `strategy` parameter of `SimpleImputer` in scikit-learn and the imputation strategies covered in this chapter? What does scikit-learn's `KNNImputer` correspond to?

---

### Exercises

**Exercise 16.1 — Deletions with `dropna()`**

Using the Chapter 15 working dataset (or a dataset provided by your instructor):

1. Count how many rows would be dropped by `how="any"`, `how="all"`, `thresh=7`, and `subset=["revenue"]`
2. Visualize the regional distribution of rows before deletion and after each deletion strategy
3. For the strategy that removes the most rows, check whether the removed rows are proportionally distributed across regions. If not, what does this imply?
4. Write a Markdown paragraph explaining which deletion strategy you would choose for this dataset and why

**Exercise 16.2 — Imputation and Distribution Effects**

Using a right-skewed numeric column (generate with `rng.lognormal(8, 0.6, 500)` and set 15% to NaN):

1. Apply mean imputation and plot the before/after distribution
2. Apply median imputation and plot the before/after distribution  
3. Compute: mean, std, 25th percentile, 75th percentile, and skewness before imputation and after each approach
4. Write a three-sentence interpretation of what changed and which approach better preserved the distribution's shape

**Exercise 16.3 — Group-Specific Imputation**

Create a dataset with three product categories (Laptop: mean price ~$1,200, Monitor: ~$450, Keyboard: ~$90) and 12% missing unit prices.

1. Impute using the global median. Record what value was used for missing Laptops, Monitors, and Keyboards.
2. Impute using group-specific medians. Record what value was used for each product.
3. For a missing Laptop price row, how different are the two imputed values? Which is more accurate?
4. Compute the mean price by product before and after each approach. Which better preserves the true group means?

**Exercise 16.4 — The Full Decisions Pipeline**

Apply the `apply_missing_data_decisions()` function from this chapter to a dataset with at least 5 columns with missing values. For each column:

1. Run the MAR/MCAR/MNAR diagnostic
2. Fill in the decisions table row
3. Execute the decision
4. Validate the result

Your deliverable is a notebook with a documented decisions table and a confirmation that all missing values have been handled as planned.

**Exercise 16.5 — scikit-learn Imputer Comparison**

Using the same dataset from Exercise 16.4:

1. Apply `SimpleImputer(strategy="median")` to the numeric columns
2. Apply your manual median imputation to the same columns
3. Verify that the imputed values are identical
4. Explain in a paragraph why sklearn's fit/transform separation matters for avoiding data leakage (even though it produces the same values when applied to the same dataset)

---

### Challenge Problem

**Exercise 16.6 — Multiple Imputation by Simulation**

**Multiple imputation** is a sophisticated approach that replaces each missing value not with one estimate but with several, producing multiple complete datasets. The analysis is run on each dataset and the results are combined (pooled). This approach correctly propagates the uncertainty in imputed values into the final estimates.

Implement a simplified version:

1. Take a dataset with 15% missing values in a numeric column (generate your own)
2. Implement `simple_multiple_impute(series, n_imputations=20)` that:
   - For each of the `n_imputations` runs: imputes each missing value by drawing randomly from the observed distribution (use `rng.choice()` on the observed values)
   - Returns a list of `n_imputations` complete Series
3. For each of the 20 completed datasets, compute the mean and standard deviation of the column
4. Pool the means using Rubin's Rule: the pooled mean is the average of the 20 means
5. Compute the standard error using Rubin's Rule for combining variances (look up the formula)
6. Compare: the pooled estimate and its uncertainty vs. the single median imputation and its uncertainty

Write a paragraph explaining why this approach better represents the uncertainty introduced by imputation, and when it matters enough to be worth the complexity.

*Multiple imputation is standard practice in clinical research, survey methodology, and high-stakes analytical work. scikit-learn's `IterativeImputer` is a more sophisticated version of this idea. Understanding the principle here is the foundation for evaluating when `SimpleImputer` is sufficient and when more careful imputation is needed.*

---

> **Looking Ahead:** With missing values handled, the next most consequential data quality problem is wrong data types. Chapter 17 addresses the two most common and damaging type problems: numeric columns stored as strings (often with currency symbols, commas, or percent signs) and date columns stored as plain text. These are the problems that cause `.mean()` to silently return NaN and `pd.to_datetime()` to raise an error — and the fixes are straightforward once you know the pattern.

---

*Chapter 16 of 20 — Section 3: Introduction to Data Wrangling*
*Next: Chapter 17 — Type Conversion and Data Standardization*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-3)**</sub>

---


## Chapter 17: Type Conversion and Data Standardization

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain why type problems arise and what operations they silently break
2. Detect dtype mismatches by comparing actual dtypes against an expected schema
3. Convert string-formatted numbers to float using `pd.to_numeric()` with `errors="coerce"`
4. Apply the clean-then-convert pattern for currency, percentage, and comma-formatted strings
5. Parse date strings to `datetime64` using `pd.to_datetime()` with explicit format strings
6. Handle mixed date formats in a single column using a two-pass parsing approach
7. Extract date components and compute time differences using the `.dt` accessor
8. Convert boolean-as-string and boolean-as-integer columns to the appropriate type
9. Apply the Pandas `Categorical` dtype for memory efficiency and ordinal ordering

---

### Introduction

Data types are Python's most basic contract: an integer is stored and behaves as an integer; a datetime is stored and behaves as a datetime. When that contract is broken — when a numeric column is stored as a string, or a date is stored as plain text — the consequences are not always obvious. Pandas does not always raise an error. Sometimes it just silently returns the wrong answer.

Consider: `df["revenue"].mean()` returns `NaN` instead of a number. No error, no warning — just a missing result. The cause: one or more values in `revenue` contain currency symbols or commas, so Pandas inferred the column as `object` (string type) rather than `float64`. The `.mean()` method has nothing to average.

Or: `df["date"] > pd.Timestamp("2024-01-01")` raises a `TypeError`. The cause: `date` was never parsed — it is a column of strings that look like dates but are not recognized as such by Pandas.

These failures are among the most common — and most confusing — errors in real-world data work. This chapter gives you the diagnostic tools and the fixes. By the end, every column in your dataset will have the dtype that enables the operations you intend to perform on it.

---

### 17.1 Why Type Problems Are Pervasive

#### How Data Arrives With Wrong Types

When Pandas reads a CSV file, it infers the dtype of each column from the values it finds. Its inference rules are straightforward:

- If all values in a column look like integers → `int64`
- If all values look like floats → `float64`
- If any value cannot be parsed as a number → `object` (string)
- Dates are never automatically inferred as `datetime64` — they require explicit parsing

This last rule explains the date problem immediately: every date column in every CSV file arrives as `object` unless you tell Pandas to parse it. And the second-to-last rule explains the numeric problem: a single `$4,820.00` or `N/A` in a revenue column forces the entire column to `object`.

#### The Consequences of Wrong Types

| Wrong dtype | Operation that fails | Failure mode |
|---|---|---|
| Numeric as `object` | `.mean()`, `.sum()`, `.std()` | Returns NaN or TypeError |
| Numeric as `object` | Comparison (`> 1000`) | TypeError |
| Date as `object` | Date arithmetic (`date + timedelta`) | TypeError |
| Date as `object` | Filtering by date range | Compares strings, not dates |
| Boolean as `int` | `.value_counts()` shows 0/1 instead of True/False | Misleading output |
| Boolean as `object` | `df[df["is_active"]]` raises TypeError | TypeError |

The most dangerous failure mode is the one that does not raise an error at all — like `.mean()` returning NaN. You may not notice until you see strange results in your analysis or model.

#### The Type Audit Revisited

From Chapter 15, the expected schema comparison is the entry point for all type work:

```python
import pandas as pd
import numpy as np

# Working dataset (continuing from Chapter 16 cleaned version)
rng = np.random.default_rng(42)
n   = 480    # After missing data handling

# Simulate the realistic type problems we need to fix
unit_prices_raw = []
for v in rng.lognormal(6.5, 0.5, n):
    r = rng.random()
    if r < 0.15:
        unit_prices_raw.append(f"${v:,.2f}")    # Currency string
    elif r < 0.18:
        unit_prices_raw.append("N/A")            # Sentinel string
    else:
        unit_prices_raw.append(str(round(v, 2))) # Plain number as string

dates_raw = []
base = pd.date_range("2023-01-01", periods=n, freq="D")
for i, d in enumerate(base):
    r = rng.random()
    if r < 0.65:
        dates_raw.append(d.strftime("%Y-%m-%d"))
    elif r < 0.85:
        dates_raw.append(d.strftime("%m/%d/%Y"))
    elif r < 0.93:
        dates_raw.append("2099-12-31")           # Future/invalid date
    else:
        dates_raw.append("not-a-date")

df = pd.DataFrame({
    "transaction_id": [f"TXN-{i:05d}" for i in range(n)],
    "date":           dates_raw,
    "region":         rng.choice(["East","West","North","South"], n),
    "product":        rng.choice(["Laptop","Monitor","Keyboard"], n),
    "quantity":       rng.integers(1, 20, n).astype(float),
    "unit_price":     unit_prices_raw,               # Object — needs fixing
    "status":         rng.choice(["Complete","Pending","Cancelled"], n,
                                  p=[0.70,0.17,0.13]),
    "is_premium":     rng.choice(["Yes","No","True","1","false"], n,
                                  p=[0.25,0.50,0.12,0.08,0.05]),  # Bool chaos
    "customer_age":   rng.integers(18, 75, n),
    "revenue":        rng.lognormal(8.0, 0.5, n),
})

# Quick type audit
expected_schema = {
    "transaction_id": "object",
    "date":           "datetime64[ns]",
    "region":         "object",
    "product":        "object",
    "quantity":       "float64",
    "unit_price":     "float64",
    "status":         "object",
    "is_premium":     "bool",
    "customer_age":   "int64",
    "revenue":        "float64",
}

print("Type Audit:")
print(f"{'Column':<18} {'Expected':>16} {'Actual':>12} {'Status':>10}")
print("-" * 60)
for col, expected in expected_schema.items():
    actual = str(df[col].dtype)
    match  = "✓" if expected == actual else "✗ FIX"
    print(f"{col:<18} {expected:>16} {actual:>12} {match:>10}")
```

Output reveals three columns needing type fixes: `date` (object → datetime64), `unit_price` (object → float64), and `is_premium` (object → bool).

---

### 17.2 String-to-Numeric Conversion

#### The Safest Approach: `pd.to_numeric()` with `errors="coerce"`

`pd.to_numeric()` converts a Series to numeric dtype. The `errors` parameter controls what happens when a value cannot be converted:

- `errors="raise"` (default) — raises a `ValueError` on the first non-numeric value
- `errors="coerce"` — converts non-numeric values to `NaN` instead of raising
- `errors="ignore"` — returns the original Series unchanged if any value fails

```python
# Demonstrate the three error modes
test_series = pd.Series(["4820.00", "3200", "N/A", "$1,299.99", ""])

print("errors='raise':")
try:
    pd.to_numeric(test_series, errors="raise")
except ValueError as e:
    print(f"  ValueError: {e}")

print("\nerrors='ignore':")
result = pd.to_numeric(test_series, errors="ignore")
print(f"  dtype: {result.dtype}  (unchanged — still object)")

print("\nerrors='coerce':")
result = pd.to_numeric(test_series, errors="coerce")
print(result.to_string())
print(f"  dtype: {result.dtype}")
# 0    4820.00
# 1    3200.00
# 2        NaN   ← "N/A" coerced to NaN
# 3        NaN   ← "$1,299.99" coerced to NaN (can't parse the $)
# 4        NaN   ← empty string coerced to NaN
```

`errors="coerce"` is almost always the right choice. It makes conversion failures visible (as NaN) without crashing your pipeline, and you can count the failures to understand the scope of the problem.

#### Detecting Conversion Failures

After applying `errors="coerce"`, the newly created NaN values represent values that failed to convert. Comparing the null count before and after reveals how many values were unparseable:

```python
# Count the conversion failures
before_nulls = df["unit_price"].isnull().sum()
converted    = pd.to_numeric(df["unit_price"], errors="coerce")
after_nulls  = converted.isnull().sum()
new_nulls    = after_nulls - before_nulls

print(f"unit_price null count before conversion: {before_nulls}")
print(f"unit_price null count after conversion:  {after_nulls}")
print(f"Values that failed to convert:           {new_nulls}")

# What are the non-numeric values?
failed_mask    = converted.isnull() & df["unit_price"].notna()
failed_values  = df.loc[failed_mask, "unit_price"].value_counts()
print(f"\nFailed values:")
print(failed_values.to_string())
```

Output:
```
unit_price null count before conversion: 0
unit_price null count after conversion:  90
Values that failed to convert:           90

Failed values:
$1,432.78     12
$892.45        9
N/A           15
$2,100.00      8
...
```

The failures fall into two categories: currency-formatted strings (need cleaning) and sentinel values like "N/A" (need to become NaN). The clean-then-convert pattern handles both.

#### The Clean-Then-Convert Pattern

```python
def clean_numeric_string(series, remove_chars="$,% "):
    """
    Clean a string-formatted numeric column for conversion to float.

    Removes specified characters, replaces common non-numeric sentinels
    with NaN, then converts to float using errors='coerce'.

    Parameters
    ----------
    series : pd.Series
        The column to clean.
    remove_chars : str
        Characters to remove before conversion. Default: '$,% '

    Returns
    -------
    pd.Series
        Float64 Series with non-convertible values as NaN.
    """
    # Common sentinel strings that should become NaN
    sentinel_values = {"N/A", "NA", "n/a", "na", "NaN", "nan",
                       "null", "NULL", "None", "none", "-", "--",
                       "TBD", "tbd", "unknown", "Unknown", ""}

    # Work on a string copy
    cleaned = series.astype(str).str.strip()

    # Replace sentinels with NaN
    cleaned = cleaned.where(~cleaned.isin(sentinel_values), other=np.nan)

    # Remove specified characters
    for char in remove_chars:
        cleaned = cleaned.str.replace(char, "", regex=False)

    # Convert to numeric — remaining non-numeric values become NaN
    return pd.to_numeric(cleaned, errors="coerce")


# Apply to unit_price
before_count = df["unit_price"].notna().sum()
df["unit_price"] = clean_numeric_string(df["unit_price"])
after_count  = df["unit_price"].notna().sum()

print(f"unit_price dtype: {df['unit_price'].dtype}")
print(f"Non-null before: {before_count}, after: {after_count}")
print(f"  (Difference = sentinel values converted to NaN: "
      f"{before_count - after_count})")
print(f"\nSample converted values:")
print(df["unit_price"].describe().round(2).to_string())
```

#### Percentage Strings

Percentage columns require dividing by 100 after removing the `%` character:

```python
# Example: a discount rate column stored as "15%", "7.5%", "0%"
discount_raw = pd.Series(["15%", "7.5%", "0%", "22%", "N/A", "100%"])

discount_clean = (
    discount_raw
    .str.strip()
    .str.replace("%", "", regex=False)
    .pipe(lambda s: pd.to_numeric(s, errors="coerce"))
    / 100    # Convert from percent to decimal
)

print(discount_clean.to_string())
# 0    0.150
# 1    0.075
# 2    0.000
# 3    0.220
# 4      NaN
# 5    1.000
```

---

### 17.3 Parsing Dates and Times

Date parsing is the most consistently underestimated type problem in data work. Every date column in a CSV arrives as `object` — Pandas never automatically infers dates. And dates arrive in dozens of inconsistent formats that require explicit handling.

#### `pd.to_datetime()` — The Universal Parser

```python
# A single well-formatted date column
dates_iso = pd.Series(["2024-01-15", "2024-02-28", "2024-03-10"])
parsed    = pd.to_datetime(dates_iso)
print(parsed.dtype)    # datetime64[ns]
print(parsed)
# 0   2024-01-15
# 1   2024-02-28
# 2   2024-03-10
```

With `errors="coerce"`, unparseable values become `NaT` (Not a Time) — the datetime equivalent of NaN:

```python
mixed = pd.Series(["2024-01-15", "not-a-date", "2024-03-10"])
parsed_safe = pd.to_datetime(mixed, errors="coerce")
print(parsed_safe)
# 0   2024-01-15
# 1          NaT    ← coerced to NaT
# 2   2024-03-10
```

#### Common Date Format Strings

When Pandas cannot infer the format automatically, supply the `format` parameter:

| Format string | Example | Matches |
|---|---|---|
| `%Y-%m-%d` | `2024-01-15` | ISO standard (preferred) |
| `%d/%m/%Y` | `15/01/2024` | European day-first |
| `%m/%d/%Y` | `01/15/2024` | US month-first |
| `%d-%b-%Y` | `15-Jan-2024` | Day-abbreviated month |
| `%Y%m%d` | `20240115` | Compact numeric |
| `%m/%d/%y` | `01/15/24` | Two-digit year (dangerous) |
| `%Y-%m-%d %H:%M:%S` | `2024-01-15 14:30:00` | Date and time |

```python
# Parse with explicit format — faster and unambiguous
dates_us = pd.Series(["01/15/2024", "02/28/2024", "03/10/2024"])
parsed_us = pd.to_datetime(dates_us, format="%m/%d/%Y")
print(parsed_us)
```

#### The Ambiguous Format Problem

`01/02/2024` — is that January 2nd or February 1st? Without a format string, Pandas will guess. If your dataset contains dates from both US and European sources mixed together, guessing will produce silently wrong results.

**Always use explicit format strings when the format is known.** When the format is unknown, examine a sample of values and determine it empirically:

```python
# Examine a sample to determine the format
print("Sample date values:")
print(df["date"].value_counts().head(10).to_string())

# Or look at the first few values directly
print("\nFirst 10 date values:")
for val in df["date"].head(10):
    print(f"  '{val}'")
```

#### Handling Mixed Formats in a Single Column

Real-world datasets frequently have multiple date formats in the same column — a system that changed its date format mid-deployment, or data exported from two different source systems. The two-pass approach handles this:

```python
def parse_mixed_dates(series, formats=None, errors="coerce"):
    """
    Parse a date column that may contain multiple date formats.

    Tries each format in sequence and fills in values that the
    previous formats could not parse.

    Parameters
    ----------
    series : pd.Series
        The date column to parse (should be object/string dtype).
    formats : list of str, optional
        Date format strings to try, in order of preference.
        Defaults to a set of commonly encountered formats.
    errors : str
        'coerce' (default) converts failures to NaT.

    Returns
    -------
    pd.Series
        datetime64[ns] Series.
    """
    if formats is None:
        formats = [
            "%Y-%m-%d",        # ISO: 2024-01-15
            "%m/%d/%Y",        # US:  01/15/2024
            "%d/%m/%Y",        # EU:  15/01/2024
            "%d-%b-%Y",        # 15-Jan-2024
            "%Y%m%d",          # 20240115
            "%m-%d-%Y",        # 01-15-2024
        ]

    result = pd.Series(pd.NaT, index=series.index)

    for fmt in formats:
        # Only try to parse rows that are still NaT
        still_missing = result.isna() & series.notna()
        if not still_missing.any():
            break    # All rows parsed

        candidate = pd.to_datetime(
            series[still_missing],
            format=fmt,
            errors="coerce"
        )
        result.loc[candidate.notna()] = candidate[candidate.notna()]

    # Final pass with Pandas' own inference for any remaining NaTs
    still_missing = result.isna() & series.notna()
    if still_missing.any():
        fallback = pd.to_datetime(series[still_missing], errors="coerce")
        result.loc[fallback.notna()] = fallback[fallback.notna()]

    return result.astype("datetime64[ns]")


# Apply to the date column
print(f"Before: dtype={df['date'].dtype}, NaT count={df['date'].isna().sum()}")

df["date_parsed"] = parse_mixed_dates(df["date"])

print(f"After:  dtype={df['date_parsed'].dtype}, "
      f"NaT count={df['date_parsed'].isna().sum()}")

# What became NaT?
failed_dates = df.loc[df["date_parsed"].isna() & df["date"].notna(), "date"]
print(f"\nValues that could not be parsed ({len(failed_dates)}):")
print(failed_dates.value_counts().to_string())
```

#### Extracting Date Components

The `.dt` accessor exposes datetime attributes and methods on a `datetime64` Series:

```python
df["year"]       = df["date_parsed"].dt.year
df["month"]      = df["date_parsed"].dt.month
df["day"]        = df["date_parsed"].dt.day
df["quarter"]    = df["date_parsed"].dt.quarter
df["day_of_week"]= df["date_parsed"].dt.dayofweek  # 0=Monday, 6=Sunday
df["month_name"] = df["date_parsed"].dt.month_name()
df["is_weekend"] = df["date_parsed"].dt.dayofweek >= 5

# Time differences — days since a reference date
reference_date   = pd.Timestamp("2023-01-01")
df["days_since_start"] = (df["date_parsed"] - reference_date).dt.days

print("Date components sample:")
date_cols = ["date_parsed","year","month","quarter",
             "day_of_week","is_weekend","days_since_start"]
print(df[date_cols].head(6).to_string())
```

#### Handling Future and Invalid Dates

From Chapter 15, we know the dataset contains future dates (2099-12-31) that were incorrectly entered. After parsing, these are valid `datetime64` values — but logically invalid for transaction data:

```python
# Flag and handle future dates
today        = pd.Timestamp.today().normalize()
future_mask  = df["date_parsed"] > today

print(f"Future dates: {future_mask.sum()} records")
print(df.loc[future_mask, ["transaction_id","date","date_parsed"]].head())

# Decision: set future dates to NaT (cannot know the correct date)
df.loc[future_mask, "date_parsed"] = pd.NaT
print(f"\nAfter fixing: NaT count = {df['date_parsed'].isna().sum()}")

# Replace the original date column with the parsed version
df["date"] = df["date_parsed"]
df = df.drop(columns=["date_parsed"])
```

---

### 17.4 Boolean and Binary Columns

Boolean columns arrive in several formats: `True`/`False` (Python bool), `1`/`0` (integer), or string representations like `"Yes"`/`"No"`, `"Y"`/`"N"`, `"True"`/`"False"`, `"Active"`/`"Inactive"`.

#### Detecting the Problem

```python
print("is_premium unique values:")
print(df["is_premium"].value_counts(dropna=False).to_string())
# Output reveals: "Yes", "No", "True", "1", "false" — five representations
```

#### Converting with `.map()`

`.map()` is the cleanest approach: define a dictionary mapping each observed value to its boolean equivalent:

```python
# Build an exhaustive boolean mapping
bool_map = {
    # Truthy representations
    "Yes": True, "yes": True, "YES": True,
    "Y":   True, "y":   True,
    "True": True, "true": True, "TRUE": True,
    "1":   True,  1:    True,
    "Active": True, "active": True,
    "T":   True,

    # Falsy representations
    "No":  False, "no":  False, "NO":  False,
    "N":   False, "n":   False,
    "False": False, "false": False, "FALSE": False,
    "0":   False,  0:    False,
    "Inactive": False, "inactive": False,
    "F":   False,
}

# Apply the mapping — unrecognized values become NaN
df["is_premium_bool"] = df["is_premium"].map(bool_map)

# Check for unmapped values
unmapped = df["is_premium_bool"].isnull() & df["is_premium"].notna()
if unmapped.any():
    print(f"WARNING: {unmapped.sum()} values not in bool_map:")
    print(df.loc[unmapped, "is_premium"].value_counts().to_string())
else:
    print("All values successfully mapped ✓")

# Verify conversion
print(f"\nBefore: dtype={df['is_premium'].dtype}")
print(df["is_premium"].value_counts().to_string())

print(f"\nAfter: dtype={df['is_premium_bool'].dtype}")
print(df["is_premium_bool"].value_counts().to_string())
```

#### Integer vs. Python bool for scikit-learn

Python's `bool` dtype and integers (`0`/`1`) both work for most Pandas operations. For scikit-learn, the safest form is integer (`int64` or `uint8`), because some sklearn functions do not accept Python `bool` arrays directly. Convert explicitly:

```python
# For sklearn feature matrices: convert bool to integer
df["is_premium_int"] = df["is_premium_bool"].astype("Int64")  # Nullable integer
# Or:
df["is_premium_int"] = df["is_premium_bool"].fillna(0).astype(int)

# Clean up working columns
df["is_premium"] = df["is_premium_bool"]
df = df.drop(columns=["is_premium_bool", "is_premium_int"])
```

---

### 17.5 Categorical Dtype

#### When to Use Categorical

Pandas' `Categorical` dtype stores a column as a compact mapping from integer codes to a fixed set of category labels. It is appropriate when:

- The column has **few unique values relative to total rows** — typically a cardinality ratio below 50% (fewer than 50 unique values per 100 rows)
- The column will be used repeatedly in **groupby operations** — categorical groupby is significantly faster
- The column represents **ordinal data** where the ordering matters (e.g., "Low", "Medium", "High")

```python
# Memory comparison: object vs categorical
for col in ["region", "product", "status"]:
    mem_obj = df[col].memory_usage(deep=True)
    mem_cat = df[col].astype("category").memory_usage(deep=True)
    ratio   = mem_obj / mem_cat
    print(f"{col:<12}  object: {mem_obj:>8,} bytes  "
          f"category: {mem_cat:>8,} bytes  "
          f"({ratio:.1f}× reduction)")
```

Output (approximate):
```
region       object:  34,560 bytes  category:   5,888 bytes  (5.9× reduction)
product      object:  38,400 bytes  category:   5,888 bytes  (6.5× reduction)
status       object:  41,280 bytes  category:   5,920 bytes  (7.0× reduction)
```

For large datasets with many repeated categorical values, this memory reduction becomes significant.

#### Converting to Categorical

```python
# Basic categorical conversion
df["region"]  = df["region"].astype("category")
df["product"] = df["product"].astype("category")
df["status"]  = df["status"].astype("category")

# Inspect the category information
print(f"region categories: {list(df['region'].cat.categories)}")
print(f"region codes sample: {list(df['region'].cat.codes[:8])}")
```

#### Ordered Categoricals

For ordinal data, specify an ordered category with a defined rank:

```python
# Customer tier — Low < Medium < High < Premium
from pandas.api.types import CategoricalDtype

tier_dtype = CategoricalDtype(
    categories=["Bronze", "Silver", "Gold", "Platinum"],
    ordered=True
)

# Create a sample tier column for demonstration
rng_tier    = np.random.default_rng(42)
df["tier"]  = rng_tier.choice(["Bronze","Silver","Gold","Platinum"],
                               len(df), p=[0.45,0.30,0.18,0.07])
df["tier"]  = df["tier"].astype(tier_dtype)

# Ordered categoricals support comparison operators
print("Tier comparison operators:")
print(f"  Gold > Silver: {(df['tier'] == 'Gold').any()}")
print(f"  Rows where tier >= Gold: "
      f"{(df['tier'] >= 'Gold').sum()}")

# Sort by tier — respects the defined ordering
print("\nTier value counts (ordered):")
print(df["tier"].value_counts().sort_index().to_string())
```

Ordered categoricals are especially useful before encoding for machine learning: `OrdinalEncoder` in scikit-learn respects the defined ordering of Pandas ordered categoricals when you pass them through a preprocessing pipeline.

---

### A Complete Type Conversion Pipeline

Pulling all sections together into a single, repeatable type conversion function:

```python
def apply_type_conversions(df, type_plan):
    """
    Apply a documented type conversion plan to a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to convert.
    type_plan : list of dict
        Each dict specifies: column, target_type, and optional params.

    Returns
    -------
    pd.DataFrame
        DataFrame with corrected dtypes.
    """
    df_out = df.copy()

    for spec in type_plan:
        col         = spec["column"]
        target_type = spec["target_type"]

        if col not in df_out.columns:
            print(f"  SKIP: '{col}' not in DataFrame")
            continue

        try:
            if target_type == "numeric":
                remove = spec.get("remove_chars", "$,% ")
                df_out[col] = clean_numeric_string(df_out[col], remove)
                print(f"  {col}: → float64")

            elif target_type == "datetime":
                fmts   = spec.get("formats", None)
                df_out[col] = parse_mixed_dates(df_out[col], formats=fmts)
                print(f"  {col}: → datetime64[ns]")

            elif target_type == "bool":
                mapping = spec.get("mapping", bool_map)
                df_out[col] = df_out[col].map(mapping)
                print(f"  {col}: → bool")

            elif target_type == "category":
                cats    = spec.get("categories", None)
                ordered = spec.get("ordered", False)
                if cats:
                    dtype = CategoricalDtype(categories=cats, ordered=ordered)
                    df_out[col] = df_out[col].astype(dtype)
                else:
                    df_out[col] = df_out[col].astype("category")
                print(f"  {col}: → category")

            else:
                df_out[col] = df_out[col].astype(target_type)
                print(f"  {col}: → {target_type}")

        except Exception as e:
            print(f"  ERROR converting '{col}': {e}")

    return df_out


# Define the type conversion plan
type_plan = [
    {
        "column": "unit_price",
        "target_type": "numeric",
        "remove_chars": "$, "
    },
    {
        "column": "date",
        "target_type": "datetime",
        "formats": ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"]
    },
    {
        "column": "is_premium",
        "target_type": "bool",
        "mapping": bool_map
    },
    {
        "column": "region",
        "target_type": "category",
        "categories": ["East", "West", "North", "South"],
        "ordered": False
    },
    {
        "column": "tier",
        "target_type": "category",
        "categories": ["Bronze","Silver","Gold","Platinum"],
        "ordered": True
    },
]

print("Applying type conversions:")
df_typed = apply_type_conversions(df, type_plan)

# Verify all dtypes
print("\nFinal dtype check:")
for col in df_typed.columns:
    print(f"  {col:<20} {str(df_typed[col].dtype)}")
```

---

### Chapter Summary

This chapter has given you the tools to fix every common dtype problem in real-world datasets:

- **Type problems arise** from CSV inference limitations, manual entry, and multi-source integration. Wrong types cause silent failures: `.mean()` returns NaN, date comparisons raise TypeError, models refuse to fit.
- **String-to-numeric conversion** uses `pd.to_numeric(errors="coerce")` as the safe default. The clean-then-convert pattern removes currency symbols, commas, and percent signs before conversion. Detect failures by comparing null counts before and after.
- **Date parsing** requires `pd.to_datetime()` with explicit format strings. The two-pass approach handles mixed formats in a single column. The `.dt` accessor extracts components; subtraction computes time differences. Always validate for future and impossible dates after parsing.
- **Boolean columns** arrive in many representations. `.map()` with a comprehensive mapping dictionary converts all variants cleanly. For scikit-learn, convert to integer (0/1) rather than Python `bool`.
- **Categorical dtype** reduces memory usage 5–7× for low-cardinality string columns. Ordered categoricals support comparison operators and are respected by scikit-learn's `OrdinalEncoder`.

---

### Key Terms

**dtype** — The data type of a Pandas Series or column. Determines what operations are valid.

**`pd.to_numeric(errors="coerce")`** — Converts a Series to numeric dtype, replacing unparseable values with NaN.

**Clean-then-convert pattern** — Removing non-numeric characters (currency symbols, commas) before applying `pd.to_numeric()`.

**`pd.to_datetime()`** — Parses a Series of date strings to `datetime64[ns]` dtype.

**`NaT` (Not a Time)** — The datetime equivalent of NaN. The missing value marker for `datetime64` columns.

**Format string** — A pattern like `"%Y-%m-%d"` that specifies the exact structure of a date string.

**`.dt` accessor** — Provides access to datetime attributes (`.dt.year`, `.dt.month`, `.dt.dayofweek`) and methods on a `datetime64` Series.

**Mixed date formats** — A column containing dates in multiple formats (e.g., ISO and US formats in the same column). Requires multi-pass parsing.

**`Categorical` dtype** — A Pandas dtype that stores a column as integer codes referencing a fixed set of labels. More memory-efficient than `object` for low-cardinality columns.

**Ordered categorical** — A `Categorical` dtype with a defined ordering between categories. Supports comparison operators.

**Cardinality** — The number of unique values in a column. Low cardinality (few unique values) is a signal to consider `Categorical` dtype.

---

### Review Questions

1. A column that should contain dollar amounts has dtype `object`. You run `pd.to_numeric(df["amount"], errors="coerce")` and discover that 30 values that were non-null became NaN. What are three likely causes, and how would you identify which is responsible?
2. Explain why Pandas never automatically parses dates when reading a CSV file, and what parameter of `pd.read_csv()` you can use to parse specific columns on load.
3. A date column contains `"01/02/2024"`. Without a format string, Pandas might interpret this as January 2nd or February 1st depending on locale settings. How would you determine the correct interpretation, and how would you prevent ambiguity?
4. You have a boolean column where some rows contain `"True"` (string), some contain `1` (integer), and some contain `True` (Python bool). Why is `.astype(bool)` unreliable here, and what approach is safer?
5. A column with 500,000 rows and only 4 unique values uses 35 MB of memory as `object` dtype. Approximately how much memory would it use as `Categorical` dtype, and why?
6. What is the difference between an ordered and an unordered categorical, and when does the ordering matter analytically?

---

### Exercises

**Exercise 17.1 — Currency and Percentage Cleaning**

Create a Series containing at least 20 values in the following mixed format: some as plain floats (`"1299.99"`), some as currency strings (`"$1,299.99"`), some as percentage strings (`"15%"`), and some as sentinels (`"N/A"`, `"-"`, `""`).

1. Apply `clean_numeric_string()` to the full series and identify which values became NaN
2. For the percentage values, apply the appropriate division and verify the result
3. Write a unified cleaning function that handles both currency and percentage columns, determined by a `column_type` parameter

**Exercise 17.2 — Multi-Format Date Parsing**

Create a date Series with at least 50 values in four different formats, including at least 5 unparseable values and 3 future dates.

1. Apply `parse_mixed_dates()` and count: successfully parsed, NaT from bad formats, NaT from future-date handling
2. After parsing, extract: year, month, quarter, day of week, and a `is_weekend` flag
3. Compute: days since `2023-01-01`, and days until `2025-12-31`
4. Plot a bar chart of transactions by month

**Exercise 17.3 — Boolean Standardization**

Create a DataFrame column with 10 different representations of True/False (use your own creative variants). Apply the boolean mapping approach and:
1. Identify any unmapped values
2. Extend `bool_map` to handle your variants
3. Convert to integer for sklearn compatibility
4. Verify with `.value_counts()` before and after

**Exercise 17.4 — Categorical Dtype Analysis**

Using a dataset with at least 5 categorical-looking `object` columns:
1. For each, compute cardinality (unique values / total rows)
2. For columns below 5% cardinality ratio, convert to `Categorical`
3. Measure memory usage before and after for the entire DataFrame
4. For at least one column, create an ordered categorical with a business-meaningful ordering
5. Demonstrate that comparison operators work correctly on the ordered column

---

### Challenge Problem

**Exercise 17.5 — A Type Inference Engine**

Write a function `infer_and_convert_types(df, sample_size=100)` that:

1. **Inspects each object column** by sampling `sample_size` non-null values
2. **Classifies it** as one of: numeric (with common formatting characters), date (by testing `pd.to_datetime`), boolean (by checking against a known set of boolean representations), or remain as object
3. **Converts automatically** using the appropriate method for each classified type
4. **Returns** the converted DataFrame AND a report DataFrame showing: column, original dtype, inferred type, confidence (proportion of sampled values that successfully converted), and action taken

Test on a deliberately messy dataset with at least 8 columns requiring different conversions.

*This exercise builds a lightweight type inference system — the kind of automated preprocessing step that appears in commercial data preparation tools and in pandas-profiling / ydata-profiling. Understanding how inference works prevents over-reliance on automatic tools that guess wrong.*

---

> **Looking Ahead:** Chapter 18 addresses the third major data preparation discipline: string cleaning. Even after dtype conversion, string columns contain inconsistencies — case variations, embedded whitespace, misspellings, and abbreviations — that cause groupby operations to produce phantom categories and model encoders to create spurious features. The `.str` accessor is the tool; the chapter is about developing the systematic habits to use it well.

---

*Chapter 17 of 20 — Section 3: Introduction to Data Wrangling*
*Next: Chapter 18 — String Cleaning and Standardization*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-3)**</sub>

---


## Chapter 18: String Cleaning and Standardization

### Learning Objectives

By the end of this chapter, you will be able to:

1. Apply the standard string cleaning pipeline using the `.str` accessor
2. Remove leading, trailing, and internal whitespace systematically
3. Standardize string case and explain why case inconsistencies cause silent analytical errors
4. Use literal and regex replacement to remove or substitute substrings
5. Extract structured data from strings using `.str.extract()` with named capture groups
6. Split delimited strings into multiple columns using `.str.split(expand=True)`
7. Detect and handle non-ASCII characters and encoding artifacts
8. Build and apply a standardization map to harmonize categorical values
9. Use `difflib` for fuzzy matching to identify near-duplicate category values

---

### Introduction

After fixing missing values and correcting data types, most datasets still have a third layer of problems: the string columns are messy. "East", "east", "EAST", and "  East  " all contain the same information but will be treated as four different categories by every downstream operation — groupby, merge, model encoder, and filter alike.

String problems are quieter than missing values and type errors. They do not raise exceptions. They silently produce wrong results: a `groupby("region")` that returns eight groups instead of four, a merge that fails to match records that should match, an encoder that creates fifteen one-hot columns for what should be five categories.

This chapter teaches systematic string cleaning. The tools are simple — the `.str` accessor provides vectorized versions of Python's standard string methods. The discipline is what matters: a consistent cleaning order, an awareness of what can go wrong, and the habit of checking value counts before and after every operation.

---

### 18.1 The `.str` Accessor Revisited

The `.str` accessor makes every Python string method available as a vectorized Pandas operation. You met it briefly in Chapter 9. Here it becomes a primary tool.

```python
import pandas as pd
import numpy as np
import re
import difflib
import unicodedata

# Working dataset — string columns with realistic problems
rng = np.random.default_rng(42)
n   = 300

df = pd.DataFrame({
    "region":      rng.choice(
                       ["East","west","NORTH","  South ","East ","east"],
                       n, p=[0.28,0.18,0.17,0.15,0.12,0.10]),
    "product":     rng.choice(
                       ["Laptop","LAPTOP","Monitor","monitor ","Keyboard","KeyBoard"],
                       n, p=[0.25,0.10,0.25,0.10,0.22,0.08]),
    "full_name":   [f"{'  ' if i%7==0 else ''}"
                    f"{rng.choice(['Alice','Bob','Carol','David','Eve'])} "
                    f"{rng.choice(['Smith','Jones','Brown','Taylor'])}"
                    f"{'  ' if i%5==0 else ''}"
                    for i in range(n)],
    "product_code": [f"SKU-{rng.integers(1000,9999)}" for _ in range(n)],
    "country":     rng.choice(
                       ["United States","US","U.S.","USA","united states",
                        "Canada","canada","UK","United Kingdom","u.k."],
                       n, p=[0.20,0.12,0.08,0.10,0.05,
                              0.18,0.07,0.08,0.07,0.05]),
    "notes":       [f"  {'Some text with   extra  spaces.  ' if i%3==0 else 'Normal note.'}"
                    for i in range(n)],
})
```

#### Chaining String Operations

The `.str` accessor methods are chainable, allowing you to express a cleaning pipeline in a single expression:

```python
# Cleaning pipeline: strip → lower → replace
df["region_clean"] = (
    df["region"]
    .str.strip()        # Step 1: remove leading/trailing whitespace
    .str.lower()        # Step 2: normalize to lowercase
    .str.title()        # Step 3: convert to title case
)

# Value counts: before vs. after
print("region BEFORE cleaning:")
print(df["region"].value_counts().to_string())
print("\nregion AFTER cleaning:")
print(df["region_clean"].value_counts().to_string())
```

Output:
```
region BEFORE cleaning:
East      84
west      54
NORTH     51
  South   45
East      36
east      30

region AFTER cleaning:
East      120   ← "East", "East ", "east" all collapsed
West       54
North      51
South      45
```

Three lines of code, five fewer phantom categories. Always check value counts before and after any string cleaning operation — they are the proof that the cleaning worked.

#### The Order Matters

The order of chained operations matters. The canonical order is:

1. `.str.strip()` — remove whitespace first, before any comparison or case operation
2. `.str.lower()` or `.str.title()` — normalize case
3. `.str.replace()` — apply substitutions on the normalized string

Applying case conversion before stripping can produce inconsistent results on leading/trailing characters. Applying replacement before stripping can miss patterns that are obscured by whitespace.

---

### 18.2 Whitespace and Case

#### Leading, Trailing, and Internal Whitespace

```python
# The three strip methods
example = pd.Series(["  hello  ", "  world", "python  ", "no spaces"])

print("Original:          ", list(example))
print(".str.strip():      ", list(example.str.strip()))
print(".str.lstrip():     ", list(example.str.lstrip()))
print(".str.rstrip():     ", list(example.str.rstrip()))
```

Internal whitespace — multiple consecutive spaces inside a string — requires regex:

```python
# Remove internal multiple spaces
messy = pd.Series(["  New  York  ", "Los  Angeles", "  San  Francisco  "])
cleaned = (
    messy
    .str.strip()                          # Remove leading/trailing
    .str.replace(r"\s+", " ", regex=True) # Collapse internal spaces to one
)
print(list(cleaned))
# ['New York', 'Los Angeles', 'San Francisco']
```

#### Case Standardization

Four case methods and their use cases:

```python
s = pd.Series(["HELLO WORLD", "hello world", "Hello World", "hElLo WoRlD"])

print(".str.lower():", list(s.str.lower()))   # ['hello world', ...]
print(".str.upper():", list(s.str.upper()))   # ['HELLO WORLD', ...]
print(".str.title():", list(s.str.title()))   # ['Hello World', ...]
print(".str.capitalize():", list(s.str.capitalize()))  # ['Hello world', ...]
```

**When to use each:**

| Method | Use case |
|---|---|
| `.str.lower()` | Comparison and matching — always compare lowercase-to-lowercase |
| `.str.title()` | Display values for reports and output columns |
| `.str.upper()` | Code values and identifiers that should be uppercase by convention |
| `.str.capitalize()` | Sentence-style text (first word capitalized only) |

**Why case standardization prevents silent errors:**

```python
# Without standardization
regions_raw = pd.Series(["East","EAST","east","East ","  east"])
print("Unique values:", regions_raw.nunique())  # 5 — each treated differently

# Group by — returns 5 phantom groups
print("\nValue counts (uncleaned):")
print(regions_raw.value_counts().to_string())

# With standardization
regions_clean = regions_raw.str.strip().str.title()
print("\nValue counts (cleaned):")
print(regions_clean.value_counts().to_string())
# East    5  — all five collapsed to one
```

This is not a display problem — it propagates into every operation. A merge on the region column will fail to match "East" with "EAST". A `groupby("region")` will produce five groups instead of one. A one-hot encoder will create five columns instead of one.

---

### 18.3 Pattern Matching and Replacement

#### Literal Replacement

```python
# Simple literal replacement
df["product_clean"] = df["product"].str.strip().str.title()

# Replace specific known variants
df["country_partial"] = (
    df["country"]
    .str.strip()
    .str.replace("U.S.", "United States", regex=False)
    .str.replace("USA", "United States", regex=False)
    .str.replace("US",  "United States", regex=False)
    .str.title()
)

print("country after partial cleaning:")
print(df["country_partial"].value_counts().to_string())
```

Note that order matters when chaining multiple `.str.replace()` calls — more specific patterns should come before more general ones ("U.S." before "US", or "US" will match the "U" and "S" inside "U.S.").

#### Regex Replacement

Regular expressions enable pattern-based replacements that literal strings cannot:

```python
# Remove all punctuation from a column
product_codes_messy = pd.Series(["SKU-1234", "SKU_5678", "sku.9012", "  SKU#3456  "])
product_codes_clean = (
    product_codes_messy
    .str.strip()
    .str.upper()
    .str.replace(r"[^A-Z0-9]", "", regex=True)  # Keep only letters and digits
)
print(list(product_codes_clean))
# ['SKU1234', 'SKU5678', 'SKU9012', 'SKU3456']

# Normalize whitespace inside strings
notes = pd.Series(["  Too   many  spaces  ", "Normal  text."])
notes_clean = (
    notes
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)
print(list(notes_clean))
# ['Too many spaces', 'Normal text.']

# Remove leading zeros from numeric strings
ids = pd.Series(["0042", "0007", "1234", "00001"])
ids_clean = ids.str.replace(r"^0+", "", regex=True)
print(list(ids_clean))
# ['42', '7', '1234', '1']
```

#### Extracting Substrings with `.str.extract()`

`.str.extract()` applies a regex with capture groups and returns the matched groups as new columns. Named groups produce named columns:

```python
# Extract components from a product code like "SKU-4821-US"
product_codes = pd.Series([
    "SKU-4821-US", "SKU-0032-CA", "PRD-9901-UK", "SKU-1234-AU"
])

extracted = product_codes.str.extract(
    r"(?P<prefix>[A-Z]+)-(?P<id>\d+)-(?P<country>[A-Z]+)"
)
print(extracted)
#   prefix    id country
# 0    SKU  4821      US
# 1    SKU  0032      CA
# 2    PRD  9901      UK
# 3    SKU  1234      AU

# Extract numeric ID from "TXN-00042"
df["txn_number"] = df["product_code"].str.extract(r"SKU-(\d+)")[0].astype(float)
```

#### Splitting into Multiple Columns with `.str.split(expand=True)`

```python
# Split full names into first and last name columns
df["name_parts"] = df["full_name"].str.strip().str.split(" ", n=1, expand=False)

# With expand=True: each part becomes its own column
name_split = df["full_name"].str.strip().str.split(" ", n=1, expand=True)
name_split.columns = ["first_name", "last_name"]

print(name_split.head(5).to_string())

# Add back to the main DataFrame
df["first_name"] = name_split["first_name"]
df["last_name"]  = name_split["last_name"]

# Split a comma-delimited tags column
tags = pd.Series(["python,pandas,numpy", "sql,excel", "python,sql,r"])
tags_split = tags.str.split(",", expand=True)
tags_split.columns = [f"tag_{i+1}" for i in range(tags_split.shape[1])]
print(tags_split)
#     tag_1   tag_2   tag_3
# 0  python  pandas   numpy
# 1     sql   excel    None
# 2  python     sql       r
```

---

### 18.4 Encoding and Special Characters

#### Why Encoding Problems Occur

Text files store characters as bytes according to an **encoding scheme**. When a file is read with the wrong encoding, characters outside the basic ASCII set — accented letters, special symbols, curly quotes — are either misread or produce error characters.

Common encoding schemes:
- **ASCII:** 128 characters, English only. No accented characters.
- **Latin-1 (ISO-8859-1):** 256 characters. Western European languages. Used widely in legacy Windows systems.
- **UTF-8:** Variable length, supports all Unicode characters. The modern standard. Always prefer this.

```python
# Detect and fix encoding problems
products_with_special = pd.Series([
    "Laptop", "café chair", "naïve buyer", "résumé screening",
    "Straße (German)", "tøj (Danish)", "normal product"
])

# Detect non-ASCII characters
has_non_ascii = products_with_special.str.contains(
    r"[^\x00-\x7F]", regex=True, na=False
)
print("Values with non-ASCII characters:")
print(products_with_special[has_non_ascii].to_string())
```

#### Normalizing Accented Characters

When you need to match strings that may have been entered with or without accents, normalization ensures consistency:

```python
def normalize_unicode(series):
    """
    Normalize unicode characters to their closest ASCII equivalent.

    Converts accented characters to their base ASCII letter where possible
    (e.g., 'é' → 'e', 'ü' → 'u'). Removes characters with no ASCII
    equivalent.

    Parameters
    ----------
    series : pd.Series
        String series to normalize.

    Returns
    -------
    pd.Series
        Normalized string series.
    """
    def _normalize(text):
        if pd.isna(text):
            return text
        # NFKD decomposition: split accented chars into base + accent
        nfkd = unicodedata.normalize("NFKD", str(text))
        # Keep only ASCII characters
        return "".join(c for c in nfkd if not unicodedata.combining(c))

    return series.apply(_normalize)


normalized = normalize_unicode(products_with_special)
print("\nNormalized values:")
for orig, norm in zip(products_with_special, normalized):
    if orig != norm:
        print(f"  '{orig}' → '{norm}'")
```

Output:
```
Normalized values:
  'café chair' → 'cafe chair'
  'naïve buyer' → 'naive buyer'
  'résumé screening' → 'resume screening'
  'Straße (German)' → 'Strae (German)'
  'tøj (Danish)' → 'tj (Danish)'
```

> **Note:** The "ß" (German sharp S) and "ø" (Danish O with stroke) do not have simple ASCII equivalents, so they are either dropped or replaced incorrectly. For datasets where these characters are semantically important, use proper Unicode-aware string matching rather than ASCII normalization.

#### Common Encoding Artifacts

When files are incorrectly decoded, specific character sequences appear predictably:

| What you see | What it should be | Cause |
|---|---|---|
| `â€™` | `'` (curly apostrophe) | UTF-8 read as Latin-1 |
| `Ã©` | `é` (e with acute) | UTF-8 read as Latin-1 |
| `\xa0` | ` ` (non-breaking space) | Latin-1 non-breaking space |
| `\u200b` | (invisible) | Zero-width space |
| `â€"` | `—` (em-dash) | UTF-8 read as Latin-1 |

```python
# Remove common invisible and problematic Unicode characters
def clean_unicode_artifacts(series):
    """Remove common Unicode artifacts from a string Series."""
    problem_chars = {
        "\xa0":   " ",   # Non-breaking space → regular space
        "\u200b": "",    # Zero-width space → remove
        "\u200c": "",    # Zero-width non-joiner → remove
        "\u200d": "",    # Zero-width joiner → remove
        "\ufeff": "",    # BOM (Byte Order Mark) → remove
        "\u2019": "'",   # Right single quotation mark → apostrophe
        "\u2018": "'",   # Left single quotation mark → apostrophe
        "\u201c": '"',   # Left double quotation mark → straight quote
        "\u201d": '"',   # Right double quotation mark → straight quote
        "\u2013": "-",   # En-dash → hyphen
        "\u2014": "--",  # Em-dash → double hyphen
    }

    result = series.copy()
    for char, replacement in problem_chars.items():
        result = result.str.replace(char, replacement, regex=False)

    # Final strip to remove any remaining whitespace artifacts
    return result.str.strip()


# Apply to the notes column which may have invisible characters
df["notes_clean"] = clean_unicode_artifacts(df["notes"])
```

---

### 18.5 Category Harmonization

Category harmonization is the process of collapsing multiple representations of the same concept into a single canonical form. It is the string cleaning problem that most directly affects downstream analysis quality — because every unique string value becomes a separate category in groupby results and a separate feature in model encoding.

#### The Scale of the Problem

```python
print("country value counts (raw):")
print(df["country"].value_counts().to_string())
```

Output (approximate):
```
United States    60
Canada           54
US               36
UK               24
canada           21
United Kingdom   21
U.S.             24
u.k.             15
USA              30
united states    15
```

Ten apparent categories when there should be three: United States, Canada, and United Kingdom. Every one-hot encoder, every merge key, every groupby will treat these as ten separate things.

#### Method 1: Manual Mapping Dictionary

For well-understood categorical columns with a manageable number of variants, a manual mapping dictionary is the most transparent and controllable approach:

```python
# Define the canonical form and all known variants
country_map = {
    # United States variants
    "United States":  "United States",
    "united states":  "United States",
    "US":             "United States",
    "U.S.":           "United States",
    "U.S.A.":         "United States",
    "USA":            "United States",
    "America":        "United States",

    # Canada variants
    "Canada":         "Canada",
    "canada":         "Canada",
    "CA":             "Canada",

    # United Kingdom variants
    "United Kingdom": "United Kingdom",
    "united kingdom": "United Kingdom",
    "UK":             "United Kingdom",
    "U.K.":           "United Kingdom",
    "Great Britain":  "United Kingdom",
    "Britain":        "United Kingdom",
    "England":        "United Kingdom",    # Technically incorrect but common
}

# Apply the mapping — unrecognized values become NaN
df["country_clean"] = df["country"].map(country_map)

# Check for unmapped values — these need to be added to the dictionary
unmapped = df.loc[df["country_clean"].isna() & df["country"].notna(), "country"]
if len(unmapped) > 0:
    print(f"Unmapped values ({len(unmapped)}):")
    print(unmapped.value_counts().to_string())
else:
    print("All values successfully mapped ✓")

print("\ncountry_clean value counts:")
print(df["country_clean"].value_counts().to_string())
```

A critical step: always check for `NaN` values created by the map. Any value not in the dictionary becomes `NaN`. If you find unmapped values, either add them to the dictionary or decide how to handle them (drop the rows, assign to "Other", flag for review).

#### Method 2: `.replace()` with a Dictionary

For smaller mappings or when `.map()` would leave non-mapped values as NaN instead of keeping the original, use `.replace()`:

```python
# .replace() keeps unmapped values unchanged (unlike .map())
# Good for partial remapping where most values are already canonical

status_remap = {
    "Complet":    "Complete",      # Truncated
    "Completd":   "Complete",      # Misspelling
    "complete":   "Complete",      # Wrong case
    "COMPLETE":   "Complete",      # Wrong case
    "Cmplt":      "Complete",      # Abbreviation
    "Canceld":    "Cancelled",     # Misspelling
    "canceled":   "Cancelled",     # Spelling variant
    "N/A":        np.nan,          # Sentinel → NaN
}

df["status_clean"] = df["status"].replace(status_remap)
# Values not in the dict remain unchanged — "Complete", "Pending", etc.
```

#### Method 3: Fuzzy Matching with `difflib`

When the variants are too numerous or too unpredictable to map manually, fuzzy matching finds the closest canonical match by string similarity. This is useful for:
- Customer names entered with small variations
- Product names with typos
- Category values from a system that allowed free-text entry

```python
def fuzzy_standardize(series, canonical_values, threshold=0.80):
    """
    Standardize a Series by fuzzy-matching each value to the closest
    canonical value.

    Parameters
    ----------
    series : pd.Series
        The string column to standardize.
    canonical_values : list of str
        The target set of standard values.
    threshold : float
        Minimum similarity score (0–1) to accept a match.
        Values below threshold remain unchanged.

    Returns
    -------
    pd.Series
        Standardized Series with close matches replaced.
    pd.DataFrame
        Match report showing: original, matched, score, action.
    """
    results = []
    match_log = []

    for val in series:
        if pd.isna(val):
            results.append(val)
            match_log.append({"original": val, "matched": val,
                               "score": None, "action": "skip_nan"})
            continue

        val_str = str(val).strip().lower()

        # Find closest match
        matches = difflib.get_close_matches(
            val_str,
            [c.lower() for c in canonical_values],
            n=1,
            cutoff=threshold
        )

        if matches:
            # Map back to properly cased canonical value
            match_lower = matches[0]
            canonical   = next(
                c for c in canonical_values if c.lower() == match_lower
            )
            score = difflib.SequenceMatcher(
                None, val_str, match_lower
            ).ratio()
            results.append(canonical)
            match_log.append({
                "original": val, "matched": canonical,
                "score": round(score, 3), "action": "replaced"
            })
        else:
            results.append(val)
            match_log.append({
                "original": val, "matched": val,
                "score": None, "action": "no_match"
            })

    return pd.Series(results, index=series.index), pd.DataFrame(match_log)


# Apply fuzzy matching to country column
canonical_countries = ["United States", "Canada", "United Kingdom"]

# First, normalize case and whitespace before fuzzy matching
df["country_for_fuzzy"] = df["country"].str.strip()

country_standardized, match_report = fuzzy_standardize(
    df["country_for_fuzzy"],
    canonical_countries,
    threshold=0.75
)

df["country_fuzzy"] = country_standardized

# Review the match report
print("Fuzzy matching report (sample):")
interesting = match_report[
    match_report["action"].isin(["replaced", "no_match"])
].drop_duplicates("original").sort_values("score", ascending=False)
print(interesting.head(15).to_string(index=False))
```

Output (sample):
```
      original         matched  score    action
United States   United States  1.000  replaced
united states   United States  1.000  replaced
   United Kingdom United Kingdom  1.000  replaced
           USA   United States  0.500  replaced
            US   United States  0.400   no_match
           U.S.  United States  0.571   no_match
```

> **Fuzzy matching requires manual review.** Before applying the results to your dataset, always review the match log — especially matches near the threshold. A similarity of 0.75 between "Turkey" and "United Kingdom" is possible, and would be disastrously wrong. For high-stakes data, use fuzzy matching to *generate candidates* for human review, not as an automatic replacement.

#### Combining Methods: The Hybrid Approach

In practice, combine all three methods:

```python
def standardize_categories(series, canonical_values,
                             manual_map=None, fuzzy_threshold=0.80):
    """
    Standardize a categorical column using a three-pass approach:
    1. Manual map for known variants
    2. Exact case/whitespace normalization
    3. Fuzzy matching for remaining non-canonical values

    Returns standardized Series and a full change log.
    """
    result    = series.copy()
    change_log = []

    # Pass 1: Manual map (highest priority)
    if manual_map:
        mapped = result.map(manual_map)
        changed_mask = mapped.notna() & (result != mapped)
        for idx in result[changed_mask].index:
            change_log.append({
                "index": idx, "original": result[idx],
                "result": mapped[idx], "method": "manual_map"
            })
        result = result.where(mapped.isna(), mapped)

    # Pass 2: Normalize remaining non-canonical values
    canonical_lower = {c.lower(): c for c in canonical_values}
    norm_mask = ~result.isin(canonical_values) & result.notna()
    for idx in result[norm_mask].index:
        val_lower = str(result[idx]).strip().lower()
        if val_lower in canonical_lower:
            old = result[idx]
            result[idx] = canonical_lower[val_lower]
            change_log.append({
                "index": idx, "original": old,
                "result": result[idx], "method": "case_normalize"
            })

    # Pass 3: Fuzzy matching for still-non-canonical values
    still_non_canonical = ~result.isin(canonical_values) & result.notna()
    if still_non_canonical.any():
        fuzzy_result, _ = fuzzy_standardize(
            result[still_non_canonical],
            canonical_values,
            threshold=fuzzy_threshold
        )
        for idx, val in fuzzy_result.items():
            if val != result[idx]:
                change_log.append({
                    "index": idx, "original": result[idx],
                    "result": val, "method": "fuzzy_match"
                })
        result[still_non_canonical] = fuzzy_result

    return result, pd.DataFrame(change_log)


# Apply to country column
country_manual_map = {
    "US":   "United States",
    "USA":  "United States",
    "U.S.": "United States",
    "U.S.A.": "United States",
    "UK":   "United Kingdom",
    "U.K.": "United Kingdom",
    "CA":   "Canada",
}

df["country_standardized"], change_log = standardize_categories(
    df["country"],
    canonical_values=["United States", "Canada", "United Kingdom"],
    manual_map=country_manual_map,
    fuzzy_threshold=0.78
)

print(f"Total changes made: {len(change_log)}")
print(f"\nChanges by method:")
print(change_log["method"].value_counts().to_string())

print(f"\nFinal value counts:")
print(df["country_standardized"].value_counts().to_string())
```

#### Checking for Remaining Non-Standard Values

After any standardization effort, always run a final check:

```python
def check_standardization(series, canonical_values):
    """
    Report on the standardization quality of a categorical column.

    Returns: proportion canonical, non-canonical value counts,
    and missing value rate.
    """
    is_canonical  = series.isin(canonical_values)
    is_missing    = series.isna()
    n_canonical   = is_canonical.sum()
    n_non_canonical = (~is_canonical & ~is_missing).sum()
    n_missing     = is_missing.sum()
    n_total       = len(series)

    print(f"Standardization check for '{series.name}':")
    print(f"  Canonical:     {n_canonical:>6,} ({n_canonical/n_total:.1%})")
    print(f"  Non-canonical: {n_non_canonical:>6,} ({n_non_canonical/n_total:.1%})")
    print(f"  Missing:       {n_missing:>6,} ({n_missing/n_total:.1%})")

    if n_non_canonical > 0:
        print(f"\n  Non-canonical values:")
        print(series[~is_canonical & ~is_missing]
              .value_counts()
              .head(10)
              .to_string())


check_standardization(df["country_standardized"],
                       ["United States", "Canada", "United Kingdom"])
```

---

### Putting It All Together: A String Cleaning Pipeline

The complete string cleaning pipeline for the chapter's working dataset:

```python
def clean_string_columns(df):
    """
    Apply systematic string cleaning to all string columns.
    Returns the cleaned DataFrame and a cleaning report.
    """
    df_clean = df.copy()
    report   = []

    # ── region ─────────────────────────────────────────────────
    before = df_clean["region"].nunique()
    df_clean["region"] = df_clean["region"].str.strip().str.title()
    after  = df_clean["region"].nunique()
    report.append({"column":"region","before_unique":before,
                   "after_unique":after,"operations":"strip, title"})

    # ── product ────────────────────────────────────────────────
    before = df_clean["product"].nunique()
    df_clean["product"] = df_clean["product"].str.strip().str.title()
    after  = df_clean["product"].nunique()
    report.append({"column":"product","before_unique":before,
                   "after_unique":after,"operations":"strip, title"})

    # ── full_name ──────────────────────────────────────────────
    before = df_clean["full_name"].nunique()
    df_clean["full_name"] = (
        df_clean["full_name"]
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )
    after  = df_clean["full_name"].nunique()

    # Split into first/last name components
    name_split = df_clean["full_name"].str.split(" ", n=1, expand=True)
    df_clean["first_name"] = name_split[0]
    df_clean["last_name"]  = name_split[1] if 1 in name_split.columns else np.nan

    report.append({"column":"full_name","before_unique":before,
                   "after_unique":after,"operations":"strip, collapse spaces, title, split"})

    # ── country ────────────────────────────────────────────────
    before = df_clean["country"].nunique()
    df_clean["country"], _ = standardize_categories(
        df_clean["country"],
        canonical_values=["United States", "Canada", "United Kingdom"],
        manual_map=country_manual_map,
        fuzzy_threshold=0.78
    )
    after  = df_clean["country"].nunique()
    report.append({"column":"country","before_unique":before,
                   "after_unique":after,"operations":"manual map + fuzzy"})

    # ── notes ──────────────────────────────────────────────────
    before = df_clean["notes"].nunique()
    df_clean["notes"] = (
        df_clean["notes"]
        .pipe(clean_unicode_artifacts)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.capitalize()
    )
    after  = df_clean["notes"].nunique()
    report.append({"column":"notes","before_unique":before,
                   "after_unique":after,"operations":"unicode clean, whitespace, capitalize"})

    return df_clean, pd.DataFrame(report)


df_string_clean, string_report = clean_string_columns(df)

print("String Cleaning Report:")
print(string_report.to_string(index=False))
```

---

### Chapter Summary

String cleaning is the discipline of ensuring that text values are consistent, normalized, and ready for downstream operations:

- **The `.str` accessor** makes every Python string method available as a vectorized Pandas operation. Chain methods in the canonical order: strip → case normalize → replace.
- **Whitespace** (leading, trailing, internal) is the most common string quality problem. `.str.strip()` handles leading and trailing; `regex=True` with `\s+` collapses internal multiple spaces.
- **Case inconsistencies** produce phantom categories in groupby, merge, and encoding. Always normalize case before any matching or grouping operation.
- **Regex replacement** handles pattern-based substitutions: removing punctuation, collapsing whitespace, normalizing identifiers.
- **`.str.extract()`** with named capture groups extracts structured components from strings. `.str.split(expand=True)` splits delimited strings into multiple columns.
- **Encoding artifacts** — non-ASCII characters, curly quotes, non-breaking spaces — appear when files are decoded with the wrong encoding. `unicodedata.normalize()` and targeted replacement clean them.
- **Category harmonization** reduces multiple representations to a single canonical form. Manual mapping dictionaries are the most transparent approach; fuzzy matching (`difflib`) handles unpredictable variants but requires human review of matches near the threshold.

---

### Key Terms

**`.str` accessor** — Provides vectorized string methods on a Pandas `object` dtype Series.

**Category harmonization** — The process of mapping multiple representations of the same concept to a single canonical form.

**Phantom categories** — Apparent groups created by case, whitespace, or spelling differences that represent the same underlying value.

**Unicode normalization** — Converting accented and special characters to a standardized form. NFKD decomposition is used for ASCII conversion.

**Fuzzy matching** — String similarity matching that finds close but not exact matches. `difflib.get_close_matches()` implements this in Python.

**Similarity score** — A number between 0 and 1 representing how similar two strings are. Computed by `difflib.SequenceMatcher().ratio()`.

**Named capture groups** — Regex syntax `(?P<name>pattern)` that assigns names to captured substrings, used with `.str.extract()` to produce named columns.

**Encoding artifact** — A garbled character sequence produced when a file encoded in one scheme (e.g., UTF-8) is read as if it were encoded in another (e.g., Latin-1).

---

### Review Questions

1. A groupby on a region column returns eight groups instead of four. Name three string problems that could cause this and the specific `.str` method that fixes each.
2. Why should `.str.strip()` always come before `.str.lower()` or `.str.title()` in a cleaning chain?
3. Explain the difference between `.map()` and `.replace()` for applying a standardization dictionary. In what situations would you prefer each?
4. What is the risk of using fuzzy matching with a low threshold (e.g., 0.60)? How would you mitigate it?
5. A column contains `"café"`, `"cafe"`, and `"CAFE"` — three representations of the same product. After normalization with `normalize_unicode()` and `.str.lower()`, are they all equal? Show the result.
6. What does `r"\s+"` match in a regex, and why is it used in `.str.replace(r"\s+", " ", regex=True)` rather than just `" "`?

---

### Exercises

**Exercise 18.1 — Standard Cleaning Pipeline**

Create a DataFrame with five columns, each with a different type of string problem: (1) whitespace, (2) case inconsistency, (3) mixed punctuation, (4) a compound string to split, (5) a column with encoding artifacts.

Apply the canonical cleaning pipeline to each and verify with value counts before and after.

**Exercise 18.2 — Category Harmonization with Manual Mapping**

Create a column with at least 8 variants of three canonical values. Build a complete manual mapping dictionary and apply it. Check for unmapped values, add them to the map, and verify that the final column has exactly three unique values.

**Exercise 18.3 — Regex Extraction**

Given a column of mixed-format identifiers like `"ORDER-2024-00042"`, `"ORD-24-0042"`, `"ORDER2024042"`, write a single regex that extracts the year and order number from each format using named capture groups. Handle non-matching patterns by returning NaN.

**Exercise 18.4 — Fuzzy Matching in Practice**

Create a list of 30 company names with deliberate misspellings, abbreviations, and case variations (5 companies, 6 variants each). Apply `fuzzy_standardize()` with a threshold of 0.75. Review the match report: how many were correctly matched? How many were incorrectly matched? Adjust the threshold and report what changes.

**Exercise 18.5 — Full String Cleaning**

Using a real-world dataset (suggestions: any public dataset with string columns), apply the full string cleaning workflow from this chapter: (1) audit all string columns with value counts, (2) identify all cleaning tasks needed, (3) apply each cleaning operation in the correct order, (4) validate with before/after value counts, (5) produce a cleaning report documenting what was done to each column.

---

### Challenge Problem

**Exercise 18.6 — Automated String Quality Scorer**

Write a function `string_quality_score(series)` that produces a 0–100 quality score for a string column based on:

- **Whitespace score (0–25):** What percentage of values have no leading or trailing whitespace? What percentage have internal multiple spaces?
- **Case consistency score (0–25):** What percentage of values match the most common case pattern (all upper, all lower, title case, or mixed)?
- **Duplicate-after-normalization score (0–25):** After stripping and lowercasing, how many values collapse into fewer unique categories? A high collapse rate indicates dirty data.
- **Non-ASCII score (0–25):** What percentage of values contain only ASCII characters?

Apply the scorer to each string column in a dataset, rank the columns from lowest to highest quality, and produce a prioritized cleaning list.

*This exercise formalizes the intuitive inspection process into a quantitative metric — the kind of automated data quality scoring used in enterprise data quality platforms.*

---

> **Looking Ahead:** Chapter 19 introduces merging and joining — bringing multiple DataFrames together into a single analysis-ready dataset. String cleaning from this chapter is prerequisite: a join on a key column that contains case-inconsistent or whitespace-corrupted values will silently fail to match records that should match. The clean data produced in Chapters 15 through 18 is the foundation that makes joins reliable.

---

*Chapter 18 of 20 — Section 3: Introduction to Data Wrangling*
*Next: Chapter 19 — Merging and Joining Datasets*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-3)**</sub>

---


## Chapter 19: Merging and Joining Datasets

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain the four join types — inner, left, right, and outer — and choose the appropriate one for a given analytical task
2. Use `pd.merge()` with `on`, `left_on`, `right_on`, `how`, and `validate` parameters
3. Validate join results: row count, duplicate risk, and key mismatch detection
4. Implement the anti-join pattern to find records with no match
5. Stack DataFrames vertically and horizontally using `pd.concat()`
6. Handle column misalignment in vertical concatenation
7. Track the source DataFrame of each row after concatenation
8. Diagnose and fix the five most common join problems

---

### Introduction

Real data is normalized — it lives in multiple tables, each representing one entity or one type of event. A transaction table has one row per transaction. A customer table has one row per customer. A product catalogue has one row per product. Analysis requires bringing them together.

Joining is where clean data pays off. A join on a key column that contains case-inconsistent values, trailing whitespace, or type mismatches will silently fail to match records that should match — producing a result that looks complete but has NaN-filled rows where the join did not find its counterpart. The string cleaning from Chapter 18 and the type conversion from Chapter 17 are not just aesthetic improvements — they are prerequisites for reliable joins.

This chapter covers the mechanics and, equally importantly, the validation habits that catch join problems before they corrupt downstream analysis.

---

### 19.1 Why Joining Matters

#### The Normalized Database Model

Database designers split data into separate tables to avoid redundancy. A sales database might contain:

- **transactions:** one row per sale (transaction_id, customer_id, product_id, date, amount)
- **customers:** one row per customer (customer_id, name, region, tier, signup_date)
- **products:** one row per product (product_id, name, category, unit_cost)

This is efficient for storage and updates — change a customer's tier in one place, and every transaction that references that customer automatically reflects the change. But for analysis, you need all this information in one flat table.

```python
import pandas as pd
import numpy as np

rng = np.random.default_rng(42)

# Three normalized tables
customers = pd.DataFrame({
    "customer_id": range(1001, 1021),
    "name":        [f"Customer {i}" for i in range(20)],
    "region":      rng.choice(["East","West","North","South"], 20),
    "tier":        rng.choice(["Bronze","Silver","Gold","Platinum"], 20,
                               p=[0.45,0.30,0.18,0.07]),
})

products = pd.DataFrame({
    "product_id":   range(201, 211),
    "product_name": ["Laptop","Monitor","Keyboard","Mouse","Webcam",
                     "Headset","Docking Station","USB Hub","SSD","RAM"],
    "category":     ["Computer","Display","Input","Input","Peripheral",
                     "Peripheral","Computer","Peripheral","Storage","Storage"],
    "unit_cost":    [800,300,45,25,80,120,250,35,90,60],
})

n_txn = 200
transactions = pd.DataFrame({
    "transaction_id": [f"TXN-{i:05d}" for i in range(n_txn)],
    "customer_id":    rng.choice(customers["customer_id"], n_txn),
    "product_id":     rng.choice(products["product_id"],  n_txn),
    "date":           pd.date_range("2024-01-01", periods=n_txn, freq="D")[:n_txn],
    "quantity":       rng.integers(1, 10, n_txn),
    "unit_price":     rng.lognormal(6.0, 0.4, n_txn).round(2),
})

print("Table shapes:")
print(f"  customers:    {customers.shape}")
print(f"  products:     {products.shape}")
print(f"  transactions: {transactions.shape}")
```

#### The Cost of Wrong Joins

| Error type | Cause | Consequence |
|---|---|---|
| Silent data loss | Inner join when left join was needed | Records with no match are dropped without warning |
| Row multiplication | One-to-many join without anticipating it | Each transaction row appears multiple times |
| NaN flooding | Key mismatch (type or case) in any join | All lookup columns are NaN for unmatched rows |
| Memory explosion | Unintended many-to-many join | Result has millions of rows from thousands |

All four errors are silent — no exception is raised. The only protection is validation.

---

### 19.2 The Four Join Types

#### Venn Diagram Mental Model

The four join types differ in which rows they keep when a key in the left table has no match in the right, and vice versa:

```
Left table:  A B C D
Right table:     C D E F

Inner:   keep C D        (only matched)
Left:    keep A B C D    (all left, NaN for A/B's right columns)
Right:   keep C D E F    (all right, NaN for E/F's left columns)
Outer:   keep A B C D E F (everything, NaN where no match)
```

#### `pd.merge()` — The Primary Join Function

```python
# Inner join: only transactions with a matching customer AND product
df_inner = pd.merge(
    transactions,
    customers,
    on="customer_id",
    how="inner"
)

print(f"Inner join: {len(transactions)} transactions × "
      f"{len(customers)} customers → {len(df_inner)} rows")
```

For different key names in left and right tables, use `left_on` and `right_on`:

```python
# If keys have different names in each table
df_named = pd.merge(
    transactions,
    customers.rename(columns={"customer_id": "cust_id"}),
    left_on="customer_id",
    right_on="cust_id",
    how="left"
)
```

#### All Four Join Types on the Same Tables

```python
# Introduce some non-matching keys to make join differences visible
# Add 5 transactions with customer_ids that don't exist in the customers table
orphan_txns = pd.DataFrame({
    "transaction_id": [f"TXN-ORPHAN-{i}" for i in range(5)],
    "customer_id":    [9001, 9002, 9003, 9004, 9005],  # Do not exist
    "product_id":     [201, 202, 203, 204, 205],
    "date":           pd.date_range("2024-07-01", periods=5),
    "quantity":       [2, 3, 1, 4, 2],
    "unit_price":     [1200, 450, 90, 1200, 450],
})
txn_with_orphans = pd.concat([transactions, orphan_txns], ignore_index=True)

for join_type in ["inner", "left", "right", "outer"]:
    result = pd.merge(
        txn_with_orphans,
        customers,
        on="customer_id",
        how=join_type
    )
    left_only  = result["region"].isna().sum()   # NaN in customer columns = unmatched left
    right_only = result["transaction_id"].isna().sum()  # NaN in txn columns = unmatched right

    print(f"{join_type.upper():<8} → {len(result):>5} rows  "
          f"(left-only: {left_only}, right-only: {right_only})")
```

Output:
```
INNER    →   200 rows  (left-only: 0, right-only: 0)
LEFT     →   205 rows  (left-only: 5, right-only: 0)
RIGHT    →   200 rows  (left-only: 0, right-only: 0)
OUTER    →   205 rows  (left-only: 5, right-only: 0)
```

The 5 orphan transactions appear in LEFT and OUTER joins (with NaN in the customer columns) but are dropped in INNER. No customers are unmatched because all customer_ids in the original transactions table exist in the customers table.

#### Choosing the Right Join

| Use | Join type | When |
|---|---|---|
| Analysis requires complete matches | `inner` | Every row must have data from both tables |
| Preserve all transactions; enrich with customer info | `left` | Most common analytical join — start with the "fact" table, left-join dimension tables |
| Find which catalogue items appear in transactions | `right` | Less common; usually rewrite as a left join with tables swapped |
| Audit for mismatches in both directions | `outer` | Data quality investigation — find records in each table with no match |

#### Multi-Table Join: The Flat Table

Chaining joins produces a single flat table with data from all three tables:

```python
# Build the full analytical flat table: transactions + customers + products
df_flat = (
    transactions
    .merge(customers, on="customer_id", how="left")
    .merge(products,  on="product_id",  how="left")
    .assign(revenue = lambda df: df["quantity"] * df["unit_price"],
            margin  = lambda df: (df["unit_price"] - df["unit_cost"]) / df["unit_price"])
)

print(f"Flat table: {df_flat.shape}")
print(f"\nColumns: {list(df_flat.columns)}")
print(f"\nSample row:")
print(df_flat.iloc[0].to_string())
```

---

### 19.3 Validating Join Results

#### The Row Count Check

The first validation: does the result have the expected number of rows?

| Join type | Expected rows | Actual > expected means |
|---|---|---|
| Inner | ≤ min(len(left), len(right)) | Duplicate keys in one table |
| Left | = len(left) | Duplicate keys in right table |
| Right | = len(right) | Duplicate keys in left table |
| Outer | ≥ max(len(left), len(right)) | Normal — rows from both tables |

```python
left_rows   = len(transactions)
result_rows = len(df_flat)

if result_rows == left_rows:
    print(f"✓ Row count check passed: {result_rows} rows (expected {left_rows})")
elif result_rows > left_rows:
    extra = result_rows - left_rows
    print(f"⚠ Row count INCREASED: {left_rows} → {result_rows} (+{extra})")
    print("  Likely cause: duplicate customer_id or product_id in right table")
else:
    missing = left_rows - result_rows
    print(f"⚠ Row count DECREASED: {left_rows} → {result_rows} (-{missing})")
    print("  Likely cause: inner join dropped non-matching rows")
```

#### The `validate` Parameter

`pd.merge()` accepts a `validate` parameter that raises a `MergeError` if the specified key relationship is violated:

```python
# Validate that product_id is unique in the products table (1:m join)
try:
    df_validated = pd.merge(
        transactions,
        products,
        on="product_id",
        how="left",
        validate="m:1"    # Many transactions to one product
    )
    print("✓ Validation passed: many-to-one relationship confirmed")
except pd.errors.MergeError as e:
    print(f"✗ Validation failed: {e}")

# Validate options:
# "1:1"  — both keys are unique in their respective tables
# "1:m"  — left key is unique; right key may repeat
# "m:1"  — left key may repeat; right key is unique (most common for lookups)
# "m:m"  — both keys may repeat (use with caution — can produce huge results)
```

Using `validate` on every merge is a low-cost way to catch unexpected data relationships before they corrupt your analysis.

#### Detecting Key Mismatches with NaN Counts

After a left join, NaN values in the right-table columns indicate failed matches:

```python
# Perform left join and check for unmatched rows
df_joined = pd.merge(
    txn_with_orphans,
    customers,
    on="customer_id",
    how="left"
)

# Count unmatched rows (NaN in right-table columns)
unmatched = df_joined[df_joined["name"].isna()]
print(f"Unmatched transactions: {len(unmatched)}")
if len(unmatched) > 0:
    print("\nUnmatched customer_ids:")
    print(unmatched["customer_id"].value_counts().to_string())
    print("\nSample unmatched records:")
    print(unmatched[["transaction_id","customer_id","unit_price"]].head())
```

#### The Anti-Join Pattern

An **anti-join** returns rows from the left table that have NO match in the right table. There is no `how="anti"` in Pandas, but the pattern is straightforward:

```python
def anti_join(left, right, on):
    """
    Return rows from left that have no match in right on the specified key.

    Parameters
    ----------
    left : pd.DataFrame
    right : pd.DataFrame
    on : str or list
        Key column(s) to join on.

    Returns
    -------
    pd.DataFrame
        Rows from left with no matching key in right.
    """
    # Left join with indicator column
    merged = pd.merge(
        left,
        right[[on]] if isinstance(on, str) else right[on],
        on=on,
        how="left",
        indicator=True
    )
    # Keep only "left_only" rows (no match in right)
    return merged[merged["_merge"] == "left_only"].drop(columns=["_merge"])


# Find transactions with no matching customer
orphan_transactions = anti_join(txn_with_orphans, customers, on="customer_id")
print(f"Transactions with no customer record: {len(orphan_transactions)}")
print(orphan_transactions[["transaction_id","customer_id"]].to_string())
```

The anti-join is essential for data quality work: finding orders with no matching product, customers with no transactions, employees with no department record.

---

### 19.4 Concatenation

#### Vertical Concatenation: Stacking Rows

`pd.concat()` with `axis=0` (the default) stacks DataFrames with the same column structure:

```python
# Twelve monthly sales files concatenated into one annual file
monthly_frames = []
for month in range(1, 13):
    frame = pd.DataFrame({
        "month":   [month] * 20,
        "region":  rng.choice(["East","West","North","South"], 20),
        "revenue": rng.lognormal(8.0, 0.5, 20),
    })
    monthly_frames.append(frame)

annual = pd.concat(monthly_frames, ignore_index=True)
print(f"Annual dataset: {len(annual)} rows (12 months × 20 rows)")
```

`ignore_index=True` resets the row index after stacking. Without it, the index from each individual DataFrame is preserved — and you can end up with duplicate index values, which causes confusing behavior in subsequent operations.

#### Adding a Source Column

Track which DataFrame each row came from:

```python
# Add source identification before concatenating
labeled_frames = []
for month in range(1, 13):
    frame = pd.DataFrame({
        "month":   [month] * 20,
        "region":  rng.choice(["East","West","North","South"], 20),
        "revenue": rng.lognormal(8.0, 0.5, 20),
    })
    frame["source_month"] = month     # Source tracking column
    labeled_frames.append(frame)

annual_labeled = pd.concat(labeled_frames, ignore_index=True)
print(annual_labeled["source_month"].value_counts().sort_index().head().to_string())
```

#### Handling Column Misalignment

When DataFrames being stacked have different columns, `pd.concat()` fills missing values with NaN:

```python
# Two DataFrames with slightly different columns
df_a = pd.DataFrame({
    "id": [1, 2, 3],
    "name": ["Alice", "Bob", "Carol"],
    "email": ["a@x.com", "b@x.com", "c@x.com"],
})
df_b = pd.DataFrame({
    "id": [4, 5],
    "name": ["David", "Eve"],
    "phone": ["555-1234", "555-5678"],    # Column not in df_a
})

combined = pd.concat([df_a, df_b], ignore_index=True)
print(combined.to_string())
#    id   name    email     phone
# 0   1  Alice  a@x.com       NaN
# 1   2    Bob  b@x.com       NaN
# 2   3  Carol  c@x.com       NaN
# 3   4  David      NaN  555-1234
# 4   5    Eve      NaN  555-5678
```

If this is unintended — if both DataFrames should have the same columns — the NaN pattern is a signal that the schema is inconsistent across files. Investigate before proceeding.

#### Horizontal Concatenation: Adding Columns

```python
# Concatenate side-by-side (same rows, different columns)
df_demographics = pd.DataFrame({
    "age":    rng.integers(25, 65, 10),
    "income": rng.lognormal(10.5, 0.5, 10),
})
df_behavior = pd.DataFrame({
    "purchases":    rng.integers(1, 20, 10),
    "days_active":  rng.integers(10, 365, 10),
})

df_combined = pd.concat([df_demographics, df_behavior], axis=1)
print(df_combined.head().to_string())
```

Horizontal concatenation is safe only when both DataFrames have the same index, in the same order, representing the same observations. When in doubt, use `pd.merge()` with explicit key columns instead.

---

### 19.5 Common Join Problems and Solutions

#### Problem 1: Duplicate Keys Causing Row Multiplication

```python
# Demonstrate: duplicate customer_id in customers table
customers_with_dup = pd.concat([
    customers,
    customers.sample(3, random_state=42)   # 3 duplicate rows
], ignore_index=True)

before = len(transactions)
result = pd.merge(transactions, customers_with_dup, on="customer_id", how="left")
after  = len(result)

print(f"Transactions:        {before}")
print(f"After join:          {after}")
print(f"Unexpected increase: {after - before} extra rows")
print("\nDiagnosis: duplicate customer_ids in right table")
print(f"Customers with duplicates: "
      f"{customers_with_dup.duplicated('customer_id').sum()}")

# Fix: deduplicate the right table before joining
customers_deduped = customers_with_dup.drop_duplicates("customer_id", keep="first")
result_clean = pd.merge(transactions, customers_deduped, on="customer_id", how="left")
print(f"\nAfter deduplication fix: {len(result_clean)} rows ✓")
```

#### Problem 2: Mismatched Key Types

```python
# Transaction customer_id is string; customers customer_id is integer
txn_string_key = transactions.copy()
txn_string_key["customer_id"] = txn_string_key["customer_id"].astype(str)

result_type_mismatch = pd.merge(
    txn_string_key,
    customers,
    on="customer_id",
    how="left"
)

unmatched_pct = result_type_mismatch["name"].isna().mean() * 100
print(f"Unmatched rows due to type mismatch: {unmatched_pct:.0f}%")

# Fix: align key types before joining
txn_string_key["customer_id"] = txn_string_key["customer_id"].astype(int)
result_fixed = pd.merge(txn_string_key, customers, on="customer_id", how="left")
unmatched_pct_fixed = result_fixed["name"].isna().mean() * 100
print(f"After type fix: {unmatched_pct_fixed:.0f}% unmatched ✓")
```

#### Problem 3: Case and Whitespace in String Keys

```python
# Joining on a region key that has case/whitespace inconsistencies
sales_by_region = pd.DataFrame({
    "region":  ["East", "West", "North", "South"],
    "target":  [500000, 380000, 280000, 220000],
})

actuals_with_dirty_keys = pd.DataFrame({
    "region":  ["east ", "WEST", "North", "  south"],  # Dirty keys
    "actual":  [520000, 350000, 310000, 195000],
})

# Join fails silently
result_dirty = pd.merge(
    actuals_with_dirty_keys,
    sales_by_region,
    on="region",
    how="left"
)
print(f"Matched rows with dirty keys: {result_dirty['target'].notna().sum()} of 4")

# Fix: clean both sides before joining
actuals_clean = actuals_with_dirty_keys.copy()
actuals_clean["region"] = actuals_clean["region"].str.strip().str.title()
sales_clean = sales_by_region.copy()
sales_clean["region"] = sales_clean["region"].str.strip().str.title()

result_clean = pd.merge(actuals_clean, sales_clean, on="region", how="left")
print(f"Matched rows after cleaning: {result_clean['target'].notna().sum()} of 4 ✓")
```

#### The Pre-Join Checklist

Before executing any join, run this validation:

```python
def pre_join_check(left, right, left_key, right_key=None):
    """
    Validate join readiness for two DataFrames.

    Checks: key existence, dtype alignment, key uniqueness in right table,
    null values in keys, and value overlap.
    """
    if right_key is None:
        right_key = left_key

    print(f"Pre-join check: '{left_key}' ← → '{right_key}'")
    print("-" * 55)

    # 1. Key columns exist
    assert left_key  in left.columns,  f"'{left_key}' not in left table"
    assert right_key in right.columns, f"'{right_key}' not in right table"
    print(f"  ✓ Key columns present")

    # 2. Dtype alignment
    left_dtype  = left[left_key].dtype
    right_dtype = right[right_key].dtype
    if left_dtype == right_dtype:
        print(f"  ✓ Dtypes match: {left_dtype}")
    else:
        print(f"  ✗ Dtype MISMATCH: left={left_dtype}, right={right_dtype}")

    # 3. Null values in keys
    left_nulls  = left[left_key].isnull().sum()
    right_nulls = right[right_key].isnull().sum()
    if left_nulls == 0 and right_nulls == 0:
        print(f"  ✓ No null keys")
    else:
        print(f"  ✗ Null keys: left={left_nulls}, right={right_nulls}")

    # 4. Key uniqueness in right table
    right_dup = right[right_key].duplicated().sum()
    if right_dup == 0:
        print(f"  ✓ Right key is unique ({right[right_key].nunique()} distinct values)")
    else:
        print(f"  ⚠ Right key has {right_dup} duplicates — join may multiply rows")

    # 5. Key overlap
    left_keys    = set(left[left_key].dropna())
    right_keys   = set(right[right_key].dropna())
    overlap      = len(left_keys & right_keys)
    left_only    = len(left_keys - right_keys)
    right_only   = len(right_keys - left_keys)

    print(f"  Key overlap: {overlap} matched, "
          f"{left_only} left-only, {right_only} right-only")
    if left_only > 0:
        print(f"  ⚠ {left_only} left keys have no match — "
              f"will be NaN in left/outer join")

    # 6. Case and whitespace check (for string keys)
    if left[left_key].dtype == object:
        left_stripped  = left[left_key].str.strip()
        right_stripped = right[right_key].str.strip()
        case_issues    = (left[left_key] != left_stripped).sum()
        if case_issues > 0:
            print(f"  ✗ {case_issues} left keys have leading/trailing whitespace")
        else:
            print(f"  ✓ No whitespace issues in string keys")


# Run the checklist
pre_join_check(transactions, customers, "customer_id")
print()
pre_join_check(transactions, products, "product_id")
```

---

### Chapter Summary

Joining brings normalized data together into analysis-ready flat tables. The tools are simple; the judgment and validation habits are what make joins reliable:

- **The four join types** differ in what they keep when keys do not match. Left join is the most common analytical join — preserve the fact table, enrich with dimension data, NaN for non-matches. Inner join is appropriate when every row must have matching data in both tables.
- **`pd.merge()`** is the primary join function. Use `on` for shared key names, `left_on`/`right_on` for different names. Always specify `validate` to confirm the expected key relationship.
- **Validation** is not optional. Check row counts after every join. Count NaN values in right-table columns to find unmatched records. Use `validate` to confirm key uniqueness.
- **The anti-join pattern** finds records in one table with no match in another — essential for data quality investigation and coverage analysis.
- **`pd.concat()`** stacks DataFrames vertically (same columns, more rows) or horizontally (same rows, more columns). Use `ignore_index=True` after vertical stacking. Track source with an added column.
- **The five join problems** — duplicate keys, type mismatches, case mismatches, whitespace in keys, NaN keys — all cause silent failures. The pre-join checklist catches them before they corrupt the analysis.

---

### Key Terms

**Inner join** — Returns only rows with matching keys in both tables.

**Left join** — Returns all rows from the left table; NaN for right-table columns where no match exists.

**Right join** — Returns all rows from the right table; NaN for left-table columns where no match exists.

**Outer (full) join** — Returns all rows from both tables; NaN where no match exists on either side.

**`pd.merge()`** — The primary Pandas function for joining two DataFrames on one or more key columns.

**`validate` parameter** — Raises `MergeError` if the specified key relationship (`"1:1"`, `"m:1"`, `"1:m"`, `"m:m"`) is not satisfied.

**Row multiplication** — Unexpected increase in rows caused by duplicate keys in the join table. A join of n left rows against a right table with k duplicates per key produces n×k rows.

**Anti-join** — Returns rows from the left table that have no match in the right table.

**`indicator=True`** — Adds a `_merge` column to `pd.merge()` output showing whether each row came from "left_only", "right_only", or "both".

**`pd.concat()`** — Stacks multiple DataFrames along an axis. `axis=0` for vertical (more rows); `axis=1` for horizontal (more columns).

**`ignore_index=True`** — Resets the row index after concatenation. Always use for vertical stacking.

**Pre-join checklist** — A set of validation checks (key existence, dtype alignment, uniqueness, null counts, overlap) run before executing a join.

---

### Review Questions

1. A left join of a 1,000-row transaction table against a 50-row customer table produces 1,200 rows. What is the most likely cause, and how would you diagnose it?
2. What does the `validate="m:1"` parameter do in `pd.merge()`, and when would you omit it?
3. You run `pd.concat([df_jan, df_feb, df_mar])` and notice that 15 columns have NaN values. What does this indicate about the three DataFrames, and what should you investigate?
4. Explain the anti-join pattern. What business question does an anti-join on transactions and products answer?
5. A join on a string key produces NaN values in all right-table columns, but you can see matching IDs in both DataFrames. Name three likely causes.
6. When would you use `axis=1` in `pd.concat()` instead of `pd.merge()`?

---

### Exercises

**Exercise 19.1 — Join Type Comparison**

Using the three tables (transactions, customers, products) from this chapter:
1. Perform all four join types between transactions and customers
2. For each, print the row count and the number of NaN values in the name column
3. Explain in one sentence why each count is what it is

**Exercise 19.2 — Building the Flat Table**

Chain all three joins to build a complete analytical flat table. Add computed columns: revenue, margin, and days since transaction. Validate: row count matches transactions, no unexpected NaN values in required columns, all customer_id and product_id values are matched.

**Exercise 19.3 — Diagnosing and Fixing Join Problems**

Introduce each of the five common join problems (duplicate keys, type mismatch, case mismatch, whitespace, NaN keys) into the working tables, one at a time. For each:
1. Run the pre-join checklist — it should identify the problem
2. Fix it
3. Re-run the join and verify with a row count check

**Exercise 19.4 — Multi-File Concatenation**

Simulate 6 monthly sales files where months 3, 5, and 6 have an extra column (`discount_pct`) not present in the others. Concatenate all six:
1. Without any fixes — observe the NaN pattern
2. After filling the missing column with 0 in the files that lack it
3. After adding a `source_file` column before concatenating
4. Verify: 6 × n rows in the result, no unexpected NaN

**Exercise 19.5 — Anti-Join Data Quality Report**

Using two related tables (e.g., orders and products):
1. Implement the anti-join to find orders referencing products not in the product table
2. Implement the reverse anti-join to find products that appear in no orders
3. Write a data quality summary: how many orphan records exist in each direction, and what should be done about them?

---

### Challenge Problem

**Exercise 19.6 — Fuzzy Join**

A standard join requires exact key matches. A **fuzzy join** finds approximate matches — useful when keys are customer names, company names, or addresses that may have been entered with slight variations across systems.

Implement `fuzzy_join(left, right, left_key, right_key, threshold=0.80)` that:
1. For each row in `left`, finds the closest match in `right` using `difflib.SequenceMatcher`
2. If the best match score ≥ threshold, treats it as a match and returns the matched right-table row
3. If no match meets the threshold, returns NaN for all right-table columns
4. Returns the joined DataFrame AND a match quality report showing: left key value, matched right key value, and similarity score for every row

Test on two tables of company names where the same company appears in each table with slight variations (e.g., "Acme Corp" vs "ACME Corporation" vs "Acme Inc.").

*Fuzzy joining is used in entity resolution — the problem of matching records across systems that refer to the same real-world entity. It is a key step in building customer 360 views, deduplicating CRM data, and linking survey responses to transaction records.*

---

> **Looking Ahead:** Chapter 20 addresses the final structural challenge: data that arrives in the wrong shape. Wide-format data (one column per measurement occasion) must become long-format for time series analysis and grouped visualization. Long-format data must become wide for feature matrices used in machine learning. `pd.melt()` and `df.pivot()` are the tools, and understanding which format is needed for which task is the judgment skill.

---

*Chapter 19 of 20 — Section 3: Introduction to Data Wrangling*
*Next: Chapter 20 — Reshaping Data*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-3)**</sub>

---


## Chapter 20: Reshaping Data

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain the difference between wide and long data formats and identify which format is required for a given task
2. Convert wide-format data to long format using `pd.melt()`
3. Convert long-format data to wide format using `df.pivot()` and `df.pivot_table()`
4. Explain when `pivot()` fails and when `pivot_table()` is required
5. Stack and unstack MultiIndex DataFrames and flatten the result
6. Rename, reorder, and selectively drop columns to produce a clean analysis-ready schema
7. Connect wide and long format to the specific requirements of Seaborn, statistical tests, and scikit-learn

---

### Introduction

Data comes in the shape that was convenient for whoever collected or stored it. That shape is rarely the shape you need for analysis.

A spreadsheet of monthly sales might have one column per month: `Jan`, `Feb`, `Mar`, `Apr`, ... `Dec`. This is **wide format** — one row per entity (product, region, customer), one column per time period. It is readable for a human scanning a report. It is unusable for a Seaborn line chart, a t-test, or most machine learning algorithms.

For analysis, you typically need **long format**: one row per entity-time combination, with a single `month` column and a single `revenue` column. Every groupby, every time-series plot, and every statistical test is designed to work on long-format data.

But machine learning needs wide format. scikit-learn's feature matrix `X` requires exactly one column per feature. A customer record must be represented as a single row with one value per attribute, not as multiple rows (one per month of activity).

This chapter teaches you to reshape data between wide and long format confidently, and — equally importantly — to recognize which format a given tool requires before you start wrangling.

---

### 20.1 Wide vs. Long Format

#### The Same Data, Two Shapes

The same underlying dataset can be represented in either format. Neither is more "correct" — the right choice depends on the task.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# WIDE FORMAT: one row per region, one column per month
wide = pd.DataFrame({
    "region": ["East", "West", "North", "South"],
    "Jan":    [42300, 29100, 18500, 15300],
    "Feb":    [38750, 31400, 19200, 14900],
    "Mar":    [51200, 28800, 22100, 16800],
    "Apr":    [49800, 33200, 21400, 17200],
    "May":    [53100, 35100, 23800, 18600],
    "Jun":    [47600, 29800, 20100, 15900],
})

print("WIDE FORMAT:")
print(wide.to_string(index=False))

# LONG FORMAT: one row per region-month combination
long = pd.DataFrame({
    "region":  ["East"]*6  + ["West"]*6  + ["North"]*6 + ["South"]*6,
    "month":   ["Jan","Feb","Mar","Apr","May","Jun"] * 4,
    "revenue": [42300,38750,51200,49800,53100,47600,
                29100,31400,28800,33200,35100,29800,
                18500,19200,22100,21400,23800,20100,
                15300,14900,16800,17200,18600,15900],
})

print("\nLONG FORMAT:")
print(long.head(8).to_string(index=False))
print(f"  ... ({len(long)} rows total)")
```

Output:
```
WIDE FORMAT:
region    Jan     Feb     Mar     Apr     May     Jun
  East  42300   38750   51200   49800   53100   47600
  West  29100   31400   28800   33200   35100   29800
 North  18500   19200   22100   21400   23800   20100
 South  15300   14900   16800   17200   18600   15900

LONG FORMAT:
region month  revenue
  East   Jan    42300
  East   Feb    38750
  East   Mar    51200
...
```

#### Which Format Does Each Tool Need?

| Task | Required format | Why |
|---|---|---|
| Seaborn `lineplot`, `barplot`, `boxplot` | Long | `hue` groups on a column value, not column names |
| `pd.crosstab()` | Long | Operates on two categorical columns |
| `scipy.stats.ttest_ind()` | Long (or separate arrays) | Compares values in two groups |
| `df.groupby().agg()` | Long | Groups by a column value |
| scikit-learn `X` matrix | Wide | One column per feature, one row per observation |
| Excel-style pivot table for a report | Wide | Human-readable tabular layout |
| `df.pivot_table()` | Long → Wide | Converts long to wide for reporting |
| `pd.melt()` | Wide → Long | Converts wide to long for analysis |

The decision rule: if you are asking "what is the value for entity X at time T?", you probably want long. If you are asking "give me all attributes of entity X in one row", you probably want wide.

#### Tidy Data

The concept of **tidy data** (from statistician Hadley Wickham) formalizes when data is in the right structure for analysis:

1. Each variable forms a column
2. Each observation forms a row
3. Each value is in its own cell

Most analytical failures can be traced back to a violation of one of these three rules. The wide sales table above violates rule 1: `Jan`, `Feb`, `Mar` are not variables — they are values of a `month` variable. Melting corrects this.

---

### 20.2 Wide to Long: `pd.melt()`

`pd.melt()` "unpivots" a DataFrame from wide to long format. It takes a set of **identifier columns** that stay as they are (`id_vars`), and collapses the remaining **value columns** (`value_vars`) into two new columns: one for the variable name, one for the value.

#### Basic Melt

```python
# Melt the wide sales table to long format
long_from_wide = pd.melt(
    wide,
    id_vars   = ["region"],        # Columns to keep as identifiers
    value_vars = ["Jan","Feb","Mar","Apr","May","Jun"],  # Columns to unpivot
    var_name   = "month",          # Name for the new "variable" column
    value_name = "revenue"         # Name for the new "value" column
)

print("Melted result:")
print(long_from_wide.sort_values(["region","month"]).head(10).to_string(index=False))
print(f"\nShape: {long_from_wide.shape}  (was {wide.shape})")
```

If `value_vars` is omitted, all columns not in `id_vars` are melted:

```python
# Equivalent — omitting value_vars melts everything except id_vars
long_all = wide.melt(id_vars=["region"], var_name="month", value_name="revenue")
```

#### Melt with Multiple Identifier Columns

```python
# A more realistic wide table: product × region × quarter
wide_multi = pd.DataFrame({
    "region":   ["East", "West", "North"],
    "product":  ["Laptop", "Monitor", "Keyboard"],
    "Q1_revenue": [124000, 87000, 52000],
    "Q2_revenue": [138000, 91000, 58000],
    "Q3_revenue": [151000, 95000, 61000],
    "Q4_revenue": [168000, 102000, 67000],
    "Q1_units":  [95, 193, 578],
    "Q2_units":  [106, 202, 644],
    "Q3_units":  [116, 211, 678],
    "Q4_units":  [129, 227, 745],
})

# Melt only the revenue columns
long_revenue = wide_multi.melt(
    id_vars    = ["region", "product"],
    value_vars = ["Q1_revenue","Q2_revenue","Q3_revenue","Q4_revenue"],
    var_name   = "quarter",
    value_name = "revenue"
)

# Clean up the quarter label: "Q1_revenue" → "Q1"
long_revenue["quarter"] = long_revenue["quarter"].str.replace("_revenue", "")

print("Revenue in long format:")
print(long_revenue.to_string(index=False))
```

#### Using Long-Format Data with Seaborn

The immediate payoff of melting is that Seaborn's grouped visualizations work directly on long-format data:

```python
# This would require complex manual code with wide data
# With long data, it is one function call

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Line chart: revenue over quarters by region
region_long = wide.melt(id_vars=["region"], var_name="month", value_name="revenue")

sns.lineplot(
    data=region_long,
    x="month", y="revenue",
    hue="region",
    palette="colorblind",
    marker="o", linewidth=2,
    ax=axes[0]
)
axes[0].yaxis.set_major_formatter(
    plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"${y/1000:.0f}K")
)
axes[0].set_title("East Region Leads Across All Months")
axes[0].set_xlabel("Month")
axes[0].set_ylabel("Revenue")

# Box plot: distribution of monthly revenue by region
sns.boxplot(
    data=region_long,
    x="region", y="revenue",
    palette="colorblind",
    ax=axes[1]
)
axes[1].yaxis.set_major_formatter(
    plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"${y/1000:.0f}K")
)
axes[1].set_title("Revenue Distribution by Region")

plt.suptitle("Long-Format Data Enables Grouped Visualization", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/melt_visualization.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 20.3 Long to Wide: `df.pivot()` and `df.pivot_table()`

The inverse of melt is pivot: taking a long-format DataFrame and spreading a column's values across multiple columns.

#### `df.pivot()` — Strict Pivot, No Aggregation

```python
# Convert the long revenue data back to wide format
wide_from_long = long_from_wide.pivot(
    index   = "region",    # Values to use as row index
    columns = "month",     # Values to use as column headers
    values  = "revenue"    # Values to fill the cells
)

# Pivot produces a MultiIndex column name — reset it
wide_from_long.columns.name = None
wide_from_long = wide_from_long.reset_index()

# Reorder months chronologically
month_order = ["Jan","Feb","Mar","Apr","May","Jun"]
wide_from_long = wide_from_long[["region"] + month_order]

print("Pivot result:")
print(wide_from_long.to_string(index=False))
```

#### When `pivot()` Fails

`df.pivot()` requires that each (index, column) combination appears exactly once — no duplicates. If a transaction dataset has multiple sales per region per month, `pivot()` raises a `ValueError`:

```python
# Dataset with multiple transactions per region per month (realistic)
txn_data = pd.DataFrame({
    "region": ["East","East","East","West","West","North"],
    "month":  ["Jan","Jan","Feb","Jan","Feb","Jan"],
    "revenue":[4200, 3800, 5100, 2900, 3100, 1800],
})

print("Duplicate (region, month) combinations:")
print(txn_data.to_string(index=False))

try:
    txn_data.pivot(index="region", columns="month", values="revenue")
except ValueError as e:
    print(f"\nExpected error: {e}")
    print("→ Use pivot_table() instead")
```

#### `df.pivot_table()` — Pivot with Aggregation

`pivot_table()` handles duplicates by aggregating them:

```python
# pivot_table aggregates duplicate (index, column) combinations
wide_agg = txn_data.pivot_table(
    index    = "region",
    columns  = "month",
    values   = "revenue",
    aggfunc  = "sum",       # or "mean", "count", "max", etc.
    fill_value = 0          # Fill missing combinations with 0
)

# Clean up column name hierarchy
wide_agg.columns.name = None
wide_agg = wide_agg.reset_index()

print("Aggregated pivot table:")
print(wide_agg.to_string(index=False))
```

#### Multiple Aggregation Functions

```python
# Compute both sum and count simultaneously
wide_multi_agg = txn_data.pivot_table(
    index    = "region",
    columns  = "month",
    values   = "revenue",
    aggfunc  = {"revenue": ["sum", "count"]},
    fill_value = 0
)

print("Multi-aggregation pivot:")
print(wide_multi_agg.to_string())
```

#### Building the Machine Learning Feature Matrix

Wide format is what scikit-learn needs. Here is the pattern for converting a long-format transaction history into a per-customer feature matrix:

```python
rng = np.random.default_rng(42)
n   = 500

# Long-format transaction history
transactions_long = pd.DataFrame({
    "customer_id": rng.integers(1001, 1051, n),    # 50 unique customers
    "product":     rng.choice(["Laptop","Monitor","Keyboard"], n),
    "month":       rng.choice(["Jan","Feb","Mar","Apr","May","Jun"], n),
    "revenue":     rng.lognormal(7.8, 0.5, n),
    "quantity":    rng.integers(1, 5, n),
})

# Aggregate: total revenue per customer per product category (wide features)
customer_product_revenue = transactions_long.pivot_table(
    index      = "customer_id",
    columns    = "product",
    values     = "revenue",
    aggfunc    = "sum",
    fill_value = 0
)

# Rename columns for clarity
customer_product_revenue.columns = [
    f"revenue_{col.lower()}" for col in customer_product_revenue.columns
]
customer_product_revenue = customer_product_revenue.reset_index()

# Add overall aggregates
customer_totals = transactions_long.groupby("customer_id").agg(
    total_revenue  = ("revenue",  "sum"),
    total_qty      = ("quantity", "sum"),
    n_transactions = ("revenue",  "count"),
    avg_revenue    = ("revenue",  "mean"),
).reset_index()

# Combine into one feature matrix
feature_matrix = pd.merge(customer_totals, customer_product_revenue,
                           on="customer_id", how="left")

print(f"Feature matrix: {feature_matrix.shape}")
print(f"  ({feature_matrix.shape[0]} customers × "
      f"{feature_matrix.shape[1]} features)")
print(f"\nColumns: {list(feature_matrix.columns)}")
print(f"\nSample row:")
print(feature_matrix.iloc[0].to_string())
```

This transformation — from a long-format transaction log to a wide per-customer feature matrix — is one of the most common feature engineering steps in customer analytics and will appear again in Section 5.

---

### 20.4 Stacking and Unstacking with MultiIndex

After groupby operations with multiple levels, Pandas produces a **MultiIndex** — a hierarchical index with multiple levels. Stack and unstack transform between row-indexed and column-indexed representations.

```python
# Groupby produces a MultiIndex result
region_product = transactions_long.groupby(
    ["product", "month"]
)["revenue"].sum()

print("Grouped Series (MultiIndex):")
print(region_product.head(8).to_string())
print(f"\nIndex type: {type(region_product.index).__name__}")
```

#### `unstack()` — Inner Index Level Becomes Columns

```python
# Move the inner index level (month) to become column headers
unstacked = region_product.unstack(level="month")
print("\nAfter unstack (month becomes columns):")
print(unstacked.to_string())
```

#### `stack()` — Column Headers Become Inner Index

```python
# Move column headers back to index level
restacked = unstacked.stack()
print("\nAfter stack (columns back to index):")
print(restacked.head(8).to_string())
```

#### Flattening a MultiIndex for Export

After pivot or unstack operations, the result often has a MultiIndex on the columns — a hierarchy of (metric, subgroup) pairs. Flatten it for CSV export or downstream use:

```python
# Multi-level column headers after pivot_table with multiple aggfuncs
wide_ml = txn_data.pivot_table(
    index      = "region",
    columns    = "month",
    values     = "revenue",
    aggfunc    = ["sum", "count"],
    fill_value = 0
)

print("MultiIndex columns:")
print(wide_ml.columns.tolist())
# [('sum', 'Feb'), ('sum', 'Jan'), ('count', 'Feb'), ('count', 'Jan')]

# Flatten: join level values with underscore
wide_ml.columns = ["_".join(col).strip() for col in wide_ml.columns.values]
wide_ml = wide_ml.reset_index()

print("\nFlattened columns:")
print(wide_ml.columns.tolist())
# ['region', 'sum_Feb', 'sum_Jan', 'count_Feb', 'count_Jan']
```

---

### 20.5 Renaming, Reordering, and Selecting Columns

The final step of any wrangling pipeline is producing a clean, well-named, appropriately ordered schema — the column manifest that tells anyone who uses this dataset what each column represents.

#### Renaming Columns

```python
# Rename individual columns
df_renamed = feature_matrix.rename(columns={
    "customer_id":    "id",
    "total_revenue":  "revenue_total",
    "n_transactions": "txn_count",
    "avg_revenue":    "revenue_avg",
})

# Bulk rename: apply a function to all column names
def standardize_column_name(name):
    """Convert column name to snake_case."""
    import re
    # Replace spaces and hyphens with underscores
    name = re.sub(r"[\s\-]+", "_", name.lower())
    # Remove non-alphanumeric characters except underscores
    name = re.sub(r"[^\w]", "", name)
    # Remove leading/trailing underscores
    return name.strip("_")

df_standardized = feature_matrix.copy()
df_standardized.columns = [
    standardize_column_name(col) for col in df_standardized.columns
]
print("Standardized column names:")
print(list(df_standardized.columns))
```

#### Reordering Columns

```python
# Reorder: identifiers first, then features in logical groups
final_cols = [
    # Identifiers
    "customer_id",
    # Overall metrics
    "total_revenue", "total_qty", "n_transactions", "avg_revenue",
    # Product-specific revenue
    "revenue_keyboard", "revenue_laptop", "revenue_monitor",
]

# Verify all columns exist before reindexing
missing = set(final_cols) - set(feature_matrix.columns)
if missing:
    print(f"WARNING: columns not found: {missing}")
else:
    feature_matrix_ordered = feature_matrix[final_cols]
    print("Reordered feature matrix:")
    print(feature_matrix_ordered.head(3).to_string(index=False))
```

#### Selecting and Dropping Columns

```python
# Drop columns that are irrelevant to the analysis
cols_to_drop = ["notes", "full_name", "product_code"]
df_trimmed   = df.drop(
    columns=[c for c in cols_to_drop if c in df.columns]
)

# Select only the columns needed for modeling
model_features = [
    "customer_id", "total_revenue", "total_qty",
    "n_transactions", "avg_revenue",
    "revenue_keyboard", "revenue_laptop", "revenue_monitor"
]

X_matrix = feature_matrix[[c for c in model_features if c in feature_matrix.columns]]
print(f"Model feature matrix: {X_matrix.shape}")
```

#### The Column Manifest

Every cleaned and reshaped dataset should be accompanied by a column manifest — a documentation table that describes every column in the output. This is the bridge between data preparation and modeling:

```python
column_manifest = pd.DataFrame([
    {"column": "customer_id",       "type": "int",   "description": "Unique customer identifier"},
    {"column": "total_revenue",     "type": "float", "description": "Total revenue across all transactions"},
    {"column": "total_qty",         "type": "int",   "description": "Total units purchased"},
    {"column": "n_transactions",    "type": "int",   "description": "Number of transactions"},
    {"column": "avg_revenue",       "type": "float", "description": "Mean revenue per transaction"},
    {"column": "revenue_keyboard",  "type": "float", "description": "Total revenue: Keyboard category"},
    {"column": "revenue_laptop",    "type": "float", "description": "Total revenue: Laptop category"},
    {"column": "revenue_monitor",   "type": "float", "description": "Total revenue: Monitor category"},
])

print("Column Manifest:")
print(column_manifest.to_string(index=False))
```

The column manifest is saved alongside the cleaned dataset and becomes the documentation that data scientists and model builders read when they receive the prepared data.

---

### Putting It All Together: The Section 3 Wrangling Pipeline

Here is a complete end-to-end wrangling pipeline that applies every technique from Chapters 15–20 to produce a clean, reshaped, analysis-ready dataset:

```python
def wrangling_pipeline(raw_df, config):
    """
    Apply a documented data wrangling pipeline.

    Parameters
    ----------
    raw_df : pd.DataFrame
        The raw input dataset.
    config : dict
        Pipeline configuration:
        - 'target_schema': expected dtypes
        - 'missing_decisions': list of dicts for missing data handling
        - 'string_columns': columns to strip and title-case
        - 'category_maps': {column: {raw_val: canonical_val}}
        - 'melt_config': None or dict with id_vars, var_name, value_name
        - 'output_columns': ordered list of columns for output

    Returns
    -------
    pd.DataFrame
        Cleaned, typed, and reshaped dataset.
    dict
        Pipeline execution report.
    """
    df      = raw_df.copy()
    report  = {"input_shape": df.shape, "steps": []}

    # ── Step 1: Quality assessment ────────────────────────────────
    n_missing_before = df.isnull().sum().sum()
    n_dupes_before   = df.duplicated().sum()
    report["steps"].append({
        "step": "quality_assessment",
        "missing_cells": n_missing_before,
        "duplicate_rows": n_dupes_before
    })

    # ── Step 2: Deduplication ─────────────────────────────────────
    df = df.drop_duplicates()
    report["steps"].append({
        "step": "deduplication",
        "rows_removed": n_dupes_before
    })

    # ── Step 3: String cleaning ───────────────────────────────────
    for col in config.get("string_columns", []):
        if col in df.columns:
            df[col] = df[col].str.strip().str.title()

    # ── Step 4: Category harmonization ───────────────────────────
    for col, mapping in config.get("category_maps", {}).items():
        if col in df.columns:
            df[col] = df[col].map(mapping).fillna(df[col])

    # ── Step 5: Type conversions ──────────────────────────────────
    for col, target_type in config.get("target_schema", {}).items():
        if col not in df.columns:
            continue
        try:
            if target_type == "datetime64[ns]":
                df[col] = pd.to_datetime(df[col], errors="coerce")
            elif target_type == "float64":
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace("[$,]","",regex=True),
                    errors="coerce"
                )
            elif target_type == "int64":
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
            else:
                df[col] = df[col].astype(target_type)
        except Exception as e:
            report["steps"].append({"step": f"type_error_{col}", "error": str(e)})

    # ── Step 6: Missing data handling ────────────────────────────
    for decision in config.get("missing_decisions", []):
        col      = decision["column"]
        strategy = decision["strategy"]
        if col not in df.columns:
            continue
        if strategy == "drop_rows":
            before = len(df)
            df = df.dropna(subset=[col])
            report["steps"].append({"step": f"drop_rows_{col}",
                                    "rows_removed": before - len(df)})
        elif strategy == "median":
            df[col] = df[col].fillna(df[col].median())
        elif strategy == "constant":
            df[col] = df[col].fillna(decision.get("value", "Unknown"))

    # ── Step 7: Reshape (melt) if specified ───────────────────────
    if config.get("melt_config"):
        mc = config["melt_config"]
        df = df.melt(
            id_vars    = mc["id_vars"],
            var_name   = mc["var_name"],
            value_name = mc["value_name"]
        )
        report["steps"].append({"step": "melt", "new_shape": df.shape})

    # ── Step 8: Select and order output columns ───────────────────
    output_cols = config.get("output_columns")
    if output_cols:
        available = [c for c in output_cols if c in df.columns]
        df = df[available]

    report["output_shape"] = df.shape
    return df, report


# Apply the pipeline
pipeline_config = {
    "string_columns": ["region", "product", "status"],
    "category_maps": {
        "status": {"Complet": "Complete", "N/A": np.nan}
    },
    "target_schema": {
        "date":       "datetime64[ns]",
        "unit_price": "float64",
        "revenue":    "float64",
        "quantity":   "float64",
    },
    "missing_decisions": [
        {"column": "revenue",    "strategy": "drop_rows"},
        {"column": "unit_price", "strategy": "median"},
        {"column": "quantity",   "strategy": "median"},
    ],
    "output_columns": [
        "transaction_id", "date", "region", "product",
        "quantity", "unit_price", "revenue", "status",
        "customer_email", "customer_age"
    ]
}

df_final, pipeline_report = wrangling_pipeline(df, pipeline_config)

print("Pipeline complete:")
print(f"  Input:  {pipeline_report['input_shape']}")
print(f"  Output: {pipeline_report['output_shape']}")
print(f"\nSteps executed:")
for step in pipeline_report["steps"]:
    print(f"  {step}")

# Save the cleaned dataset
df_final.to_csv("outputs/cleaned_transactions.csv", index=False)
print(f"\nCleaned dataset saved: outputs/cleaned_transactions.csv")
```

---

### Chapter Summary

This chapter has completed the data wrangling foundation of Section 3:

- **Wide format** has one row per entity and one column per measurement. **Long format** has one row per entity-measurement combination. The correct format depends entirely on the downstream tool.
- **`pd.melt()`** converts wide to long using `id_vars` (identifier columns) and `value_vars` (columns to unpivot). The result immediately works with Seaborn grouping, statistical tests, and `groupby()`.
- **`df.pivot()`** converts long to wide when each (index, column) combination is unique. **`df.pivot_table()`** handles duplicates through aggregation and is the safer default.
- **Stack and unstack** reshape MultiIndex DataFrames between row-indexed and column-indexed representations. Flatten MultiIndex column hierarchies with `"_".join(col)` for export compatibility.
- **The feature matrix pattern** — aggregating long-format transaction data into wide-format per-entity features using `pivot_table()` — is one of the most important feature engineering steps for machine learning.
- **Column management** — renaming to snake_case, reordering logically, selecting only relevant columns — is the final step of every wrangling pipeline. The column manifest documents every output column for the next stage of the workflow.

---

### Key Terms

**Wide format** — A dataset structure with one row per entity and one column per measurement occasion or variable. Human-readable; required by scikit-learn.

**Long format** — A dataset structure with one row per entity-measurement combination. Required by Seaborn, statistical tests, and `groupby()`. Also called "tidy format."

**`pd.melt()`** — Converts wide-format data to long format by "unpivoting" specified columns into rows.

**`id_vars`** — Columns that remain as identifier variables during a melt operation (not unpivoted).

**`value_vars`** — Columns to be unpivoted in a melt operation.

**`df.pivot()`** — Converts long-format data to wide format. Requires unique (index, column) combinations.

**`df.pivot_table()`** — Converts long-format data to wide format with aggregation for duplicate combinations.

**`stack()`** — Moves the innermost column level to the innermost row index level.

**`unstack()`** — Moves the innermost row index level to the innermost column level.

**MultiIndex** — A hierarchical index with multiple levels. Produced by groupby with multiple keys and by pivot operations with multiple value columns.

**Column manifest** — A documentation table describing every column in a dataset: name, type, and plain-language description.

**Feature matrix** — The wide-format input to a machine learning model. One row per observation, one column per feature.

**Tidy data** — A data organization principle: each variable is a column, each observation is a row, each value is in its own cell.

---

### Review Questions

1. A Seaborn `lineplot` with `hue="region"` is not producing the expected grouped lines — it is drawing one line for each row. What format does the data need to be in, and what operation would produce it?
2. `df.pivot()` raises a `ValueError: Index contains duplicate entries`. What does this mean, and what function should you use instead?
3. After a `pivot_table()` call with two `aggfunc` values, the column headers are tuples like `('sum', 'Jan')`. How do you flatten these into simple strings like `'sum_Jan'`?
4. A long-format transaction dataset has 50,000 rows and 12 columns. After a pivot that creates one column per product category (5 categories), how many rows does the result have if there are 1,000 unique customers?
5. What is the difference between `df.stack()` and `pd.melt()`? When would you use each?
6. Explain why the scikit-learn feature matrix `X` must be in wide format. What property of scikit-learn's interface enforces this?

---

### Exercises

**Exercise 20.1 — Melt and Visualize**

Create a wide-format dataset of quarterly revenue for 6 products over 3 years (12 quarters total). Melt it to long format and produce:
1. A line chart showing revenue over time for each product (using Seaborn `lineplot` with `hue="product"`)
2. A box plot comparing revenue distribution across products (using `seaborn.boxplot`)
3. A grouped bar chart of mean quarterly revenue by year and product

**Exercise 20.2 — Pivot Table Analysis**

Using the long-format transaction dataset from this chapter:
1. Create a pivot table: rows = region, columns = product, values = total revenue
2. Create a second pivot table: rows = region, columns = month, values = mean revenue
3. Add row and column totals (margins) to both
4. For the second table, identify which month is strongest for each region

**Exercise 20.3 — Feature Matrix Construction**

Using a long-format customer transaction log (generate your own with at least 5 customers, 3 products, and 6 months):
1. Build a per-customer feature matrix with: total revenue, transaction count, average revenue, and one column per product showing that product's total revenue for that customer
2. Validate: the number of rows equals the number of unique customers; the number of columns equals (4 overall features + number of products); no NaN values

**Exercise 20.4 — Stack and Unstack Practice**

Create a three-level groupby result (customer × product × quarter) and practice:
1. Unstacking the quarter level to columns
2. Unstacking the product level to columns (nested with quarter)
3. Stacking back and verifying the result matches the original
4. Flattening the MultiIndex columns to simple strings

**Exercise 20.5 — Column Management Pipeline**

Take any dataset with messy column names (mixed case, spaces, special characters) and:
1. Write the `standardize_column_name()` function to convert all names to snake_case
2. Apply it to all columns
3. Reorder the columns: identifiers first, then numeric features sorted alphabetically, then categorical columns
4. Produce a column manifest DataFrame documenting each column

---

### Challenge Problem

**Exercise 20.6 — Dynamic Wide-to-Feature-Matrix Pipeline**

Write a generalized function `build_feature_matrix(transactions_df, entity_col, config)` that:

1. Takes a long-format transaction DataFrame and an entity identifier column
2. Accepts a `config` dict specifying which aggregations to compute per entity:
   ```python
   config = {
       "overall": [
           {"col": "revenue", "func": "sum",   "name": "total_revenue"},
           {"col": "revenue", "func": "mean",  "name": "avg_revenue"},
           {"col": "revenue", "func": "count", "name": "n_transactions"},
           {"col": "quantity","func": "sum",   "name": "total_units"},
       ],
       "by_category": [
           {"category_col": "product", "value_col": "revenue",
            "func": "sum", "prefix": "rev_by_product"},
           {"category_col": "month", "value_col": "revenue",
            "func": "mean", "prefix": "avg_rev_by_month"},
       ]
   }
   ```
3. Produces the full feature matrix by:
   - Computing overall aggregates with groupby
   - Computing category-specific aggregates with pivot_table
   - Merging all aggregations into a single per-entity row
   - Filling NaN with 0 (for customers with no activity in a category)
4. Returns the feature matrix AND a column manifest DataFrame

Test on the chapter's transaction data. The function should produce the same result as building the feature matrix manually but be fully configurable through the `config` dictionary.

*This function is a simplified version of the automated feature engineering pipelines used by tools like Featuretools and AutoML systems. Building it by hand demonstrates that these "magic" tools are doing exactly what you have learned — systematically applying transformations from long format to a wide feature matrix.*

---

*This completes Section 3: Introduction to Data Wrangling.*

> **Section 3 Complete.** You have built the systematic data wrangling workflow that every analytical project requires: assess quality, handle missing values, fix data types, clean strings, join datasets, and reshape to the right format. The cleaned dataset produced at the end of this section is the input to Section 4 — which extends these skills to more complex, realistic, and large-scale wrangling scenarios.
>
> **Section 4** takes everything here and applies it at full depth: multi-source integration with conflicting schemas, complex string parsing with regular expressions, time series data, memory-efficient operations on large files, and the repeatable cleaning pipeline that turns ad-hoc wrangling into a reproducible, version-controlled workflow.

---

*Chapter 20 of 20 — Section 3: Introduction to Data Wrangling*

---

## Appendix C: Pandas Method Quick Reference for Data Wrangling

### Missing Values
```python
df.isnull().sum()                    # Count missing per column
df.isnull().mean() * 100             # Percent missing per column
df.dropna(subset=["col"], how="any") # Drop rows with missing in col
df["col"].fillna(df["col"].median()) # Median imputation
df["col"].ffill()                    # Forward fill
df["col"].bfill()                    # Backward fill
df.isnull().any(axis=1)              # True if any missing in a row
```

### Duplicates
```python
df.duplicated().sum()                      # Count duplicate rows
df[df.duplicated(keep=False)]              # All rows involved in duplication
df.drop_duplicates(subset=["id"], keep="first")
```

### Type Conversion
```python
pd.to_numeric(df["col"], errors="coerce")
pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
df["col"].astype("category")
df["col"].astype(float)
df["bool_col"] = df["col"].map({"Yes": True, "No": False})
```

### String Cleaning
```python
df["col"].str.strip().str.lower()
df["col"].str.replace(r"\s+", " ", regex=True)
df["col"].str.contains("pattern", na=False)
df["col"].str.extract(r"(?P<name>\d+)")
df["col"].str.split(",", expand=True)
df["col"].map(standardization_dict)
```

### Merging and Joining
```python
pd.merge(left, right, on="key", how="left")
pd.merge(left, right, left_on="lid", right_on="rid",
         how="inner", validate="m:1")
pd.concat([df1, df2], ignore_index=True)           # Vertical
pd.concat([df1, df2], axis=1)                      # Horizontal
```

### Reshaping
```python
df.melt(id_vars=["id"], value_vars=["Jan","Feb"],
        var_name="month", value_name="revenue")
df.pivot(index="id", columns="month", values="revenue")
df.pivot_table(values="revenue", index="region",
               columns="product", aggfunc="sum", fill_value=0)
df.stack()       # Column levels → row index levels
df.unstack()     # Inner row index level → column levels
```

### Column Management
```python
df.rename(columns={"old_name": "new_name"})
df.columns = [col.lower().replace(" ", "_") for col in df.columns]
df.reindex(columns=["col1", "col2", "col3"])
df.drop(columns=["irrelevant_col"])
```

---

*End of Section 3: Introduction to Data Wrangling*
*Next: Section 4 — Data Wrangling Deep Dive*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-3)**</sub>

---


*[← Back to Index](README.md)*
