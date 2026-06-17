# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 3: Introduction to Data Wrangling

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
