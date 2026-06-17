# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 3: Introduction to Data Wrangling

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
