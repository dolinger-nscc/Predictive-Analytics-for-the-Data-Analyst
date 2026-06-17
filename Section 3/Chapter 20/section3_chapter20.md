# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 3: Introduction to Data Wrangling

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
