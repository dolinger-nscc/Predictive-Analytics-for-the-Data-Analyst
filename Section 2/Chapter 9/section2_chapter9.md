# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 2: Statistics with Python

## Chapter 9: Pandas — Tabular Data in Python

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain the Pandas data model: Series, DataFrame, and Index
2. Load CSV data using `pd.read_csv()` and interpret its key parameters
3. Conduct a systematic first inspection of a new dataset
4. Select columns and rows using bracket notation, `.loc[]`, and `.iloc[]`
5. Filter rows using boolean conditions and the `.query()` method
6. Create and transform columns using vectorized expressions, `.apply()`, and the `.str` accessor
7. Sort DataFrames by one or more columns and rank values within groups
8. Aggregate data using `.groupby()`, `.agg()`, `.transform()`, and `.pivot_table()`
9. Connect every Pandas operation to the manual Python equivalent from Section 1

---

### Introduction

In Chapter 6, you loaded a CSV file by opening it, iterating line by line, splitting on commas, converting types manually, and building a list of dictionaries. In Chapter 8, you performed calculations on those values using NumPy arrays — fast, but without any notion of column names, row labels, or the ability to mix data types in a single structure.

**Pandas** is the library that bridges these two worlds. It provides the **DataFrame** — a two-dimensional, labeled, heterogeneous data structure that is the central object of data analysis in Python. A DataFrame has column names instead of anonymous indices, a row index that enables alignment and joining, and an API that turns what took 30 lines of raw Python into 3 lines of readable, expressive code.

Pandas is built directly on top of NumPy. Every column in a DataFrame is a NumPy array under the hood. Every operation you learned in Chapter 8 — vectorization, boolean masking, aggregation with `axis` — has a direct Pandas equivalent that adds labels, alignment, and a more readable syntax. You are not learning something new; you are learning a more powerful interface to something you already understand.

By the end of this chapter, Pandas will be your primary tool for every data task in this book. The manual approaches from Section 1 will have served their purpose: you understand what Pandas is doing beneath the surface, which means you can debug it, extend it, and explain it.

---

### 9.1 The Pandas Data Model

#### The Series: A Labeled 1D Array

A **Series** is a one-dimensional array with an associated index. Think of it as a single column from a spreadsheet — a sequence of values, each with a label.

```python
import pandas as pd
import numpy as np

# Create a Series from a list
monthly_sales = pd.Series(
    [42300, 38750, 51200, 49800, 53100, 47600,
     61200, 58900, 45300, 52400, 63800, 71500],
    index=["Jan","Feb","Mar","Apr","May","Jun",
           "Jul","Aug","Sep","Oct","Nov","Dec"],
    name="revenue"
)

print(monthly_sales)
# Jan    42300
# Feb    38750
# Mar    51200
# ...
# Dec    71500
# Name: revenue, dtype: int64
```

Unlike a NumPy array, a Series carries:
- **An index** — the row labels (here, month names)
- **A name** — the column name it would have in a DataFrame
- **A dtype** — the data type of its values

Arithmetic on a Series works element-wise, just like NumPy — but alignment happens by index label, not by position. This is one of the most powerful and occasionally surprising features of Pandas:

```python
# Two Series with different index order — Pandas aligns by label
q1 = pd.Series({"Jan": 42300, "Feb": 38750, "Mar": 51200})
q1_targets = pd.Series({"Mar": 45000, "Jan": 40000, "Feb": 38000})

variance = q1 - q1_targets    # Aligned by label name, not position
print(variance)
# Jan     2300
# Feb      750
# Mar     6200
# dtype: int64
```

This alignment by label is the feature that makes joining datasets in Pandas so natural — it is automatic and exact.

#### The DataFrame: A Labeled 2D Table

A **DataFrame** is a two-dimensional structure of rows and columns. It is the primary data structure for the rest of this book — every dataset you load, every feature matrix you build, and every result set you produce will be a DataFrame.

You can think of a DataFrame as:
- A dictionary of Series, all sharing the same index
- A spreadsheet with named columns and labeled rows
- A database table in memory

```python
# Create a DataFrame from a dictionary of lists
sales_data = pd.DataFrame({
    "month":    ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"],
    "revenue":  [42300,38750,51200,49800,53100,47600,
                 61200,58900,45300,52400,63800,71500],
    "target":   [40000,40000,45000,45000,50000,50000,
                 55000,55000,50000,50000,60000,65000],
    "region":   ["East"] * 12
})

print(sales_data.head())
#   month  revenue  target region
# 0   Jan    42300   40000   East
# 1   Feb    38750   40000   East
# 2   Mar    51200   45000   East
# 3   Apr    49800   45000   East
# 4   May    53100   50000   East
```

Notice the leftmost column of numbers (0, 1, 2, 3, 4) — that is the **Index**: the default row labels assigned when no explicit index is provided. The index is not a data column; it is part of the DataFrame's structure.

#### The Index: Row Labels and Alignment

The **Index** is what distinguishes a Pandas DataFrame from a NumPy 2D array. Every row has a label, and Pandas uses those labels to align data during joins, groupby operations, and arithmetic between DataFrames.

```python
# Set a meaningful index
sales_data = sales_data.set_index("month")
print(sales_data.head())
#        revenue  target region
# month
# Jan      42300   40000   East
# Feb      38750   40000   East
# Mar      51200   45000   East

# Access a row by its index label
print(sales_data.loc["Mar"])
# revenue    51200
# target     45000
# region      East
# Name: Mar, dtype: object

# Reset to default integer index
sales_data = sales_data.reset_index()
```

For most of this book, we will work with the default integer index and use column names for selection. Setting a meaningful index becomes important for time series data (Section 4) and for merging datasets (Section 3).

#### How DataFrames Relate to What You Already Know

The connection to Section 1 is direct and worth making explicit:

```python
# A list of dictionaries from Section 1
records = [
    {"transaction_id": "TXN-1001", "region": "East",
     "product": "Laptop",  "quantity": 3, "unit_price": 1299.99},
    {"transaction_id": "TXN-1002", "region": "West",
     "product": "Monitor", "quantity": 5, "unit_price":  449.99},
    {"transaction_id": "TXN-1003", "region": "East",
     "product": "Laptop",  "quantity": 1, "unit_price": 1299.99},
]

# Convert directly to a DataFrame — same structure, better interface
df = pd.DataFrame(records)
print(df)
#   transaction_id region  product  quantity  unit_price
# 0       TXN-1001   East   Laptop         3     1299.99
# 1       TXN-1002   West  Monitor         5      449.99
# 2       TXN-1003   East   Laptop         1     1299.99
```

`pd.DataFrame(records)` takes your list of dictionaries and turns it into a DataFrame. The dictionary keys become column names; the values become column data. You already understand the underlying structure — Pandas just gives it a more powerful interface.

---

### 9.2 Loading and Inspecting Data

#### `pd.read_csv()` — What It Does Under the Hood

`pd.read_csv()` is the single most-used Pandas function in practice. Having implemented CSV loading manually in Chapter 6, you already understand what it does: open the file, read the header row, parse each subsequent row into a dictionary (or row object), convert types, and assemble the result into a DataFrame.

What `pd.read_csv()` adds beyond your Chapter 6 implementation:

- **Automatic type inference** — numeric columns are detected and converted automatically
- **Missing value detection** — common representations like `""`, `"NA"`, `"N/A"`, `"null"` are converted to `NaN`
- **Date parsing** — datetime columns can be parsed automatically
- **Chunked reading** — large files can be read in chunks to manage memory
- **Dozens of format options** — delimiters, quoting, encoding, skip rows, use only specific columns

```python
import pandas as pd

# Minimal call — sensible defaults handle most clean CSVs
df = pd.read_csv("data/sales_2024.csv")

# Full parameter control
df = pd.read_csv(
    "data/sales_2024.csv",
    sep=",",                          # Delimiter (default: comma)
    encoding="utf-8",                 # File encoding
    dtype={                           # Override inferred dtypes
        "transaction_id": str,
        "quantity":       int,
        "unit_price":     float,
    },
    parse_dates=["date"],             # Parse these columns as datetime
    na_values=["N/A", "missing","-"],# Treat these as NaN
    usecols=["transaction_id",        # Load only these columns
             "date", "region",
             "product", "quantity",
             "unit_price", "status"],
)
```

For tab-delimited files, use `sep="\t"`. For pipe-delimited files, use `sep="|"`. For any single character delimiter, the `sep` parameter handles it.

#### Systematic First Inspection

Every time you load a new dataset, run through this standard inspection sequence before doing any analysis. It takes less than a minute and catches the majority of data quality issues before they contaminate your work:

```python
# Using a realistic sales dataset
df = pd.read_csv("data/sales_2024.csv", parse_dates=["date"])

# ---- Step 1: Size and column names ----
print(f"Shape: {df.shape}")          # (rows, columns)
print(f"\nColumns:\n{df.columns.tolist()}")

# ---- Step 2: Data types ----
print(f"\nData types:\n{df.dtypes}")

# ---- Step 3: First and last rows ----
print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nLast 5 rows:")
print(df.tail())

# ---- Step 4: Summary statistics ----
print(f"\nNumeric summary:")
print(df.describe())

# ---- Step 5: Missing values ----
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_report = pd.DataFrame({
    "missing_count": missing,
    "missing_pct":   missing_pct
})
print(f"\nMissing values:")
print(missing_report[missing_report["missing_count"] > 0])

# ---- Step 6: Categorical value counts ----
for col in df.select_dtypes(include="object").columns:
    print(f"\n{col} — unique values: {df[col].nunique()}")
    print(df[col].value_counts().head(10))
```

Let us examine each method:

**`.shape`** returns a tuple `(rows, columns)` — the first thing you check to confirm the file loaded completely.

**`.dtypes`** shows the inferred data type for each column. The most common surprise: a numeric column inferred as `object` because it contains a non-numeric value somewhere (like `"N/A"` or `"$4,800.00"`).

**`.head(n)`** and **`.tail(n)`** show the first and last n rows (default 5). Use both — the last rows sometimes reveal trailing garbage that `head()` misses.

**`.info()`** is a compact alternative to `.dtypes` that also shows non-null counts per column:

```python
df.info()
# <class 'pandas.core.frame.DataFrame'>
# RangeIndex: 847 entries, 0 to 846
# Data columns (total 7 columns):
#  #   Column          Non-Null Count  Dtype
# ---  ------          --------------  -----
#  0   transaction_id  847 non-null    object
#  1   date            847 non-null    datetime64[ns]
#  2   region          847 non-null    object
#  3   product         843 non-null    object   ← 4 missing values
#  4   quantity        847 non-null    int64
#  5   unit_price      847 non-null    float64
#  6   status          847 non-null    object
```

**`.describe()`** computes summary statistics for all numeric columns: count, mean, std, min, 25th/50th/75th percentiles, and max. Pass `include="all"` to include categorical columns (adds count, unique, top, and freq):

```python
print(df.describe(include="all"))
```

**`.isnull().sum()`** counts missing values per column. The chained version `(df.isnull().sum() / len(df) * 100)` gives the percentage missing — more useful than the raw count for large datasets.

**`.value_counts()`** on a column returns the frequency of each unique value, sorted from most to least common. Essential for categorical columns to check for unexpected values, misspellings, and case inconsistencies:

```python
print(df["status"].value_counts())
# Complete     621
# Pending      142
# Cancelled     84
# dtype: int64

print(df["region"].value_counts(normalize=True).round(3))
# East     0.312
# West     0.284
# North    0.218
# South    0.186
# dtype: float64
```

`normalize=True` returns proportions instead of counts — useful for understanding the composition of categorical columns.

---

### 9.3 Selecting and Filtering Data

Pandas provides multiple selection mechanisms, each suited to a different task. Understanding when to use each one prevents a common source of confusion for new users.

#### Column Selection

```python
# Single column — returns a Series
revenue = df["revenue"]
print(type(revenue))     # <class 'pandas.core.series.Series'>

# Multiple columns — returns a DataFrame (note the double brackets)
subset = df[["region", "product", "revenue"]]
print(type(subset))      # <class 'pandas.core.frame.DataFrame'>
```

The double bracket is not a typo — `df["col"]` passes a string; `df[["col1", "col2"]]` passes a list of strings. One returns a Series, the other a DataFrame.

#### Row Selection by Position: `.iloc[]`

`.iloc[]` selects rows and columns by integer position — exactly like NumPy's positional indexing. The syntax is `df.iloc[row_selector, column_selector]`:

```python
# Single row by position — returns a Series
print(df.iloc[0])         # First row

# Multiple rows by position — returns a DataFrame
print(df.iloc[0:5])       # First 5 rows (same as .head())
print(df.iloc[-3:])       # Last 3 rows

# Rows and columns by position
print(df.iloc[0:5, 0:3])  # First 5 rows, first 3 columns

# Single element
print(df.iloc[0, 2])      # Row 0, column 2
```

#### Row Selection by Label: `.loc[]`

`.loc[]` selects by index label and column name. It is more readable than `.iloc[]` because it uses the actual names of what you are selecting:

```python
# With default integer index, .loc[] and .iloc[] behave similarly for rows
print(df.loc[0])          # Row with index label 0

# Selecting specific columns by name
print(df.loc[0:4, ["region", "revenue", "status"]])

# Selecting rows meeting a condition and specific columns
high_value = df.loc[df["revenue"] > 5000, ["transaction_id", "region", "revenue"]]
```

> **`.loc[]` vs `.iloc[]` — the rule:** Use `.loc[]` when you know the label (column name, index label). Use `.iloc[]` when you know the position (row 0, column 3). In practice, `.loc[]` is used far more frequently for column selection because column names are almost always more meaningful than positions.

#### Boolean Filtering

Boolean filtering is the Pandas equivalent of NumPy boolean indexing. A comparison expression on a DataFrame column produces a boolean Series, which is then used to select rows:

```python
# Step 1: Create a boolean mask
is_complete = df["status"] == "Complete"
print(is_complete.dtype)      # bool
print(is_complete.sum())      # Number of True values = complete transactions

# Step 2: Apply the mask to select rows
complete_df = df[is_complete]

# More commonly — both steps in one line
complete_df = df[df["status"] == "Complete"]

# Numeric conditions
high_value = df[df["revenue"] > 5000]
```

Combining multiple conditions requires parentheses around each condition and uses `&` (and), `|` (or), and `~` (not) — not Python's `and`/`or`/`not`:

```python
# High-value, complete transactions in the East region
filtered = df[
    (df["status"] == "Complete") &
    (df["revenue"] > 5000) &
    (df["region"] == "East")
]

# Either East or West region
coastal = df[df["region"].isin(["East", "West"])]

# Not cancelled
not_cancelled = df[df["status"] != "Cancelled"]
# Equivalent using ~ (bitwise NOT)
not_cancelled = df[~(df["status"] == "Cancelled")]

# String contains
has_laptop = df[df["product"].str.contains("Laptop", na=False)]
```

**`.isin()`** is especially useful for filtering on a list of acceptable values — the Pandas equivalent of a SQL `WHERE column IN (...)`:

```python
active_regions = ["East", "West", "North"]
active_df = df[df["region"].isin(active_regions)]
```

#### The `.query()` Method

`.query()` accepts a string expression that reads like plain English. It is an alternative to boolean filtering that many analysts find more readable for complex conditions:

```python
# Boolean filter — explicit but verbose
result = df[
    (df["status"] == "Complete") &
    (df["revenue"] > 5000) &
    (df["region"].isin(["East", "West"]))
]

# .query() — same result, more readable
result = df.query(
    "status == 'Complete' and revenue > 5000 and region in ['East', 'West']"
)

# Reference a Python variable inside .query() with @
threshold = 5000
result = df.query("revenue > @threshold and status == 'Complete'")
```

Both approaches produce identical results. Use whichever is clearer for the specific filter you are writing. Boolean filtering is more flexible for dynamic conditions; `.query()` is more readable for complex multi-condition filters.

---

### 9.4 Creating and Transforming Columns

#### Adding Computed Columns

Adding a new column to a DataFrame is a simple assignment. The expression on the right is evaluated vectorially across every row:

```python
# Compute revenue from quantity and unit price
df["revenue"] = df["quantity"] * df["unit_price"]

# Compute tax amount
TAX_RATE = 0.15
df["tax"]   = df["revenue"] * TAX_RATE
df["total"] = df["revenue"] + df["tax"]

# Boolean column
df["is_complete"] = df["status"] == "Complete"

# Conditional column using np.where(condition, value_if_true, value_if_false)
df["size_flag"] = np.where(df["revenue"] > 5000, "Large", "Small")

print(df[["revenue", "tax", "total", "is_complete", "size_flag"]].head())
```

> **Never use a loop to create a column.** The vectorized assignment is always faster, cleaner, and more readable. A loop that builds a column by appending to a list and assigning the result is the most common performance anti-pattern in Pandas code.

#### `.apply()` — Applying a Function Column-by-Column or Row-by-Row

`.apply()` applies a function to each element of a Series, or to each row or column of a DataFrame. It is the Pandas equivalent of the `map()` pattern from Chapter 5:

```python
# Apply a named function to a Series (column)
def classify_revenue(revenue):
    """Classify a transaction by revenue size."""
    if revenue >= 10000:
        return "Large"
    elif revenue >= 3000:
        return "Medium"
    else:
        return "Small"

df["revenue_class"] = df["revenue"].apply(classify_revenue)

# Apply a lambda — same result, inline
df["revenue_class"] = df["revenue"].apply(
    lambda x: "Large" if x >= 10000 else ("Medium" if x >= 3000 else "Small")
)
```

`.apply()` with `axis=1` passes each **row** as a Series to the function, enabling column-aware transformations:

```python
def build_label(row):
    """Build a descriptive transaction label from multiple columns."""
    return f"{row['region']} | {row['product']} | ${row['revenue']:,.0f}"

df["label"] = df.apply(build_label, axis=1)
print(df["label"].head(3))
# 0    East | Laptop | $3,900
# 1    West | Monitor | $2,250
# 2    East | Laptop | $1,300
```

> **Performance note:** `.apply()` is more flexible than vectorized operations but significantly slower, because it calls the Python function once per row rather than operating on the entire array at once. For transformations that can be expressed as vectorized operations (arithmetic, comparisons, `np.where()`), always prefer those. Reserve `.apply()` for logic that genuinely requires row-level access to multiple columns.

#### The `.str` Accessor — Vectorized String Operations

The `.str` accessor exposes string methods across an entire Series, returning a new Series with the result applied to every element. It is the vectorized equivalent of the string cleaning functions from Chapter 2:

```python
# The .str accessor makes every string method vectorized
df["region_clean"] = df["region"].str.strip().str.title()
df["product_lower"] = df["product"].str.lower()
df["status_upper"]  = df["status"].str.upper()

# String contains — returns a boolean Series
has_north = df["region"].str.contains("North", na=False)

# String replace
df["product_short"] = df["product"].str.replace("Laptop", "LT")

# Extract a substring — first word of the product name
df["product_family"] = df["product"].str.split(" ").str[0]

# String length
df["name_length"] = df["product"].str.len()

# Check prefix or suffix
df["is_sku"] = df["transaction_id"].str.startswith("SKU")
```

The `na=False` parameter in `.str.contains()` prevents errors when the column has missing values — without it, NaN values propagate as NaN instead of `False`.

#### `pd.cut()` and `pd.qcut()` — Binning Numeric Values

Binning converts a continuous numeric variable into ordered categories. This is essential for feature engineering (creating categorical features from numeric ones for models that require them) and for creating readable grouped analyses.

**`pd.cut()`** bins by value boundaries you specify:

```python
# Bin revenue into named tiers by fixed thresholds
df["revenue_tier"] = pd.cut(
    df["revenue"],
    bins=[0, 1000, 3000, 6000, float("inf")],
    labels=["Low", "Medium", "High", "Premium"],
    right=True    # Intervals are (left, right] — the right endpoint is included
)

print(df["revenue_tier"].value_counts().sort_index())
# Low        189
# Medium     312
# High       241
# Premium    105
```

**`pd.qcut()`** bins by quantiles — each bin contains approximately the same number of observations:

```python
# Bin into quartiles — each contains ~25% of transactions
df["revenue_quartile"] = pd.qcut(
    df["revenue"],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)

# Custom quantile boundaries
df["revenue_decile"] = pd.qcut(
    df["revenue"],
    q=10,
    labels=[f"D{i}" for i in range(1, 11)]
)
```

`pd.cut()` is for business-rule-driven thresholds (e.g., tier boundaries that mean something in the domain). `pd.qcut()` is for data-driven groupings when you want equal-sized groups regardless of the value boundaries.

---

### 9.5 Sorting and Ranking

#### Sorting with `.sort_values()`

```python
# Sort by a single column — ascending by default
df_sorted = df.sort_values("revenue")

# Sort descending
df_sorted = df.sort_values("revenue", ascending=False)

# Sort by multiple columns — region ascending, then revenue descending within each region
df_sorted = df.sort_values(
    ["region", "revenue"],
    ascending=[True, False]
)

print(df_sorted[["region", "product", "revenue"]].head(8))
```

`.sort_values()` returns a new DataFrame with rows in sorted order. The original DataFrame is unchanged unless you pass `inplace=True` (which modifies the original — generally discouraged because it makes code harder to reason about).

**`.sort_index()`** sorts by the row index rather than a column value — most useful after a `groupby()` or when the index contains meaningful labels like dates.

#### Ranking with `.rank()`

`.rank()` assigns a rank to each value in a Series. Unlike sorting, it keeps the DataFrame in its original order and adds the ranks as a new column:

```python
# Rank revenue — rank 1 is the smallest by default
df["revenue_rank"] = df["revenue"].rank()

# Rank descending — rank 1 is the largest
df["revenue_rank_desc"] = df["revenue"].rank(ascending=False)

# Rank within groups using .groupby().rank()
# Rank each transaction within its region (1 = highest revenue in that region)
df["rank_within_region"] = (
    df.groupby("region")["revenue"]
    .rank(ascending=False, method="dense")
)

print(df[["region", "product", "revenue",
          "rank_within_region"]].sort_values(["region", "rank_within_region"]).head(10))
```

The `method` parameter controls how ties are handled:

| Method | Behaviour for ties |
|---|---|
| `"average"` | Mean rank of tied items (default) |
| `"min"` | Lowest rank for all tied items |
| `"max"` | Highest rank for all tied items |
| `"dense"` | Like `"min"` but no gaps in ranks |
| `"first"` | Rank by order of appearance |

`"dense"` is the most intuitive for business rankings — tied items share the same rank and the next rank is consecutive.

---

### 9.6 Aggregation and GroupBy

GroupBy is the operation that separates casual Pandas users from fluent ones. It implements the **split-apply-combine** pattern: split the data into groups, apply a function to each group, and combine the results.

In Chapter 4, you built a dictionary accumulator to compute regional revenue totals — iterating over records, building up group totals row by row. GroupBy does the same thing in a single line, on millions of rows, using optimized compiled code.

#### Basic GroupBy and Aggregation

```python
# Total revenue by region
regional_revenue = df.groupby("region")["revenue"].sum()
print(regional_revenue)
# region
# East     248750.25
# North    118432.10
# South     89341.60
# West     182108.45
# Name: revenue, dtype: float64

# Multiple statistics for a single column
regional_stats = df.groupby("region")["revenue"].agg(
    ["count", "sum", "mean", "median", "std"]
)
print(regional_stats.round(2))
```

#### Named Aggregations with `.agg()`

Named aggregations let you compute multiple statistics in one call and assign meaningful names to each:

```python
regional_summary = df.groupby("region").agg(
    transaction_count = ("revenue",    "count"),
    total_revenue     = ("revenue",    "sum"),
    avg_revenue       = ("revenue",    "mean"),
    median_revenue    = ("revenue",    "median"),
    max_revenue       = ("revenue",    "max"),
    total_units       = ("quantity",   "sum"),
).round(2)

print(regional_summary)
#         transaction_count  total_revenue  avg_revenue  ...
# region
# East                  264      248750.25      941.48   ...
# North                 185      118432.10      640.17   ...
# South                 157       89341.60      569.06   ...
# West                  241      182108.45      755.64   ...
```

The syntax `column_name = ("source_column", "aggregation_function")` is called a **named aggregation**. It produces clean, readable output with column names you control.

You can also apply different aggregations to different columns in a single `.agg()` call:

```python
summary = df.groupby("region").agg({
    "revenue":  ["sum", "mean", "count"],
    "quantity": ["sum", "mean"],
    "status":   lambda x: (x == "Complete").sum()    # Custom: count completions
})
```

#### GroupBy on Multiple Columns

GroupBy works on any combination of columns:

```python
# Revenue by region AND product category
product_region = df.groupby(["region", "product"])["revenue"].agg(
    total_revenue = ("revenue", "sum"),
    avg_revenue   = ("revenue", "mean"),
    count         = ("revenue", "count"),
)

# This produces a MultiIndex — reset it to a flat DataFrame
product_region = product_region.reset_index()
print(product_region.head(8))
```

#### `.transform()` — Group-Level Values in the Original Shape

`.transform()` is like `.agg()`, but instead of producing a condensed summary, it returns a result with the same shape as the original DataFrame. Every row gets the aggregate value for its group.

This is essential for computing features like "this transaction's share of its region's total revenue" or "this month's deviation from the regional average":

```python
# Add region mean and total as columns on every row
df["region_total"]   = df.groupby("region")["revenue"].transform("sum")
df["region_mean"]    = df.groupby("region")["revenue"].transform("mean")
df["region_share"]   = df["revenue"] / df["region_total"] * 100
df["vs_region_mean"] = df["revenue"] - df["region_mean"]

print(df[["region", "revenue", "region_mean",
          "region_share", "vs_region_mean"]].head(6).round(2))
```

This pattern — enriching individual rows with group-level context — is one of the most common and powerful operations in feature engineering for machine learning, which we will use extensively in Section 5.

#### Pivot Tables with `.pivot_table()`

A pivot table is a cross-tabulated summary that shows one variable broken down by two others. It is the Pandas equivalent of Excel's PivotTable feature:

```python
# Total revenue: rows = region, columns = product
pivot = df.pivot_table(
    values="revenue",
    index="region",
    columns="product",
    aggfunc="sum",
    fill_value=0       # Replace NaN (no transactions) with 0
).round(0)

print(pivot)
# product  Desk  Keyboard   Laptop  Monitor
# region
# East     4200     18450  121230    52890
# North    3600     12340   58210    19840
# South    2800      9120   42100    15430
# West     5100     15780   89340    38210

# Add margins (row and column totals)
pivot_with_totals = df.pivot_table(
    values="revenue",
    index="region",
    columns="product",
    aggfunc="sum",
    fill_value=0,
    margins=True,       # Add "All" row and column
    margins_name="Total"
).round(0)
```

`.pivot_table()` is one of the most report-ready outputs Pandas produces. A DataFrame formatted this way can be saved directly to Excel with `df.to_excel()` and opened immediately as a formatted report.

---

### Putting It All Together: A Complete Pandas Analysis

Here is a realistic end-to-end analysis using everything in this chapter — from loading to a formatted summary. This is the kind of workflow you will repeat constantly in Sections 3 through 5.

```python
import pandas as pd
import numpy as np

# ---- 1. Load and inspect ----
df = pd.read_csv("data/sales_2024.csv",
                 parse_dates=["date"],
                 encoding="utf-8")

print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

# ---- 2. Clean and enrich ----
df["region"]  = df["region"].str.strip().str.title()
df["product"] = df["product"].str.strip().str.title()
df["status"]  = df["status"].str.strip().str.title()
df["revenue"] = df["quantity"] * df["unit_price"]

df["revenue_tier"] = pd.cut(
    df["revenue"],
    bins=[0, 1000, 3000, 6000, float("inf")],
    labels=["Low", "Medium", "High", "Premium"]
)

# ---- 3. Filter to complete transactions ----
complete = df[df["status"] == "Complete"].copy()
print(f"\nComplete transactions: {len(complete):,} "
      f"({len(complete)/len(df)*100:.1f}% of total)")

# ---- 4. Regional summary ----
regional = complete.groupby("region").agg(
    transactions  = ("revenue", "count"),
    total_revenue = ("revenue", "sum"),
    avg_revenue   = ("revenue", "mean"),
    median_rev    = ("revenue", "median"),
).round(2).sort_values("total_revenue", ascending=False)

regional["share_pct"] = (
    regional["total_revenue"] / regional["total_revenue"].sum() * 100
).round(1)

# ---- 5. Product summary ----
product = complete.groupby("product").agg(
    units_sold    = ("quantity", "sum"),
    total_revenue = ("revenue",  "sum"),
    avg_price     = ("unit_price","mean"),
).round(2).sort_values("total_revenue", ascending=False)

# ---- 6. Print report ----
print(f"\n{'='*65}")
print(f"  SALES PERFORMANCE REPORT — Complete Transactions")
print(f"{'='*65}")
print(f"\n{'REGIONAL BREAKDOWN':}")
print(f"{'Region':<10} {'Txns':>6} {'Total Rev':>14} "
      f"{'Avg Rev':>10} {'Share':>7}")
print("-" * 52)
for region, row in regional.iterrows():
    print(f"{region:<10} {row['transactions']:>6,.0f} "
          f"${row['total_revenue']:>12,.2f} "
          f"${row['avg_revenue']:>8,.2f} "
          f"{row['share_pct']:>6.1f}%")

print(f"\n{'PRODUCT BREAKDOWN':}")
print(f"{'Product':<12} {'Units':>8} {'Total Rev':>14} {'Avg Price':>11}")
print("-" * 48)
for product_name, row in product.iterrows():
    print(f"{product_name:<12} {row['units_sold']:>8,.0f} "
          f"${row['total_revenue']:>12,.2f} "
          f"${row['avg_price']:>9,.2f}")

print(f"\n{'='*65}")
grand_total = complete["revenue"].sum()
print(f"Grand total revenue: ${grand_total:>10,.2f}")
print(f"{'='*65}")
```

In fewer than 60 lines of Pandas code — including loading, cleaning, enriching, filtering, aggregating, and reporting — you have replicated what took nearly 100 lines of raw Python in Chapter 4's pipeline. More importantly, every line says exactly what it does. This is what mature, readable data analysis code looks like.

---

### Chapter Summary

In this chapter, you have built fluency with Pandas — the primary tool for tabular data analysis in Python:

- **The Pandas data model** has three components: the **Series** (labeled 1D array), the **DataFrame** (labeled 2D table), and the **Index** (row labels that enable alignment). DataFrames are built on top of NumPy arrays with a richer, label-aware interface.
- **Loading data** with `pd.read_csv()` replaces the manual CSV handling from Chapter 6. Key parameters — `sep`, `encoding`, `parse_dates`, `na_values`, `usecols`, `dtype` — give you fine-grained control over how the file is interpreted.
- **First inspection** follows a fixed sequence: shape, dtypes, head/tail, describe, missing values, value counts. Run this every time you load a new dataset.
- **Selection** uses bracket notation for columns, `.loc[]` for label-based selection, and `.iloc[]` for position-based selection. Boolean filtering — `df[df["col"] > value]` — is the Pandas translation of NumPy boolean indexing.
- **Column creation** uses vectorized assignment. `.apply()` handles row-level logic that cannot be expressed vectorially. The `.str` accessor makes string cleaning vectorized and readable.
- **Sorting** uses `.sort_values()`. **Ranking** uses `.rank()` with GroupBy for within-group rankings.
- **Aggregation** with `.groupby()` and `.agg()` implements split-apply-combine in one line. `.transform()` returns group-level aggregates in the original DataFrame shape — essential for feature engineering. `.pivot_table()` produces cross-tabulated summaries.

---

### Key Terms

**Series** — A one-dimensional labeled array. The fundamental column object in Pandas.

**DataFrame** — A two-dimensional labeled table. The primary data structure for the rest of this book.

**Index** — The row labels of a Pandas DataFrame or Series. Enables label-based alignment during operations.

**`pd.read_csv()`** — Pandas' function for loading CSV (and other delimited) files into a DataFrame.

**`.head()` / `.tail()`** — Methods that return the first or last n rows of a DataFrame (default: 5).

**`.info()`** — Prints a concise summary of a DataFrame including column names, non-null counts, and dtypes.

**`.describe()`** — Computes summary statistics for numeric columns (and optionally categorical columns).

**`.isnull()`** — Returns a boolean DataFrame/Series indicating missing values. `.isnull().sum()` counts them per column.

**`.value_counts()`** — Returns the frequency of each unique value in a Series, sorted descending.

**`.loc[]`** — Label-based row and column selection.

**`.iloc[]`** — Position-based (integer) row and column selection.

**`.isin()`** — Returns a boolean Series indicating whether each value is in a provided list.

**`.apply()`** — Applies a function to each element of a Series, or to each row/column of a DataFrame.

**`.str` accessor** — Provides vectorized string methods on a Series of dtype `object`.

**`pd.cut()`** — Bins a numeric column into categories based on value boundaries you specify.

**`pd.qcut()`** — Bins a numeric column into quantile-based categories of approximately equal size.

**`.sort_values()`** — Returns a DataFrame sorted by one or more columns.

**`.rank()`** — Assigns a rank to each value in a Series.

**`.groupby()`** — Groups a DataFrame by one or more columns for aggregation.

**`.agg()`** — Applies one or more aggregation functions to grouped data.

**`.transform()`** — Applies an aggregation function to groups and returns the result with the same shape as the original DataFrame.

**`.pivot_table()`** — Creates a cross-tabulated summary with one variable as rows and another as columns.

**Split-apply-combine** — The conceptual pattern underlying GroupBy: split data into groups, apply a function to each group, combine the results.

---

### Review Questions

1. What is the difference between `df["revenue"]` and `df[["revenue"]]`? What type does each return, and why does it matter?
2. Explain the difference between `.loc[]` and `.iloc[]`. Write one example where you would use each.
3. A column that should contain numeric revenue values has been inferred as `dtype=object` by `pd.read_csv()`. What is the most likely cause, and how would you diagnose and fix it?
4. What is the difference between `.groupby().agg()` and `.groupby().transform()`? Describe a scenario where you would use each.
5. You need to add a column to a DataFrame that contains the average revenue for each row's region. Write the Pandas code using `.transform()`.
6. When would you use `pd.cut()` instead of `pd.qcut()`? Give an example from a business analytics context where each is the right choice.

---

### Exercises

**Exercise 9.1 — First Inspection**

Load any moderately sized CSV dataset (your instructor may provide one, or use a public dataset such as the Titanic or Iris datasets). Run the full systematic first inspection sequence from section 9.2. Write a Markdown cell beneath each inspection step with three observations about what you found. Conclude with a brief Markdown summary identifying: (a) any columns with missing values, (b) any columns where the inferred dtype is likely wrong, and (c) any categorical columns with unexpected values.

**Exercise 9.2 — Selection and Filtering**

Using a sales DataFrame (provided or created from the examples in this chapter):

1. Select only the `region`, `product`, and `revenue` columns
2. Select rows 10 through 20 using `.iloc[]`
3. Filter to transactions where revenue > $3,000 AND status is "Complete"
4. Filter to transactions from the "East" or "North" region using `.isin()`
5. Filter to transactions where the product name contains "Laptop" using `.str.contains()`
6. Combine: East or North region, Complete status, revenue between $1,000 and $8,000

Print the count of rows for each filter.

**Exercise 9.3 — Column Creation and Transformation**

Starting from a clean sales DataFrame:

1. Add a `revenue` column (`quantity × unit_price`)
2. Add a `tax` column (15% of revenue)
3. Add a `total` column (revenue + tax)
4. Add a `margin_pct` column: assume cost = 60% of unit_price, compute `(unit_price - cost) / unit_price * 100`
5. Clean the `region` column: strip whitespace and apply title case
6. Add a `revenue_tier` column using `pd.cut()` with thresholds that make sense for your data
7. Add a `rank_overall` column: rank all transactions by revenue descending
8. Add a `rank_in_region` column: rank transactions within each region by revenue descending

**Exercise 9.4 — GroupBy and Aggregation**

Using a sales DataFrame, produce the following aggregated summaries:

1. Total revenue, transaction count, and average revenue by region
2. Total units sold and total revenue by product
3. Total revenue by region AND product (multi-level groupby)
4. For each region: count of Complete, Pending, and Cancelled transactions (hint: use groupby on two columns, or use `pd.crosstab()`)
5. A pivot table: rows = region, columns = product, values = total revenue, with row and column totals

**Exercise 9.5 — `.transform()` in Action**

Using a sales DataFrame:

1. Add a `region_total` column: the total revenue for each row's region
2. Add a `region_avg` column: the average revenue for each row's region
3. Add a `pct_of_region` column: this transaction's revenue as a percentage of its region total
4. Add a `vs_region_avg` column: this transaction's revenue minus the region average (positive = above, negative = below)
5. Filter to transactions that are more than one standard deviation above their region's mean revenue (use `.transform("std")`)

---

### Challenge Problem

**Exercise 9.6 — A Complete Analytical Report**

You are a data analyst preparing a quarterly sales review for senior leadership. Using a sales dataset (provided or constructed), build a complete analytical report in a Jupyter Notebook that:

1. **Loads and validates** the dataset with the full inspection sequence. Documents any data quality issues found.
2. **Cleans and enriches** the data: standardizes string fields, computes derived columns (revenue, margin, tier), handles missing values with a documented decision for each.
3. **Produces five analytical findings**, each with:
   - A GroupBy aggregation or pivot table computation
   - A formatted print output using f-strings
   - A two-sentence Markdown interpretation of what the numbers mean
4. **Ranks** the top 5 transactions overall and the top 3 transactions within each region.
5. **Closes with a Conclusions section** in Markdown: five numbered findings written for a non-technical audience, stated as plain-language business insights (not "the mean revenue was $X" but "the East region generated 35% more revenue per transaction than the next-best region").

The notebook must pass the professional checklist from Chapter 7: restart and run clean from top to bottom, no debug prints, all functions documented, all thresholds in the configuration section.

*This exercise is the Pandas-layer version of the Section 1 Capstone Exercise — the same pipeline, but now in ten lines of Pandas where it took sixty lines of raw Python. That contrast is the point.*

---

> **Looking Ahead:** Chapter 10 puts Pandas to work for its primary analytical purpose: understanding your data before you model it. Descriptive statistics — measures of central tendency, spread, shape, and distribution — are both the first step of every analysis and a critical input to every modeling decision. You now have the tools to compute them. Chapter 10 teaches you to interpret them.

---

*Chapter 9 of 14 — Section 2: Statistics with Python*
*Next: Chapter 10 — Descriptive Statistics: Understanding Your Data*
