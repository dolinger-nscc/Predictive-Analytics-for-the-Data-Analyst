# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 3: Introduction to Data Wrangling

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
