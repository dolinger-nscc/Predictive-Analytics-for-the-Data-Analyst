# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 3: Introduction to Data Wrangling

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
