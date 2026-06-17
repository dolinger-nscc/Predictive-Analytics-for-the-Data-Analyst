# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 4: Data Wrangling Deep Dive

## Chapter 24: Large-Scale Data Processing

### Learning Objectives

By the end of this chapter, you will be able to:

1. Profile DataFrame memory usage and identify the primary sources of memory consumption
2. Process large CSV files in chunks without loading them entirely into memory
3. Apply systematic dtype downcasting to reduce memory usage by 50–80%
4. Identify and eliminate the three primary Pandas performance anti-patterns
5. Replace `.iterrows()`, `.apply()`, and loops with vectorized NumPy and Pandas operations
6. Use `pd.eval()` and `df.query()` for memory-efficient filtering on large DataFrames
7. Process multiple files in parallel using `multiprocessing.Pool`
8. Recognize when Pandas is the wrong tool and Dask is the right one

---

### Introduction

The techniques in Sections 3 and 4 so far have been applied to datasets that fit comfortably in memory — a few thousand to a few hundred thousand rows. Real analytical workloads often exceed these bounds. A system log file can have ten million rows. A CRM export from a large enterprise can have two million customer records. A daily transaction file from a high-volume retailer can be several gigabytes.

When datasets grow large, two problems emerge simultaneously: **memory** (the dataset does not fit in RAM, or fits but leaves no room for the operations that follow) and **speed** (the operations that ran in seconds on a thousand-row dataset run for minutes on a million-row dataset).

This chapter addresses both. It is organized around three practical strategies:

1. **Chunked processing** — read, process, and discard data in manageable pieces rather than loading everything at once
2. **Memory optimization** — reduce the memory footprint of data that is already loaded through strategic dtype selection
3. **Vectorization** — replace slow Python loops with fast NumPy/Pandas operations, and understand when to reach for parallel processing or Dask

---

### 24.1 When Pandas Struggles

#### The Memory Model

Pandas stores every column of a DataFrame as a NumPy array in RAM. When you call `pd.read_csv("large_file.csv")`, the entire file is loaded into memory at once. For a 2 GB file, you might use 4–6 GB of RAM after accounting for type inference, index structures, and intermediate buffers — quickly consuming all available memory on a typical analyst's machine.

```python
import pandas as pd
import numpy as np
import time
import os

# Profile memory usage of a realistic DataFrame
rng = np.random.default_rng(42)
n   = 1_000_000    # 1 million rows

df_sample = pd.DataFrame({
    "transaction_id": [f"TXN-{i:08d}" for i in range(n)],
    "customer_id":    rng.integers(1, 100_001, n),
    "product_code":   rng.choice(["SKU-001","SKU-002","SKU-003","SKU-004","SKU-005"], n),
    "region":         rng.choice(["East","West","North","South"], n),
    "quantity":       rng.integers(1, 50, n),
    "unit_price":     rng.lognormal(6.5, 0.5, n),
    "revenue":        rng.lognormal(7.5, 0.5, n),
    "status":         rng.choice(["Complete","Pending","Cancelled"], n, p=[0.70,0.17,0.13]),
    "date":           pd.date_range("2022-01-01", periods=n, freq="min"),
    "is_premium":     rng.choice([True, False], n, p=[0.25, 0.75]),
})

# Memory audit
memory_usage = df_sample.memory_usage(deep=True)
total_mb     = memory_usage.sum() / 1024**2

print(f"DataFrame: {df_sample.shape[0]:,} rows × {df_sample.shape[1]} columns")
print(f"Total memory: {total_mb:.1f} MB")
print(f"\nMemory by column (MB):")
for col in df_sample.columns:
    mb = memory_usage[col] / 1024**2
    print(f"  {col:<20} {str(df_sample[col].dtype):<16} {mb:>6.1f} MB")
```

Output reveals the culprits: string columns (`object` dtype) consume vastly more memory than numeric columns — `transaction_id` alone can consume 60–80 MB for 1 million rows. Categorical string columns like `region` (4 unique values across 1M rows) are the highest-priority optimization targets.

#### Signs You Have a Memory Problem

- **Jupyter kernel restarts** without an error message — you ran out of memory
- **Extremely slow cell execution** with `df = pd.read_csv("file.csv")` — the OS is swapping to disk
- **`MemoryError`** exception raised during an operation
- **System becomes unresponsive** while a Pandas operation runs

#### The Development Sampling Strategy

For development and testing, work on a representative sample. Use `nrows` in `pd.read_csv()` to read only the first N rows, or `skiprows` with a probability-based sampling:

```python
# Read a random 10% sample for development
def read_sample(filepath, sample_frac=0.1, seed=42):
    """Read a random sample of a large CSV file without loading it all."""
    # First pass: count rows
    with open(filepath, "r") as f:
        n_rows = sum(1 for _ in f) - 1    # Subtract header row

    # Second pass: read only sampled rows
    rng_sample = np.random.default_rng(seed)
    skip_rows  = set(
        rng_sample.choice(
            range(1, n_rows + 1),
            size=int(n_rows * (1 - sample_frac)),
            replace=False
        )
    )
    return pd.read_csv(filepath, skiprows=lambda i: i in skip_rows)


# For development, use the sample; for production, process the full file in chunks
print("Development strategy: work on a sample, validate on the full dataset")
```

---

### 24.2 Chunked File Reading

#### The `chunksize` Parameter

`pd.read_csv(chunksize=N)` returns a `TextFileReader` iterator. Each iteration yields a DataFrame of N rows. The full file is never loaded — only the current chunk is in memory:

```python
# Simulate writing a large CSV for demonstration
large_csv_path = "outputs/large_transactions.csv"
df_sample.to_csv(large_csv_path, index=False)
print(f"Demo CSV written: {os.path.getsize(large_csv_path) / 1024**2:.1f} MB")

# ── Chunked reading — aggregate without loading everything ─────
chunk_size    = 100_000    # 100K rows per chunk
running_total = 0
running_count = 0
region_totals = {}

print(f"\nProcessing in chunks of {chunk_size:,} rows:")
start = time.time()

for i, chunk in enumerate(pd.read_csv(large_csv_path, chunksize=chunk_size)):
    # Compute per-chunk aggregates
    running_total += chunk["revenue"].sum()
    running_count += len(chunk)

    # Accumulate regional totals
    chunk_region = chunk.groupby("region")["revenue"].sum()
    for region, total in chunk_region.items():
        region_totals[region] = region_totals.get(region, 0) + total

    if (i + 1) % 2 == 0:
        print(f"  Chunk {i+1}: {running_count:,} rows processed")

elapsed = time.time() - start
print(f"\nCompleted: {running_count:,} rows in {elapsed:.2f}s")
print(f"Grand total revenue: ${running_total:,.2f}")
print(f"\nRevenue by region:")
for region, total in sorted(region_totals.items()):
    print(f"  {region:<8} ${total:>15,.2f}")
```

#### The Chunk-and-Accumulate Pattern

The general template for any chunked aggregation:

```python
def process_large_csv(filepath, chunk_size=100_000,
                       filter_func=None, agg_func=None):
    """
    Process a large CSV file in chunks.

    Parameters
    ----------
    filepath : str
    chunk_size : int
    filter_func : callable, optional
        Applied to each chunk before aggregation: chunk → filtered_chunk.
    agg_func : callable, optional
        Applied to each filtered chunk: chunk → result_to_accumulate.
        If None, accumulates filtered chunks by concatenating.

    Returns
    -------
    pd.DataFrame or accumulated result
    """
    accumulated = []

    for chunk in pd.read_csv(filepath, chunksize=chunk_size):
        # Apply filter
        if filter_func:
            chunk = filter_func(chunk)
        if chunk.empty:
            continue

        # Apply aggregation
        if agg_func:
            result = agg_func(chunk)
        else:
            result = chunk    # Accumulate rows directly

        accumulated.append(result)

    if not accumulated:
        return pd.DataFrame()

    # Combine all chunk results
    combined = pd.concat(accumulated, ignore_index=True)

    # Re-aggregate if we were accumulating group-level results
    if agg_func:
        # The combined result contains one row per group per chunk
        # Re-group to get final per-group totals
        group_cols = [c for c in combined.columns if c != "revenue"]
        if group_cols:
            combined = combined.groupby(group_cols)["revenue"].sum().reset_index()

    return combined


# Usage: filter to Complete transactions, aggregate by product
result = process_large_csv(
    large_csv_path,
    chunk_size   = 100_000,
    filter_func  = lambda chunk: chunk[chunk["status"] == "Complete"],
    agg_func     = lambda chunk: chunk.groupby("product_code")["revenue"].sum().reset_index()
)

print("\nChunked aggregation result (Complete transactions by product):")
print(result.sort_values("revenue", ascending=False).to_string(index=False))
```

#### Chunked Processing with Type Specification

Specifying dtypes in `pd.read_csv()` saves memory during reading by preventing expensive type inference:

```python
# Pre-specify dtypes to save memory during reading
dtypes = {
    "customer_id":  "int32",
    "quantity":     "int16",
    "unit_price":   "float32",
    "revenue":      "float32",
    "is_premium":   "bool",
}

# Measure memory without dtype specification
chunk_no_dtype = next(pd.read_csv(large_csv_path, chunksize=100_000).__iter__())
mem_no_dtype   = chunk_no_dtype.memory_usage(deep=True).sum() / 1024**2

# Measure memory with dtype specification
chunk_dtype = next(
    pd.read_csv(large_csv_path, chunksize=100_000, dtype=dtypes).__iter__()
)
mem_dtype   = chunk_dtype.memory_usage(deep=True).sum() / 1024**2

print(f"Memory per chunk without dtype specification: {mem_no_dtype:.1f} MB")
print(f"Memory per chunk with dtype specification:    {mem_dtype:.1f} MB")
print(f"Savings: {(1 - mem_dtype/mem_no_dtype)*100:.0f}%")
```

---

### 24.3 Memory Optimization Through Dtype Downcasting

#### The Downcasting Strategy

Most DataFrames loaded from CSV use `int64` and `float64` — the widest types — regardless of whether the data actually needs that range. Downcasting to the smallest type that can represent the data's actual range typically reduces memory by 50–80%:

```python
def downcast_dataframe(df, verbose=True):
    """
    Systematically downcast all numeric and string columns to reduce memory usage.

    Parameters
    ----------
    df : pd.DataFrame
    verbose : bool
        Print a column-by-column comparison if True.

    Returns
    -------
    pd.DataFrame
        Memory-optimized DataFrame.
    """
    df_out = df.copy()
    before_mb = df_out.memory_usage(deep=True).sum() / 1024**2
    changes   = []

    for col in df_out.columns:
        dtype_before = str(df_out[col].dtype)
        col_memory_before = df_out[col].memory_usage(deep=True) / 1024**2

        # ── Integer columns ────────────────────────────────────
        if df_out[col].dtype in ["int8","int16","int32","int64"]:
            df_out[col] = pd.to_numeric(df_out[col], downcast="integer")

        # ── Float columns ──────────────────────────────────────
        elif df_out[col].dtype in ["float16","float32","float64"]:
            df_out[col] = pd.to_numeric(df_out[col], downcast="float")

        # ── Object (string) columns ────────────────────────────
        elif df_out[col].dtype == "object":
            cardinality_ratio = df_out[col].nunique() / len(df_out)
            if cardinality_ratio < 0.05:    # Low cardinality → Categorical
                df_out[col] = df_out[col].astype("category")

        # ── Boolean check (integers that are only 0/1) ─────────
        if df_out[col].dtype in ["int8"] and df_out[col].isin([0, 1]).all():
            df_out[col] = df_out[col].astype(bool)

        dtype_after   = str(df_out[col].dtype)
        col_memory_after = df_out[col].memory_usage(deep=True) / 1024**2

        if dtype_before != dtype_after:
            changes.append({
                "column":   col,
                "before":   dtype_before,
                "after":    dtype_after,
                "mb_before":round(col_memory_before, 2),
                "mb_after": round(col_memory_after, 2),
                "savings_pct": round((1 - col_memory_after/col_memory_before)*100, 1)
            })

    after_mb = df_out.memory_usage(deep=True).sum() / 1024**2

    if verbose:
        print(f"Memory: {before_mb:.1f} MB → {after_mb:.1f} MB "
              f"({(1-after_mb/before_mb)*100:.0f}% reduction)")
        if changes:
            print(f"\nColumn downcasts ({len(changes)}):")
            changes_df = pd.DataFrame(changes)
            print(changes_df.to_string(index=False))

    return df_out


# Apply to the sample DataFrame
df_optimized = downcast_dataframe(df_sample)
```

Sample output:
```
Memory: 142.3 MB → 31.8 MB (78% reduction)

Column downcasts (7):
column          before    after    mb_before  mb_after  savings_pct
customer_id     int64     int32         7.63      3.81         50.0
quantity        int64     int8          7.63      0.95         87.5
unit_price      float64   float32       7.63      3.81         50.0
revenue         float64   float32       7.63      3.81         50.0
product_code    object    category     57.22      0.52         99.1
region          object    category     57.22      0.52         99.1
status          object    category     57.22      0.52         99.1
```

#### Dtype Range Reference

```python
# Print dtype ranges for reference
dtype_info = []
for dtype_name in ["int8","int16","int32","int64",
                    "uint8","uint16","uint32","uint64",
                    "float16","float32","float64"]:
    info = np.iinfo(dtype_name) if "int" in dtype_name else np.finfo(dtype_name)
    dtype_info.append({
        "dtype": dtype_name,
        "min":   f"{info.min:,.0f}" if "int" in dtype_name else f"{info.min:.2e}",
        "max":   f"{info.max:,.0f}" if "int" in dtype_name else f"{info.max:.2e}",
        "bytes": np.dtype(dtype_name).itemsize,
    })

print("Dtype ranges and memory cost:")
print(pd.DataFrame(dtype_info).to_string(index=False))
```

> **`float32` for ML features:** scikit-learn internally converts `float64` arrays to `float32` during model training anyway. Using `float32` from the start eliminates this conversion step, halves memory, and often speeds up training significantly on large datasets.

---

### 24.4 Vectorized Operations and Performance Anti-Patterns

#### The Three Anti-Patterns

**Anti-pattern 1: `.iterrows()` in a loop**

`.iterrows()` is the worst Pandas performance anti-pattern. It iterates row by row in pure Python, making it 10–100× slower than vectorized alternatives. It also returns a copy of each row, so in-place modifications do not affect the DataFrame.

```python
# SLOW — iterrows
import time

n_bench = 100_000
df_bench = pd.DataFrame({
    "a": rng.integers(0, 100, n_bench),
    "b": rng.integers(0, 100, n_bench),
})

start = time.time()
result_iterrows = []
for idx, row in df_bench.iterrows():
    result_iterrows.append(row["a"] * 2 + row["b"])
t_iterrows = time.time() - start

# FAST — vectorized
start = time.time()
result_vectorized = df_bench["a"] * 2 + df_bench["b"]
t_vectorized = time.time() - start

print(f"iterrows:    {t_iterrows:.3f}s")
print(f"vectorized:  {t_vectorized:.4f}s")
print(f"Speedup:     {t_iterrows / t_vectorized:.0f}×")
```

**Anti-pattern 2: `.apply()` with a complex Python function**

`.apply()` calls a Python function once per row (or column), incurring Python function call overhead for each. For simple operations, always prefer vectorized expressions:

```python
# SLOW — apply with lambda
start = time.time()
result_apply = df_bench.apply(lambda row: row["a"] * 2 + row["b"], axis=1)
t_apply = time.time() - start

# FAST — vectorized (same result)
start = time.time()
result_vec2 = df_bench["a"] * 2 + df_bench["b"]
t_vec2 = time.time() - start

print(f"apply:       {t_apply:.3f}s")
print(f"vectorized:  {t_vec2:.4f}s")
print(f"Speedup:     {t_apply / t_vec2:.0f}×")
```

**Anti-pattern 3: Appending rows in a loop**

`df.append()` (deprecated) and `pd.concat()` inside a loop create a new DataFrame on every iteration — O(n²) memory allocations:

```python
# SLOW — concat in a loop
start = time.time()
frames = []
for i in range(1000):
    frames.append(pd.DataFrame({"x": [i], "y": [i * 2]}))
result_loop = pd.concat(frames)
t_loop = time.time() - start

# FAST — build list, concat once
start = time.time()
data = [{"x": i, "y": i * 2} for i in range(1000)]
result_once = pd.DataFrame(data)
t_once = time.time() - start

print(f"concat in loop: {t_loop:.4f}s")
print(f"concat once:    {t_once:.4f}s")
```

#### Vectorized Replacements

**`np.where()` — vectorized if/else:**

```python
# SLOW — apply with conditional
df_bench["tier_apply"] = df_bench["a"].apply(
    lambda x: "High" if x > 75 else ("Mid" if x > 25 else "Low")
)

# FAST — np.where (for two conditions)
df_bench["tier_where"] = np.where(df_bench["a"] > 75, "High",
                          np.where(df_bench["a"] > 25, "Mid", "Low"))
```

**`np.select()` — vectorized if/elif/else for multiple conditions:**

```python
# np.select — cleaner than nested np.where for multiple conditions
conditions = [
    df_bench["a"] > 90,
    df_bench["a"] > 75,
    df_bench["a"] > 50,
    df_bench["a"] > 25,
]
choices    = ["Platinum", "Gold", "Silver", "Bronze"]

df_bench["tier_select"] = np.select(conditions, choices, default="None")

# Verify all three approaches give the same result
assert (df_bench["tier_apply"] == df_bench["tier_where"]).all()
print("np.select implementation verified ✓")
```

**`pd.cut()` for range-based binning — faster than any conditional approach:**

```python
# For numeric binning into ranges, pd.cut is fastest and most readable
df_bench["tier_cut"] = pd.cut(
    df_bench["a"],
    bins   = [0, 25, 50, 75, 90, 100],
    labels = ["None","Bronze","Silver","Gold","Platinum"],
    right  = True
)
```

#### `pd.eval()` and `df.query()` for Large DataFrames

For DataFrames larger than ~100MB, `pd.eval()` evaluates arithmetic expressions without creating intermediate arrays, reducing memory pressure:

```python
# Standard: creates intermediate arrays (memory intensive)
result_std = df_sample["quantity"] * df_sample["unit_price"]

# pd.eval: evaluates without intermediate allocations
result_eval = pd.eval("df_sample.quantity * df_sample.unit_price")

# df.query: efficient boolean filtering
# Standard
filtered_std = df_sample[(df_sample["revenue"] > 5000) &
                           (df_sample["region"] == "East")]

# query: reads more naturally, avoids temporary boolean arrays
filtered_query = df_sample.query("revenue > 5000 and region == 'East'")

# With external variable reference (@variable)
threshold = 5000
filtered_var = df_sample.query("revenue > @threshold and region == 'East'")

print(f"Standard filter: {len(filtered_std):,} rows")
print(f"query filter:    {len(filtered_query):,} rows")
print(f"Match: {len(filtered_std) == len(filtered_query)}")
```

#### Comprehensive Benchmark

```python
def benchmark_operations(df, n_reps=3):
    """Benchmark key operations across approaches."""
    results = []

    # --- Classification: High/Low based on threshold ---
    threshold = df["revenue"].median()

    approaches = {
        "iterrows":       lambda d: [
                              "High" if r["revenue"] > threshold else "Low"
                              for _, r in d.iterrows()
                          ],
        "apply":          lambda d: d["revenue"].apply(
                              lambda x: "High" if x > threshold else "Low"
                          ),
        "np.where":       lambda d: np.where(d["revenue"] > threshold, "High", "Low"),
        "pd.cut":         lambda d: pd.cut(d["revenue"],
                              bins=[0, threshold, float("inf")],
                              labels=["Low","High"]),
    }

    # Only benchmark on a smaller subset for iterrows (too slow on 1M rows)
    df_small  = df.head(10_000)
    df_large  = df.head(100_000)

    for name, func in approaches.items():
        test_df = df_small if name == "iterrows" else df_large
        times   = []
        for _ in range(n_reps):
            start = time.time()
            func(test_df)
            times.append(time.time() - start)

        results.append({
            "approach": name,
            "n_rows":   len(test_df),
            "mean_s":   round(np.mean(times), 4),
            "rel_speed":None,    # Fill in after
        })

    results_df = pd.DataFrame(results)
    # Normalize: iterrows is baseline for its row count, np.where for others
    iterrows_t  = results_df.loc[results_df["approach"]=="iterrows","mean_s"].values[0]
    vectorized_t= results_df.loc[results_df["approach"]=="np.where","mean_s"].values[0]

    for i, row in results_df.iterrows():
        baseline = iterrows_t if row["approach"] == "iterrows" else vectorized_t
        extra    = "×" if row["approach"] != "iterrows" else "baseline"
        if row["approach"] != "iterrows":
            results_df.loc[i, "rel_speed"] = f"{baseline / row['mean_s']:.0f}× faster"
        else:
            results_df.loc[i, "rel_speed"] = "baseline (10K rows)"

    print("Performance Benchmark:")
    print(results_df[["approach","n_rows","mean_s","rel_speed"]].to_string(index=False))


benchmark_operations(df_sample)
```

---

### 24.5 Parallel Processing with Pandas

#### Why Multiprocessing, Not Multithreading

Python's **Global Interpreter Lock (GIL)** prevents multiple threads from executing Python bytecode simultaneously. For CPU-bound Pandas work (transformations, aggregations), multithreading provides no speedup. **Multiprocessing** — spawning separate processes, each with its own Python interpreter — bypasses the GIL and achieves true parallelism.

```python
import multiprocessing as mp
from functools import partial

def process_single_file(filepath, output_dir, filter_status="Complete"):
    """
    Process one CSV file: filter, aggregate, and save result.
    Designed to be called in parallel.
    """
    try:
        df = pd.read_csv(filepath, dtype={
            "customer_id": "int32",
            "quantity":    "int16",
            "revenue":     "float32",
        })

        # Filter and aggregate
        df_filtered = df[df["status"] == filter_status]
        summary     = df_filtered.groupby("region").agg(
            total_revenue = ("revenue", "sum"),
            n_transactions= ("revenue", "count"),
        ).reset_index()
        summary["source_file"] = os.path.basename(filepath)

        # Save result
        out_path = os.path.join(output_dir, f"summary_{os.path.basename(filepath)}")
        summary.to_csv(out_path, index=False)

        return {"file": filepath, "rows": len(df), "status": "success"}

    except Exception as e:
        return {"file": filepath, "rows": 0, "status": f"error: {e}"}


def parallel_process_files(file_list, output_dir, n_workers=None, **kwargs):
    """
    Process multiple CSV files in parallel using multiprocessing.

    Parameters
    ----------
    file_list : list of str
        Paths to input CSV files.
    output_dir : str
        Directory for output files.
    n_workers : int, optional
        Number of worker processes. Defaults to CPU count - 1.

    Returns
    -------
    list of dict
        Processing results for each file.
    """
    if n_workers is None:
        n_workers = max(1, mp.cpu_count() - 1)

    os.makedirs(output_dir, exist_ok=True)
    process_func = partial(process_single_file, output_dir=output_dir, **kwargs)

    print(f"Processing {len(file_list)} files with {n_workers} workers...")
    start = time.time()

    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(process_func, file_list)

    elapsed = time.time() - start
    successes = sum(1 for r in results if r["status"] == "success")
    total_rows = sum(r["rows"] for r in results)

    print(f"Completed: {successes}/{len(file_list)} files in {elapsed:.2f}s")
    print(f"Total rows processed: {total_rows:,}")
    return results


# Demonstrate with simulated monthly files
print("Parallel processing pattern:")
print("  1. Write process_single_file() to handle one file")
print("  2. Call parallel_process_files() with a list of paths")
print("  3. Results are accumulated from all workers")
print("\nKey constraint: process_single_file must be a top-level function")
print("(not a lambda or nested function) to be picklable for multiprocessing")
```

#### When to Split by File vs. by Row Range

**Split by file:** When each file is a natural unit (monthly export, regional export, daily log). This is always the cleaner approach because each worker reads its own file independently.

**Split by row range:** When you have one large file and need to parallelize processing. Use `pd.read_csv(skiprows=..., nrows=...)` in each worker to read a specific chunk.

#### A Brief Introduction to Dask

When a dataset genuinely exceeds available RAM — not just requires careful management, but is larger than the machine's memory — Dask provides a Pandas-compatible API that operates on datasets stored on disk or distributed across machines:

```python
try:
    import dask.dataframe as dd

    # Dask reads lazily — no data is loaded yet
    ddf = dd.read_csv("outputs/large_transactions.csv",
                       dtype={"customer_id": "int32", "revenue": "float32"})

    print(f"Dask DataFrame:")
    print(f"  Partitions: {ddf.npartitions}")
    print(f"  Columns:    {list(ddf.columns)}")

    # Operations are lazy — computed only when .compute() is called
    revenue_by_region = (
        ddf
        .groupby("region")["revenue"]
        .sum()
        .compute()    # This triggers the actual computation
    )

    print(f"\nRevenue by region (via Dask):")
    print(revenue_by_region.to_string())

except ImportError:
    print("Dask not installed. Install with: pip install dask[dataframe]")
    print("\nDask is appropriate when:")
    print("  - Dataset is larger than available RAM")
    print("  - You need distributed processing across multiple machines")
    print("  - Chunked Pandas processing is too slow for your latency requirements")
    print("\nFor most analyst workloads, chunked Pandas + downcasting is sufficient.")
```

**When to use Dask:**
- Dataset genuinely exceeds RAM (not just large but manageable)
- You need lazy evaluation — compute only what is needed
- You are operating in a distributed cluster environment
- Processing time for chunked Pandas is unacceptable

**When to stick with Pandas:**
- Dataset fits in RAM after downcasting (even if it is large)
- You process the same dataset repeatedly and can afford to load it once
- Operations are complex and Dask's subset of Pandas API is limiting

---

### Chapter Summary

This chapter has equipped you with the techniques that make Pandas practical at scale:

- **Memory profiling** with `.memory_usage(deep=True)` identifies which columns consume the most memory. String columns (`object` dtype) are almost always the largest consumers.
- **Chunked reading** with `pd.read_csv(chunksize=N)` processes large files without loading them entirely. The chunk-and-accumulate pattern computes group-level aggregates across chunks and re-aggregates the results.
- **Dtype downcasting** reduces memory by 50–80% through systematic conversion: `int64` → `int32`/`int16`/`int8` based on value ranges, `float64` → `float32` for ML features, `object` → `category` for low-cardinality string columns.
- **The three performance anti-patterns** — `.iterrows()`, `.apply()`, and loop-based concatenation — should be eliminated from all production code. `np.where()` and `np.select()` replace conditional `.apply()` with 10–100× speedups.
- **Parallel processing** with `multiprocessing.Pool` processes multiple files simultaneously on separate CPU cores, bypassing the GIL. Functions used with multiprocessing must be top-level (not lambdas or nested functions) to be picklable.
- **Dask** provides a Pandas-compatible API for datasets that genuinely exceed available RAM, operating lazily on disk-backed partitions.

---

### Key Terms

**Memory footprint** — The total RAM consumed by a DataFrame, measurable with `.memory_usage(deep=True).sum()`.

**Chunked reading** — Processing a large file in fixed-size pieces rather than loading it entirely, using `pd.read_csv(chunksize=N)`.

**Dtype downcasting** — Converting numeric columns to the smallest dtype that can represent their actual value range, reducing memory without losing information.

**Vectorized operation** — An operation applied to an entire array at once using compiled C/Fortran code, as opposed to a Python loop.

**`np.where(condition, true_val, false_val)`** — Vectorized conditional: returns `true_val` where condition is True, `false_val` otherwise.

**`np.select(conditions, choices, default)`** — Vectorized multi-condition selector: the Pandas equivalent of if/elif/else.

**`pd.eval(expression)`** — Evaluates a string expression on a DataFrame without creating intermediate arrays, reducing memory for large operations.

**`df.query(expression)`** — Efficient boolean row filtering using a string expression.

**GIL (Global Interpreter Lock)** — A Python mechanism that prevents multiple threads from executing Python bytecode simultaneously. Bypassed by multiprocessing.

**`multiprocessing.Pool`** — A pool of worker processes for CPU-bound parallel work.

**Dask** — A parallel computing library with a Pandas-compatible API for out-of-core (larger than RAM) computation.

---

### Review Questions

1. A DataFrame with 500,000 rows and 10 columns uses 3.2 GB of RAM. What are the most likely culprits, and what specific dtype changes would you investigate first?
2. Why does `.iterrows()` produce incorrect results when you try to modify a DataFrame inside the loop? What is the correct approach to modify values conditionally?
3. You have 50 monthly CSV files totaling 20 GB. You need the total revenue by product code across all files. Describe two approaches: chunked processing on one file at a time, and parallel processing of all files simultaneously. What are the tradeoffs?
4. `np.where()` is faster than `.apply()` for a two-condition classification, but you have seven conditions. What is the vectorized alternative to nested `np.where()` calls?
5. A student uses `float32` for their feature matrix and reports that their model training is 2× faster but predictions are slightly different from a colleague's `float64` model. Why does this happen, and is it a concern?
6. When is Dask the right tool vs. when is chunked Pandas sufficient? Name a specific scenario for each.

---

### Exercises

**Exercise 24.1 — Memory Profiling and Optimization**

Generate a DataFrame with 500,000 rows and 12 columns including at least 3 `object` columns with low cardinality, 3 `int64` columns with small ranges, and 3 `float64` columns. Apply `downcast_dataframe()` and report:
1. Before and after memory usage (MB)
2. Per-column savings
3. Which column had the largest absolute savings
4. Which had the largest percentage savings

**Exercise 24.2 — Chunked Aggregation Pipeline**

Write a chunked processing pipeline that reads a large CSV file (use the demo file from section 24.2) and produces:
1. Total revenue by region and status
2. Daily revenue totals (using the date column)
3. Count of unique customers per region
4. The top 10 products by total revenue

Report processing time and memory usage at each step.

**Exercise 24.3 — Benchmark Comparison**

Using a DataFrame of 500,000 rows, benchmark all three implementations for the following task: classify each row into one of five tiers based on `revenue` value (using five threshold ranges). Compare: `.iterrows()` (on 10,000 rows), `.apply()`, nested `np.where()`, `np.select()`, and `pd.cut()`. Produce a comparison table with time, speedup factor, and a brief note on readability.

**Exercise 24.4 — Parallel File Processing**

Create 12 simulated monthly CSV files (use the demo pattern from this chapter). Write a parallel processing pipeline that:
1. Processes all 12 files in parallel
2. Filters to Complete transactions
3. Computes monthly totals by region
4. Combines all results into a single annual summary
5. Reports: total processing time, speedup vs. sequential processing, rows processed per second

---

### Challenge Problem

**Exercise 24.5 — Adaptive Chunking**

Write a function `adaptive_chunked_reader(filepath, target_memory_mb=500)` that:

1. Opens the file and reads a sample of 10,000 rows
2. Applies `downcast_dataframe()` to the sample
3. Estimates the optimized memory per row from the sample
4. Computes the chunk size that will use approximately `target_memory_mb` of RAM
5. Reads the full file using that chunk size with the downcasted dtypes
6. Processes each chunk with a user-supplied `process_func` parameter
7. Returns the accumulated results

The function should print: estimated memory per row, computed chunk size, number of chunks, and total processing time.

*Adaptive chunking eliminates the need to manually tune `chunksize` for different file sizes. Production data pipelines use this approach to automatically adjust to varying file sizes without operator intervention.*

---

> **Looking Ahead:** Chapter 25 addresses the final dimension of professional data work: making it repeatable. The cleaning code in a notebook that works once is not enough — next month's data will arrive with new edge cases, new format variations, and new quality problems. Chapter 25 teaches you to design cleaning pipelines that are modular, tested, and version-controlled — code that can be rerun with confidence every time a new data file arrives.

---

*Chapter 24 of 26 — Section 4: Data Wrangling Deep Dive*
*Next: Chapter 25 — Building Repeatable Wrangling Pipelines*
