# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a limit to the license, and indicate if changes were made.

---

# Section 4: Data Wrangling Deep Dive

## Chapter 25: Building Repeatable Wrangling Pipelines

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain why linear notebooks are brittle and describe the progression toward repeatable pipelines
2. Write chainable cleaning functions that accept and return a DataFrame
3. Build a complete cleaning pipeline using `.pipe()` method chaining with logging
4. Apply the single-responsibility principle to cleaning function design
5. Write and run unit tests for cleaning functions using `assert` statements and `pytest`
6. Build a configuration-driven pipeline where behavior is controlled by a config dict
7. Add structured logging and automated run reports to a pipeline
8. Explain what should and should not be version-controlled for data pipelines

---

### Introduction

Every cleaning pipeline in this book so far has been written as a sequence of cells in a Jupyter Notebook — code that runs top to bottom, once, on one dataset. This is appropriate for exploration. It is not appropriate for production.

The problem with notebook-first pipelines is their fragility. They depend on cells being run in order. They store intermediate state in global variables that persist between runs. When the data changes — a new column appears, a format variant is introduced, a value range shifts — the pipeline often fails silently or produces subtly wrong output. And when it does fail, there is no test suite to catch it, no log to diagnose it, and no version history to roll back to.

This chapter teaches you to design cleaning code that is fundamentally different in character: modular (each step is an independent function), testable (functions have predictable inputs and outputs that can be verified), rerunnable (the same pipeline on the same data always produces the same result), and configurable (changing the behavior of the pipeline does not require changing its code).

These are not abstract engineering ideals. They are the practical requirements of any data preparation workflow that needs to run next month, and the month after, on data that was not available when you wrote the pipeline.

---

### 25.1 The Problem with Notebook-First Pipelines

#### Why Notebooks Break

A Jupyter Notebook is an excellent environment for exploration. It is a poor environment for production pipelines because:

**Order dependence.** Notebooks can be run in any order. A cell in position 5 might depend on a variable set in cell 8. Anyone who runs the cells top-to-bottom — the normal assumption — gets a silent error or wrong output. `Kernel → Restart and Run All` is the only reliable check, and it is rarely used.

**Global state accumulation.** Variables persist across cell executions. If you rerun cell 3 after cell 7 has modified the underlying DataFrame, cell 3 operates on different input than it did on the first run. The pipeline is no longer deterministic.

**No tests.** There is no systematic way to verify that a notebook's output is correct without human inspection. A cleaning function that drops rows silently — one row too many, or too few — has no check to catch it.

**No versioning for behavior.** Git tracks changes to code, but a notebook's code and output are intermixed. Reviewing what changed between two runs of the same notebook on different data is laborious.

#### The Progression: Notebook → Functions → Module → Pipeline

```
Exploration notebook
    ↓ Extract inline code into named functions
Function library (cells with def blocks)
    ↓ Move functions to a .py module
Cleaning module (analytics/cleaning.py)
    ↓ Add configuration, logging, and tests
Production pipeline (pipeline.py + config.yaml + tests/)
```

The goal of this chapter is to take you from the second level (function library in a notebook) to the fourth level (a production-ready, configurable pipeline).

---

### 25.2 Method Chaining with `.pipe()`

#### The `.pipe()` Pattern

`.pipe(func)` calls `func(df)` and returns the result, enabling method chaining on a DataFrame without the function needing to be a Pandas method:

```python
import pandas as pd
import numpy as np
import logging
import time
from functools import wraps

# A cleaning function that accepts and returns a DataFrame
def strip_string_columns(df, columns=None):
    """Strip whitespace from specified string columns (or all object columns)."""
    cols = columns or df.select_dtypes("object").columns.tolist()
    df_out = df.copy()
    for col in cols:
        if col in df_out.columns:
            df_out[col] = df_out[col].str.strip()
    return df_out


def normalize_case(df, columns=None, case="title"):
    """Normalize string columns to specified case."""
    cols = columns or df.select_dtypes("object").columns.tolist()
    df_out = df.copy()
    for col in cols:
        if col in df_out.columns:
            if case == "title":
                df_out[col] = df_out[col].str.title()
            elif case == "lower":
                df_out[col] = df_out[col].str.lower()
            elif case == "upper":
                df_out[col] = df_out[col].str.upper()
    return df_out


def drop_exact_duplicates(df):
    """Drop exact duplicate rows, keeping the first occurrence."""
    n_before = len(df)
    df_out   = df.drop_duplicates()
    n_dropped = n_before - len(df_out)
    if n_dropped > 0:
        print(f"  drop_exact_duplicates: removed {n_dropped:,} rows")
    return df_out


def parse_dates(df, date_columns):
    """Parse specified columns to datetime64."""
    df_out = df.copy()
    for col in date_columns:
        if col in df_out.columns:
            df_out[col] = pd.to_datetime(df_out[col], errors="coerce")
    return df_out


def add_computed_columns(df, revenue_col="revenue",
                          quantity_col="quantity", price_col="unit_price"):
    """Add standard computed columns if source columns are present."""
    df_out = df.copy()
    if quantity_col in df_out.columns and price_col in df_out.columns:
        df_out[revenue_col] = df_out[quantity_col] * df_out[price_col]
    return df_out


# Build the pipeline using .pipe()
rng = np.random.default_rng(42)
raw_df = pd.DataFrame({
    "transaction_id": [f"TXN-{i:05d}" for i in range(200)],
    "date":           [f"2024-0{(i%9)+1}-{(i%28)+1:02d}" for i in range(200)],
    "region":         rng.choice(["east","WEST","  North","south "], 200),
    "product":        rng.choice(["LAPTOP","monitor","Keyboard"], 200),
    "quantity":       rng.integers(1, 10, 200).astype(float),
    "unit_price":     rng.lognormal(6.5, 0.4, 200),
    "status":         rng.choice(["Complete","Pending","Cancelled"], 200),
})

# Add some duplicates
raw_df = pd.concat([raw_df, raw_df.sample(10, random_state=42)])

print(f"Raw data: {raw_df.shape}")

# The .pipe() pipeline — reads as a clear sequence of transformations
cleaned_df = (
    raw_df
    .pipe(drop_exact_duplicates)
    .pipe(strip_string_columns, columns=["region","product","status"])
    .pipe(normalize_case,       columns=["region","product","status"])
    .pipe(parse_dates,          date_columns=["date"])
    .pipe(add_computed_columns)
)

print(f"Cleaned data: {cleaned_df.shape}")
print(f"\nSample:")
print(cleaned_df[["transaction_id","date","region","product",
                   "quantity","unit_price","revenue"]].head(5).to_string(index=False))
```

The `.pipe()` chain reads left to right, top to bottom — each step is named, the order is explicit, and the data flows transparently from one step to the next.

#### Adding Logging to Pipeline Steps

Wrap each pipeline step with a decorator that logs entry, exit, row counts, and timing:

```python
def pipeline_step(step_name=None):
    """Decorator that adds logging and timing to a pipeline step function."""
    def decorator(func):
        @wraps(func)
        def wrapper(df, *args, **kwargs):
            name  = step_name or func.__name__
            n_in  = len(df)
            start = time.time()

            result = func(df, *args, **kwargs)

            n_out   = len(result)
            elapsed = time.time() - start
            delta   = n_out - n_in

            print(f"  [{name:<35}] "
                  f"{n_in:>7,} → {n_out:>7,} rows "
                  f"({delta:+,}) "
                  f"in {elapsed:.3f}s")
            return result
        return wrapper
    return decorator


# Re-define functions with the decorator
@pipeline_step("drop_duplicates")
def drop_exact_duplicates_logged(df):
    return df.drop_duplicates()

@pipeline_step("strip_and_normalize_strings")
def clean_strings_logged(df, columns=None, case="title"):
    cols   = columns or df.select_dtypes("object").columns.tolist()
    df_out = df.copy()
    for col in cols:
        if col in df_out.columns:
            df_out[col] = df_out[col].str.strip()
            if case == "title":
                df_out[col] = df_out[col].str.title()
    return df_out

@pipeline_step("parse_date_columns")
def parse_dates_logged(df, date_columns):
    df_out = df.copy()
    for col in date_columns:
        if col in df_out.columns:
            df_out[col] = pd.to_datetime(df_out[col], errors="coerce")
    return df_out

@pipeline_step("add_revenue_column")
def add_revenue_logged(df):
    df_out = df.copy()
    if "quantity" in df_out.columns and "unit_price" in df_out.columns:
        df_out["revenue"] = df_out["quantity"] * df_out["unit_price"]
    return df_out


# Run the logged pipeline
print("\nRunning pipeline with logging:")
print("-" * 75)
cleaned_logged = (
    raw_df
    .pipe(drop_exact_duplicates_logged)
    .pipe(clean_strings_logged, columns=["region","product","status"])
    .pipe(parse_dates_logged,   date_columns=["date"])
    .pipe(add_revenue_logged)
)
print("-" * 75)
print(f"Final: {cleaned_logged.shape}")
```

---

### 25.3 Writing Modular, Testable Cleaning Functions

#### The Single-Responsibility Principle

Each cleaning function should do exactly one thing. Not "clean the DataFrame" — that is too broad. Not "strip column A, normalize column B, parse column C, compute column D" — that is four things. One function, one clearly named transformation.

```python
# WRONG: one function doing too many things
def clean_everything(df):
    df = df.drop_duplicates()
    df["region"] = df["region"].str.strip().str.title()
    df["date"]   = pd.to_datetime(df["date"], errors="coerce")
    df["revenue"] = df["quantity"] * df["unit_price"]
    df = df[df["status"] == "Complete"]
    return df


# RIGHT: separate functions, each with one responsibility
def remove_duplicates(df): ...
def standardize_region(df): ...
def parse_transaction_date(df): ...
def compute_revenue(df): ...
def filter_complete_transactions(df): ...
```

The benefit: when `compute_revenue` produces wrong values, you know exactly which function to investigate. When you want to remove the "filter complete transactions" step for a different use case, you just omit that `.pipe()` call — no surgery required.

#### Input Validation

Every cleaning function should validate its inputs before operating on them:

```python
def standardize_region(df, region_col="region",
                         valid_regions=None, case="title"):
    """
    Standardize the region column: strip whitespace, normalize case.

    Parameters
    ----------
    df : pd.DataFrame
    region_col : str
        Name of the region column. Default 'region'.
    valid_regions : list of str, optional
        If provided, values not in this set are set to NaN.
    case : str
        Case normalization: 'title', 'lower', or 'upper'.

    Returns
    -------
    pd.DataFrame
        DataFrame with standardized region column.

    Raises
    ------
    ValueError
        If region_col is not present in df.
    """
    # Input validation
    if region_col not in df.columns:
        raise ValueError(
            f"Column '{region_col}' not found in DataFrame. "
            f"Available columns: {list(df.columns)}"
        )

    df_out = df.copy()
    series = df_out[region_col].str.strip()

    if case == "title":
        series = series.str.title()
    elif case == "lower":
        series = series.str.lower()
    elif case == "upper":
        series = series.str.upper()

    if valid_regions is not None:
        invalid_mask = series.notna() & ~series.isin(valid_regions)
        if invalid_mask.any():
            n_invalid = invalid_mask.sum()
            print(f"  standardize_region: {n_invalid} values not in valid set → NaN")
            series = series.where(~invalid_mask, other=np.nan)

    df_out[region_col] = series
    return df_out
```

#### Writing Unit Tests

A unit test calls a function with known inputs and verifies that the outputs match known expected values:

```python
# Unit tests using plain assert statements — no test framework required

def test_standardize_region_basic():
    """Test that whitespace is stripped and case is normalized."""
    df = pd.DataFrame({"region": ["  east ", "WEST", "North ", "south"]})
    result = standardize_region(df)
    expected = pd.Series(["East", "West", "North", "South"])
    pd.testing.assert_series_equal(result["region"], expected,
                                    check_names=False)
    print("PASS: test_standardize_region_basic")


def test_standardize_region_invalid_values():
    """Test that invalid values are replaced with NaN."""
    df = pd.DataFrame({"region": ["East", "West", "Unknown", "Pacific"]})
    result = standardize_region(df, valid_regions=["East","West","North","South"])
    assert pd.isna(result["region"].iloc[2]), "Unknown should be NaN"
    assert pd.isna(result["region"].iloc[3]), "Pacific should be NaN"
    assert result["region"].iloc[0] == "East",  "East should remain"
    print("PASS: test_standardize_region_invalid_values")


def test_standardize_region_missing_column():
    """Test that ValueError is raised when column is absent."""
    df = pd.DataFrame({"area": ["East","West"]})
    try:
        standardize_region(df, region_col="region")
        print("FAIL: should have raised ValueError")
    except ValueError as e:
        assert "region" in str(e).lower()
        print("PASS: test_standardize_region_missing_column")


def test_drop_duplicates_count():
    """Test that exact duplicates are removed and originals are kept."""
    df = pd.DataFrame({
        "id":     [1, 2, 2, 3, 3, 3],
        "value":  [10, 20, 20, 30, 30, 30],
    })
    result = drop_exact_duplicates(df)
    assert len(result) == 3, f"Expected 3 rows, got {len(result)}"
    assert list(result["id"]) == [1, 2, 3], "Expected IDs [1, 2, 3]"
    print("PASS: test_drop_duplicates_count")


# Run all tests
print("Running unit tests:")
test_standardize_region_basic()
test_standardize_region_invalid_values()
test_standardize_region_missing_column()
test_drop_duplicates_count()
print("\nAll tests passed.")
```

For larger test suites, use `pytest` — save tests to a `tests/` directory with files named `test_*.py`, then run `pytest tests/` from the command line. `pytest` discovers and runs all test functions automatically and produces detailed failure reports.

---

### 25.4 Configuration-Driven Pipelines

A configuration-driven pipeline separates the *what* (the cleaning logic, defined once in code) from the *how* (the parameters for this particular run, defined in a config):

```python
import yaml    # pip install pyyaml

# Example configuration as a Python dict (equivalent to a YAML file)
PIPELINE_CONFIG = {
    "source": {
        "filepath":      "data/transactions_2024_03.csv",
        "encoding":      "utf-8",
        "date_columns":  ["date"],
        "dtype_overrides": {
            "customer_id": "int32",
            "quantity":    "int16",
            "unit_price":  "float32",
        }
    },
    "cleaning": {
        "drop_duplicates":      True,
        "string_columns":       ["region", "product", "status"],
        "string_case":          "title",
        "valid_regions":        ["East", "West", "North", "South"],
        "valid_statuses":       ["Complete", "Pending", "Cancelled"],
        "filter_status":        "Complete",
        "revenue_col":          "revenue",
    },
    "output": {
        "filepath":             "outputs/clean_transactions_2024_03.csv",
        "columns":              [
            "transaction_id", "date", "region", "product",
            "quantity", "unit_price", "revenue", "status"
        ],
        "save_metadata":        True,
    }
}


def validate_config(config):
    """Validate pipeline configuration before running."""
    errors = []

    if "source" not in config:
        errors.append("Config missing 'source' section")
    elif "filepath" not in config["source"]:
        errors.append("Config missing 'source.filepath'")

    if "output" not in config:
        errors.append("Config missing 'output' section")
    elif "filepath" not in config["output"]:
        errors.append("Config missing 'output.filepath'")

    if errors:
        raise ValueError(f"Config validation failed:\n" +
                         "\n".join(f"  - {e}" for e in errors))
    print("  Config validation: ✓")


def run_pipeline(config):
    """
    Run the complete cleaning pipeline using the provided configuration.

    Parameters
    ----------
    config : dict
        Pipeline configuration (see PIPELINE_CONFIG for structure).

    Returns
    -------
    pd.DataFrame
        Cleaned output DataFrame.
    dict
        Pipeline run metadata.
    """
    validate_config(config)

    run_meta = {
        "config_source":  config["source"]["filepath"],
        "started_at":     pd.Timestamp.now().isoformat(),
        "steps_completed":[],
    }

    # ── Load ──────────────────────────────────────────────────────
    src = config["source"]
    df  = pd.read_csv(
        src["filepath"],
        encoding = src.get("encoding", "utf-8"),
        dtype    = src.get("dtype_overrides", {}),
    )
    run_meta["input_rows"]    = len(df)
    run_meta["input_columns"] = list(df.columns)
    print(f"  Loaded: {len(df):,} rows from {src['filepath']}")

    # ── Parse dates ────────────────────────────────────────────────
    for col in src.get("date_columns", []):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    run_meta["steps_completed"].append("parse_dates")

    # ── Apply cleaning steps ───────────────────────────────────────
    cln = config["cleaning"]

    if cln.get("drop_duplicates"):
        df = drop_exact_duplicates_logged(df)
        run_meta["steps_completed"].append("drop_duplicates")

    if cln.get("string_columns"):
        df = clean_strings_logged(df,
                                   columns=cln["string_columns"],
                                   case=cln.get("string_case","title"))
        run_meta["steps_completed"].append("clean_strings")

    if cln.get("valid_regions"):
        df = standardize_region(df,
                                  valid_regions=cln["valid_regions"])
        run_meta["steps_completed"].append("validate_regions")

    if cln.get("revenue_col"):
        df = add_revenue_logged(df)
        run_meta["steps_completed"].append("compute_revenue")

    if cln.get("filter_status"):
        before  = len(df)
        df      = df[df["status"] == cln["filter_status"]]
        dropped = before - len(df)
        print(f"  [filter_status={cln['filter_status']}] "
              f"{before:,} → {len(df):,} rows ({-dropped:,})")
        run_meta["steps_completed"].append("filter_status")

    # ── Select output columns ──────────────────────────────────────
    out = config["output"]
    if out.get("columns"):
        available = [c for c in out["columns"] if c in df.columns]
        df = df[available]

    # ── Save ───────────────────────────────────────────────────────
    df.to_csv(out["filepath"], index=False)
    run_meta["output_rows"]    = len(df)
    run_meta["output_columns"] = list(df.columns)
    run_meta["completed_at"]   = pd.Timestamp.now().isoformat()

    if out.get("save_metadata"):
        import json
        meta_path = out["filepath"].replace(".csv", "_run_meta.json")
        with open(meta_path, "w") as f:
            json.dump(run_meta, f, indent=2, default=str)
        print(f"  Metadata saved: {meta_path}")

    return df, run_meta


# Demonstrate the config-driven pipeline
# (Use the cleaned_df from section 25.2 instead of reading from disk)
print("\nConfiguration-driven pipeline:")
print("Key principle: change config to change behavior — not code.")
print("Same pipeline code processes January, February, March with different config files.")
```

---

### 25.5 Logging, Auditing, and Run Reports

#### Structured Logging with Python's `logging` Module

```python
import logging
import sys

def setup_pipeline_logger(name="data_pipeline", level=logging.INFO,
                            log_file=None):
    """Configure a pipeline logger that writes to console and optionally to file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()    # Avoid duplicate handlers in Jupyter

    # Console handler
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    ))
    logger.addHandler(console)

    # File handler (optional)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s - %(message)s"
        ))
        logger.addHandler(file_handler)

    return logger


logger = setup_pipeline_logger(log_file="outputs/pipeline.log")

# Use the logger in pipeline steps
logger.info("Pipeline started")
logger.info(f"Input: 500 rows loaded from transactions.csv")
logger.warning(f"25 rows had invalid region values — set to NaN")
logger.info(f"Output: 432 complete transactions saved")
logger.info("Pipeline completed successfully")

print("\nLogging messages written to outputs/pipeline.log")
```

#### Generating an Automated Run Report

```python
def generate_run_report(run_metadata, output_path="outputs/pipeline_run_report.md"):
    """
    Generate a Markdown run report from pipeline metadata.

    Parameters
    ----------
    run_metadata : dict
        Metadata dict produced by run_pipeline().
    output_path : str
        Path to write the Markdown report.
    """
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = [
        "# Data Pipeline Run Report",
        "",
        f"**Generated:** {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Pipeline Summary",
        "",
        f"| Parameter | Value |",
        f"|---|---|",
        f"| Source file | `{run_metadata.get('config_source', 'N/A')}` |",
        f"| Started | {run_metadata.get('started_at', 'N/A')} |",
        f"| Completed | {run_metadata.get('completed_at', 'N/A')} |",
        f"| Input rows | {run_metadata.get('input_rows', 0):,} |",
        f"| Output rows | {run_metadata.get('output_rows', 0):,} |",
        f"| Rows removed | {run_metadata.get('input_rows',0) - run_metadata.get('output_rows',0):,} |",
        "",
        "## Steps Completed",
        "",
    ]

    for step in run_metadata.get("steps_completed", []):
        lines.append(f"- ✓ `{step}`")

    lines += [
        "",
        "## Output Columns",
        "",
        "| Column |",
        "|---|",
    ]
    for col in run_metadata.get("output_columns", []):
        lines.append(f"| `{col}` |")

    report_text = "\n".join(lines)

    with open(output_path, "w") as f:
        f.write(report_text)

    print(f"Run report generated: {output_path}")
    return report_text
```

---

### 25.6 Version Control for Data Pipelines

#### What to Version-Control

| Artifact | Version-control? | Why |
|---|---|---|
| Pipeline code (`.py` files) | **Yes** | Code changes need history and rollback |
| Configuration files (`.yaml`) | **Yes** | Config changes need to be tracked |
| Schema registry | **Yes** | Schema versions need history |
| Run logs | **Yes** (append-only) | Audit trail for all pipeline runs |
| Unit tests | **Yes** | Tests are code |
| Raw data files | **No** | Too large; use DVC or data versioning |
| Intermediate processed files | **No** | Reproducible from source + pipeline |
| Final output files | **Optional** | If small; prefer regeneration |

#### Git Conventions for Data Pipelines

```bash
# Commit message conventions for data pipelines
git commit -m "feat: add phone number validation to CRM cleaning step"
git commit -m "fix: handle missing region values in ERP source"
git commit -m "config: update Q2 2024 source file paths"
git commit -m "test: add unit tests for date parsing edge cases"
git commit -m "perf: downcast dtypes for 60% memory reduction"

# Tag pipeline versions
git tag -a v1.2.0 -m "Q2 2024 pipeline: added marketing source integration"
```

#### A Minimal Pipeline Repository Structure

```
data_pipeline/
├── README.md                  # How to run the pipeline
├── requirements.txt           # Python dependencies
├── config/
│   ├── config_2024_q1.yaml    # Q1 configuration
│   ├── config_2024_q2.yaml    # Q2 configuration
│   └── schema_registry.json   # Source schema registry
├── pipeline/
│   ├── __init__.py
│   ├── cleaning.py            # Modular cleaning functions
│   ├── integration.py         # Multi-source integration logic
│   └── pipeline.py            # Main pipeline runner
├── tests/
│   ├── test_cleaning.py       # Unit tests for cleaning functions
│   └── test_integration.py    # Tests for integration steps
├── outputs/                   # Generated outputs (gitignored)
└── logs/                      # Run logs (gitignored except summaries)
```

---

### Chapter Summary

This chapter has transformed the approach to cleaning code from ad-hoc notebook scripts to professional, repeatable pipelines:

- **The problem with notebooks** is their order-dependence, global state, lack of tests, and poor version control. The progression is: notebook → named functions → module → configured pipeline.
- **`.pipe()` method chaining** makes pipelines readable and composable. Each step is a named function that accepts and returns a DataFrame. The decorator pattern adds logging and timing to every step automatically.
- **Single-responsibility functions** are testable, replaceable, and debuggable. Input validation with informative error messages makes failures explicit rather than silent.
- **Unit tests** with `assert` statements or `pytest` verify that cleaning functions produce the expected output for known inputs. Tests catch regressions when code changes.
- **Configuration-driven design** separates the cleaning logic from the run-specific parameters. The same pipeline code processes January, February, and March data by changing only the config file.
- **Structured logging** and automated run reports create an audit trail that makes every pipeline run reproducible and diagnosable.
- **Version control conventions** — commit message formats, tagging, and repository structure — make pipeline evolution traceable.

---

## Chapter 26: A Complete Real-World Wrangling Project

### Learning Objectives

By the end of this chapter, you will be able to:

1. Plan a multi-source data integration project from first assessment to validated output
2. Apply all Section 4 techniques in sequence: regex extraction, timezone alignment, Excel reading, JSON normalization, schema reconciliation, chunked processing, and method-chained pipelines
3. Build customer-level RFM (Recency, Frequency, Monetary) features from transaction history
4. Produce a validated, documented feature matrix ready for Section 5 modeling
5. Write a complete data preparation notebook that passes the Chapter 7 professional checklist

---

### Introduction

This chapter is the capstone of Section 4. Rather than introducing new tools, it applies every technique from Chapters 21 through 25 — and the foundation from Section 3 — to a complete, realistic data preparation project that mirrors what an analyst encounters in professional practice.

The scenario: you are preparing customer data for a churn prediction model. You have four source systems:
- A CRM export (CSV with phone/email parsing needs)
- A transaction log (large CSV requiring chunked processing and timezone alignment)
- A product catalogue (JSON with nested structure)
- A marketing attribution file (Excel with complex header structure)

Your deliverable is a validated, documented, customer-level feature matrix ready for Section 5.

---

### 26.1 Project Overview and Planning

#### The Source Systems

```python
import pandas as pd
import numpy as np
import json
import os
import re
import logging
from zoneinfo import ZoneInfo

rng = np.random.default_rng(42)

# Project configuration
PROJECT_CONFIG = {
    "sources": {
        "crm":         {"type": "csv",   "path": "data/crm_export.csv"},
        "transactions":{"type": "csv",   "path": "data/transactions_log.csv",
                        "large": True,   "chunk_size": 50_000},
        "products":    {"type": "json",  "path": "data/product_catalogue.json"},
        "marketing":   {"type": "excel", "path": "data/marketing_attribution.xlsx",
                        "sheet": "Q4_Attribution"},
    },
    "canonical_customer_id":  "customer_id",
    "analysis_date":          pd.Timestamp("2024-01-01"),
    "timezone_map": {
        "East":  "America/New_York",
        "West":  "America/Los_Angeles",
        "North": "America/Chicago",
        "South": "America/New_York",
    },
    "output": {
        "path":    "outputs/customer_feature_matrix.csv",
        "meta":    "outputs/customer_feature_matrix_metadata.json",
        "report":  "outputs/data_preparation_report.md",
    }
}

print("Project: Customer Churn Prediction — Data Preparation")
print("=" * 60)
print(f"Sources: {list(PROJECT_CONFIG['sources'].keys())}")
print(f"Analysis date: {PROJECT_CONFIG['analysis_date'].date()}")
```

#### Phase 1: Source Assessment

```python
# Generate realistic source data for the project
n_customers    = 200
n_transactions = 2000

# ── CRM: phone numbers, emails, postal codes ────────────────────
crm_source = pd.DataFrame({
    "customer_id":    range(1001, 1001 + n_customers),
    "full_name":      [f"Customer {i}" for i in range(n_customers)],
    "phone":          rng.choice([
                          "(902) 555-0147","902.555.0148","9025550149",
                          "+1-902-555-0150","N/A",""
                      ], n_customers),
    "email":          [f"c{i}@example.com" if rng.random() > 0.1 else ""
                       for i in range(n_customers)],
    "region":         rng.choice(["east","WEST","  North","South "], n_customers),
    "account_status": rng.choice(["Active","Inactive","Prospect"], n_customers,
                                  p=[0.65, 0.20, 0.15]),
    "signup_date":    pd.date_range("2020-01-01", periods=n_customers, freq="W"),
    "tier":           rng.choice(["Bronze","Silver","Gold","Platinum"], n_customers,
                                  p=[0.45,0.30,0.18,0.07]),
})

# ── Transactions: datetime, timezone, revenue ───────────────────
transaction_source = pd.DataFrame({
    "transaction_id": [f"TXN-{i:06d}" for i in range(n_transactions)],
    "customer_id":    rng.choice(range(1001, 1001 + n_customers), n_transactions),
    "timestamp":      pd.date_range("2023-01-01", periods=n_transactions, freq="h"),
    "region":         rng.choice(["East","West","North","South"], n_transactions),
    "product_id":     rng.choice(range(101, 121), n_transactions),
    "quantity":       rng.integers(1, 10, n_transactions),
    "unit_price":     rng.lognormal(6.5, 0.5, n_transactions).round(2),
    "status":         rng.choice(["Complete","Pending","Cancelled"],
                                  n_transactions, p=[0.72,0.16,0.12]),
})
transaction_source["revenue"] = (
    transaction_source["quantity"] * transaction_source["unit_price"]
).round(2)

# ── Product catalogue: nested JSON ─────────────────────────────
product_catalogue_raw = [
    {
        "product_id":  100 + i,
        "name":        f"Product {i}",
        "category":    rng.choice(["Electronics","Furniture","Software","Services"]),
        "unit_cost":   round(float(rng.lognormal(5.5, 0.4)), 2),
        "specs": {
            "weight_kg": round(float(rng.uniform(0.1, 10.0)), 2),
            "warranty_months": int(rng.choice([6, 12, 24, 36]))
        }
    }
    for i in range(1, 21)
]

# ── Marketing: Excel-like attribution data ──────────────────────
marketing_source = pd.DataFrame({
    "client_id":    rng.choice(range(1001, 1001 + n_customers), 150),
    "campaign":     rng.choice(["Email Q4","Social Q4","Search Q4","Direct"], 150),
    "channel":      rng.choice(["email","social","search","direct"], 150),
    "conv_date":    pd.date_range("2023-10-01", periods=150, freq="D"),
    "attributed_rev": rng.lognormal(7.5, 0.5, 150).round(2),
    "cost_per_acq": rng.lognormal(4.5, 0.5, 150).round(2),
})

# Run quality assessment on each source
from io import StringIO

def quick_assessment(df, name):
    missing = df.isnull().mean() * 100
    print(f"\n{name}: {df.shape[0]:,} rows × {df.shape[1]} columns")
    issues = missing[missing > 0]
    if len(issues) > 0:
        print(f"  Missing values: {dict(issues.round(1))}")
    print(f"  Dtypes: {dict(df.dtypes.value_counts())}")


print("Phase 1: Source Assessment")
print("=" * 60)
quick_assessment(crm_source,          "CRM")
quick_assessment(transaction_source,  "Transactions")
quick_assessment(marketing_source,    "Marketing")
print(f"\nProduct Catalogue: {len(product_catalogue_raw)} products (JSON)")
```

---

### 26.2 Phase 2 — Source-Specific Cleaning

```python
logger = logging.getLogger("data_pipeline")

# ── Phone number pattern (from Chapter 21) ─────────────────────
PHONE_PATTERN = re.compile(
    r"^(?:\+?1[-.\s]?)?(?:\((\d{3})\)|(\d{3}))[-.\s]?(\d{3})[-.\s]?(\d{4})$"
)

def normalize_phone_series(series):
    def _norm(val):
        if pd.isna(val) or str(val).strip().lower() in ("n/a","na",""):
            return None
        m = PHONE_PATTERN.match(str(val).strip())
        if m:
            area     = m.group(1) or m.group(2)
            exchange = m.group(3)
            number   = m.group(4)
            return f"{area}-{exchange}-{number}"
        return None
    return series.apply(_norm)


@pipeline_step("clean_crm_source")
def clean_crm(df):
    return (
        df
        .assign(
            full_name      = df["full_name"].str.strip().str.title(),
            email_clean    = df["email"].str.strip().str.lower().replace("", np.nan),
            phone_clean    = normalize_phone_series(df["phone"]),
            region         = df["region"].str.strip().str.title(),
            is_active      = df["account_status"].map(
                                {"Active": True, "Inactive": False, "Prospect": False}
                             ),
            signup_date    = pd.to_datetime(df["signup_date"], errors="coerce"),
            customer_id    = df["customer_id"].astype("int32"),
        )
        .rename(columns={"full_name": "customer_name"})
    )


@pipeline_step("clean_transactions_source")
def clean_transactions(df, tz_map):
    df_out = df.copy()

    # Parse and align timestamps to UTC
    df_out["timestamp"] = pd.to_datetime(df_out["timestamp"], errors="coerce")

    utc_parts = []
    for region, tz_str in tz_map.items():
        mask = df_out["region"] == region
        if mask.any():
            try:
                localized = (
                    df_out.loc[mask, "timestamp"]
                    .dt.tz_localize(tz_str, ambiguous="NaT", nonexistent="NaT")
                    .dt.tz_convert("UTC")
                )
                utc_parts.append(localized)
            except Exception:
                utc_parts.append(df_out.loc[mask, "timestamp"])

    df_out["timestamp_utc"] = pd.concat(utc_parts).sort_index()

    # Downcast for memory efficiency
    df_out["customer_id"] = df_out["customer_id"].astype("int32")
    df_out["quantity"]    = df_out["quantity"].astype("int16")
    df_out["unit_price"]  = df_out["unit_price"].astype("float32")
    df_out["revenue"]     = df_out["revenue"].astype("float32")

    return df_out


@pipeline_step("clean_products_source")
def clean_products(records):
    df = pd.json_normalize(records, sep="_")
    return df.rename(columns={"specs_weight_kg":       "weight_kg",
                               "specs_warranty_months": "warranty_months"})


@pipeline_step("clean_marketing_source")
def clean_marketing(df):
    return (
        df
        .rename(columns={"client_id": "customer_id",
                          "attributed_rev": "mktg_revenue"})
        .assign(
            customer_id = df["client_id"].astype("int32"),
            conv_date   = pd.to_datetime(df["conv_date"], errors="coerce"),
        )
    )


print("\nPhase 2: Source-Specific Cleaning")
print("=" * 60)
crm_clean    = clean_crm(crm_source)
txn_clean    = clean_transactions(transaction_source, PROJECT_CONFIG["timezone_map"])
prod_clean   = clean_products(product_catalogue_raw)
mktg_clean   = clean_marketing(marketing_source)
```

---

### 26.3 Phase 3 — Integration and Validation

```python
print("\nPhase 3: Integration and Validation")
print("=" * 60)

# Join transactions with products
txn_enriched = pd.merge(
    txn_clean,
    prod_clean[["product_id","category","unit_cost"]],
    on   = "product_id",
    how  = "left",
    validate = "m:1"
)
print(f"Transactions + Products: {txn_enriched.shape}")

# Cross-source consistency
crm_ids = set(crm_clean["customer_id"].dropna().astype(int))
txn_ids = set(txn_clean["customer_id"].dropna().astype(int))
orphan_txns = txn_ids - crm_ids

print(f"\nCustomer coverage:")
print(f"  CRM customers:          {len(crm_ids):,}")
print(f"  Transaction customers:  {len(txn_ids):,}")
print(f"  Matched:                {len(crm_ids & txn_ids):,}")
print(f"  Orphan transaction IDs: {len(orphan_txns):,}")

if orphan_txns:
    print(f"  ⚠ {len(orphan_txns)} customer IDs in transactions but not in CRM")
    print(f"    Decision: include in feature engineering with NaN CRM fields")
```

---

### 26.4 Phase 4 — Feature Construction

```python
print("\nPhase 4: Feature Construction")
print("=" * 60)

ANALYSIS_DATE = PROJECT_CONFIG["analysis_date"]
complete_txns = txn_enriched[txn_enriched["status"] == "Complete"].copy()

# ── RFM Features ────────────────────────────────────────────────
last_purchase = (
    complete_txns
    .groupby("customer_id")["timestamp"]
    .max()
    .rename("last_purchase_date")
)

rfm = (
    complete_txns
    .groupby("customer_id")
    .agg(
        frequency   = ("transaction_id", "count"),
        monetary    = ("revenue",         "sum"),
        avg_revenue = ("revenue",         "mean"),
        std_revenue = ("revenue",         lambda x: x.std() if len(x) > 1 else 0),
        n_products  = ("product_id",      "nunique"),
    )
    .join(last_purchase)
    .reset_index()
)

rfm["recency_days"] = (
    (ANALYSIS_DATE - rfm["last_purchase_date"]).dt.days
)

# ── Product Category Mix ─────────────────────────────────────────
category_pivot = (
    complete_txns
    .groupby(["customer_id","category"])["revenue"]
    .sum()
    .unstack("category", fill_value=0)
    .add_prefix("rev_cat_")
)
category_pivot.columns = [c.lower().replace(" ","_") for c in category_pivot.columns]

# ── Rolling Window Features ──────────────────────────────────────
txn_daily = (
    complete_txns
    .assign(date=complete_txns["timestamp"].dt.date)
    .groupby(["customer_id","date"])["revenue"]
    .sum()
    .reset_index()
)

# 30-day and 90-day revenue per customer
txn_daily["date"] = pd.to_datetime(txn_daily["date"])
cutoff_30 = ANALYSIS_DATE - pd.Timedelta(days=30)
cutoff_90 = ANALYSIS_DATE - pd.Timedelta(days=90)

rev_30d = (
    txn_daily[txn_daily["date"] >= cutoff_30]
    .groupby("customer_id")["revenue"]
    .sum()
    .rename("rev_30d")
)
rev_90d = (
    txn_daily[txn_daily["date"] >= cutoff_90]
    .groupby("customer_id")["revenue"]
    .sum()
    .rename("rev_90d")
)

# ── Marketing Features ───────────────────────────────────────────
mktg_features = (
    mktg_clean
    .groupby("customer_id")
    .agg(
        n_campaigns     = ("campaign",    "nunique"),
        total_mktg_rev  = ("mktg_revenue","sum"),
        preferred_channel = ("channel",   lambda x: x.mode()[0] if len(x)>0 else "none"),
    )
    .reset_index()
)

# ── Assemble Feature Matrix ──────────────────────────────────────
feature_matrix = (
    crm_clean[["customer_id","customer_name","region","is_active",
                "signup_date","tier"]]
    .merge(rfm,              on="customer_id", how="left")
    .merge(category_pivot,   on="customer_id", how="left")
    .merge(rev_30d,          on="customer_id", how="left")
    .merge(rev_90d,          on="customer_id", how="left")
    .merge(mktg_features,    on="customer_id", how="left")
)

# ── Derived Features ─────────────────────────────────────────────
feature_matrix["tenure_days"] = (
    ANALYSIS_DATE - pd.to_datetime(feature_matrix["signup_date"])
).dt.days

feature_matrix["purchase_rate"] = np.where(
    feature_matrix["tenure_days"] > 0,
    feature_matrix["frequency"] / (feature_matrix["tenure_days"] / 30),
    0
)

feature_matrix["rev_trend"] = np.where(
    feature_matrix["rev_90d"] > 0,
    feature_matrix["rev_30d"] / (feature_matrix["rev_90d"] / 3),
    np.nan
)

# Fill NaN numeric features with 0 (customers with no transactions get 0)
numeric_cols = feature_matrix.select_dtypes("number").columns
feature_matrix[numeric_cols] = feature_matrix[numeric_cols].fillna(0)

print(f"Feature matrix: {feature_matrix.shape}")
print(f"  {feature_matrix.shape[0]:,} customers × {feature_matrix.shape[1]} features")
```

---

### 26.5 Phase 5 — Final Validation and Documentation

```python
print("\nPhase 5: Final Validation and Documentation")
print("=" * 60)

# Run quality report on final output
missing_final = feature_matrix.isnull().mean() * 100
print("\nFinal missing value rates:")
has_missing = missing_final[missing_final > 0]
if len(has_missing) == 0:
    print("  ✓ No missing values in numeric features")
else:
    for col, pct in has_missing.sort_values(ascending=False).items():
        print(f"  {col:<35} {pct:.1f}%")

# Verify key features are sensible
print("\nFeature sanity checks:")
checks = {
    "recency_days >= 0":           (feature_matrix["recency_days"] >= 0).all(),
    "frequency >= 0":              (feature_matrix["frequency"] >= 0).all(),
    "monetary >= 0":               (feature_matrix["monetary"] >= 0).all(),
    "tenure_days >= 0":            (feature_matrix["tenure_days"] >= 0).all(),
    "No NaN in numeric features":  feature_matrix.select_dtypes("number").notna().all().all(),
}
for check_name, passed in checks.items():
    status = "✓" if passed else "✗ FAILED"
    print(f"  {status} {check_name}")

# Column manifest
print("\nColumn Manifest:")
manifest = pd.DataFrame([
    {"column": col, "dtype": str(feature_matrix[col].dtype),
     "non_null_pct": round((feature_matrix[col].notna().mean() * 100), 1),
     "sample": str(feature_matrix[col].dropna().iloc[0])
               if feature_matrix[col].notna().any() else "—"}
    for col in feature_matrix.columns
])
print(manifest.to_string(index=False))

# Save the feature matrix
os.makedirs("outputs", exist_ok=True)
feature_matrix.to_csv(PROJECT_CONFIG["output"]["path"], index=False)

# Save metadata
meta = {
    "project":           "Customer Churn Prediction — Data Preparation",
    "analysis_date":     ANALYSIS_DATE.isoformat(),
    "generated_at":      pd.Timestamp.now().isoformat(),
    "sources_used":      list(PROJECT_CONFIG["sources"].keys()),
    "n_customers":       len(feature_matrix),
    "n_features":        feature_matrix.shape[1],
    "feature_columns":   list(feature_matrix.columns),
}
import json
with open(PROJECT_CONFIG["output"]["meta"], "w") as f:
    json.dump(meta, f, indent=2, default=str)

print(f"\n✓ Feature matrix saved: {PROJECT_CONFIG['output']['path']}")
print(f"✓ Metadata saved:       {PROJECT_CONFIG['output']['meta']}")
print(f"\nSection 4 complete. Feature matrix ready for Section 5 modeling.")
```

---

### Chapter 26 Summary

This project chapter applied every technique from Section 4 in sequence:

- **Phase 1 (Assessment):** Quality report on each source before any cleaning
- **Phase 2 (Cleaning):** Source-specific pipelines using regex (phone normalization), timezone alignment (Chapter 22), JSON normalization (Chapter 23), and method chaining with logging (Chapter 25)
- **Phase 3 (Integration):** Validated merge with `validate="m:1"`, cross-source consistency checks, and documented handling of orphan records
- **Phase 4 (Features):** RFM features, product category pivots, rolling window revenue features, and marketing attribution features — the customer-level feature matrix that Section 5 consumes
- **Phase 5 (Validation):** Final quality checks, sanity tests, column manifest, and metadata-rich output

The feature matrix produced here — validated, documented, reproducible — is the direct input to Section 5's modeling pipeline.

---

*This completes Section 4: Data Wrangling Deep Dive.*

> **Section 4 Complete.** You have now mastered data wrangling at professional depth: advanced regex for complex string extraction, timezone-aware datetime operations and temporal feature engineering, multi-source integration with schema reconciliation, large-scale processing with chunking and downcasting, and repeatable pipeline design with testing, logging, and version control. The feature matrix you produced in Chapter 26 is ready for the final section of this book.
>
> **Section 5** introduces scikit-learn — the machine learning toolkit that the entire book has been building toward. Every statistical concept from Section 2, every data preparation technique from Sections 3 and 4, and every feature engineering pattern from Chapters 22 and 26 will be applied directly in building, evaluating, and deploying predictive models.

---

*Chapters 25–26 of 26 — Section 4: Data Wrangling Deep Dive*

---

## Appendix D: Regular Expression Quick Reference

### D.1 Character Classes

| Pattern | Matches |
|---|---|
| `[A-Z]` | Any uppercase letter |
| `[a-z]` | Any lowercase letter |
| `[0-9]` or `\d` | Any digit |
| `\w` | Word character: `[A-Za-z0-9_]` |
| `\s` | Whitespace: space, tab, newline |
| `\D`, `\W`, `\S` | Negations of the above |
| `.` | Any character except newline |
| `[^abc]` | Any character NOT in the set |

### D.2 Quantifiers

| Pattern | Meaning |
|---|---|
| `*` | Zero or more (greedy) |
| `+` | One or more (greedy) |
| `?` | Zero or one |
| `{n}` | Exactly n times |
| `{n,m}` | Between n and m times |
| `*?`, `+?` | Lazy (match as little as possible) |

### D.3 Anchors and Groups

| Pattern | Meaning |
|---|---|
| `^` | Start of string |
| `$` | End of string |
| `\b` | Word boundary |
| `(pattern)` | Capturing group |
| `(?:pattern)` | Non-capturing group |
| `(?P<name>pattern)` | Named capturing group |
| `(?=pattern)` | Positive lookahead |
| `(?!pattern)` | Negative lookahead |
| `(?<=pattern)` | Positive lookbehind |

### D.4 Ten Essential Data-Cleaning Patterns

```python
r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"                    # US phone
r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"      # Email
r"\d{5}(?:-\d{4})?"                                          # US ZIP
r"[A-Z]\d[A-Z]\s?\d[A-Z]\d"                                 # Canadian postal
r"[£$€]?\s?[\d,]+(?:\.\d{2})?"                              # Currency amount
r"\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"        # ISO date
r"[A-Z]{2,5}-?\d{4,8}"                                      # Product SKU
r"https?://(?:www\.)?([a-zA-Z0-9\-\.]+\.[a-z]{2,6})"       # URL domain
r"[^a-zA-Z0-9\s]"                                           # Remove punctuation
r"\s+"                                                        # Multiple whitespace
```

---

## Appendix E: Pandas Performance Reference

### Memory Reduction

```python
# Audit memory
df.memory_usage(deep=True).sum() / 1024**2    # Total MB

# Downcast integers
for col in df.select_dtypes("int64").columns:
    df[col] = pd.to_numeric(df[col], downcast="integer")

# Downcast floats
for col in df.select_dtypes("float64").columns:
    df[col] = pd.to_numeric(df[col], downcast="float")

# Low-cardinality strings → categorical
for col in df.select_dtypes("object").columns:
    if df[col].nunique() / len(df) < 0.05:
        df[col] = df[col].astype("category")
```

### Chunked Processing

```python
chunk_results = []
for chunk in pd.read_csv("large_file.csv", chunksize=100_000,
                          dtype={"id": "int32", "amount": "float32"}):
    chunk_agg = chunk.groupby("group")["amount"].sum().reset_index()
    chunk_results.append(chunk_agg)

final = pd.concat(chunk_results).groupby("group")["amount"].sum().reset_index()
```

### Vectorization

```python
# Replace conditional .apply() with np.select
conditions = [df["a"] > 90, df["a"] > 75, df["a"] > 50]
choices    = ["Platinum", "Gold", "Silver"]
df["tier"] = np.select(conditions, choices, default="Bronze")

# Replace loop-based filtering with df.query()
threshold = 5000
result    = df.query("revenue > @threshold and region == 'East'")

# pd.eval() for memory-efficient arithmetic
result = pd.eval("df.quantity * df.unit_price")
```

---

*End of Section 4: Data Wrangling Deep Dive*
*Next: Section 5 — Predictive Modeling with Scikit-learn*
