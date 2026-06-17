# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 4: Data Wrangling Deep Dive

## Section Overview

Section 3 taught you the fundamentals of data wrangling on datasets that were structurally recognizable — messy, but understandable. The problems were solvable with a clear workflow: assess, handle missing values, fix types, clean strings, join, reshape.

Section 4 deals with data that is genuinely difficult. The datasets here arrive from multiple incompatible source systems with conflicting schemas. The string columns contain complex patterns that resist simple cleaning. The date and time fields span timezones and involve interval arithmetic. The files are large enough that naive approaches run out of memory. The problems are not just technical — they require judgment, iteration, and defensive design.

This section also addresses a problem that Section 3 deliberately deferred: **repeatability**. The cleaning code from Section 3 was written as a linear pipeline in a notebook. That is appropriate for initial exploration. But when the same dataset arrives next month — slightly changed, with new edge cases — you need to rerun the same cleaning logic reliably. This section teaches you to design cleaning pipelines that are modular, testable, and version-controlled.

The division between Section 3 and Section 4 is this: Section 3 taught you *how* to wrangle. Section 4 teaches you to wrangle *well* — at the depth and standard that professional analytical work requires.

**Prerequisites:** Section 3 complete. All of Section 1 (Python) and Chapter 9 (Pandas).

**Tools introduced or extended in this section:**
- Pandas (advanced: window functions, method chaining, query, eval, memory optimization)
- `re` (Python regular expressions — full depth)
- `datetime` and `pytz` / `zoneinfo` (timezone-aware datetime operations)
- `openpyxl` / `xlrd` (Excel file reading)
- Chunked file reading for large datasets
- `functools`, `itertools` (for pipeline construction)

---

## Section Learning Objectives

By the end of Section 4, students will be able to:

1. Apply advanced regular expressions to extract structured data from complex string patterns
2. Perform timezone-aware datetime operations and compute business-day-adjusted intervals
3. Read, clean, and integrate data from Excel files with complex multi-sheet structures
4. Process large CSV and JSON files in chunks to avoid memory exhaustion
5. Apply window functions (rolling, expanding, shift) for time-series feature engineering
6. Use Pandas method chaining with `.pipe()` to build readable, composable pipelines
7. Write modular, testable cleaning functions with comprehensive input validation
8. Detect and resolve schema conflicts when integrating data from multiple source systems
9. Build a repeatable, version-aware data preparation pipeline
10. Apply performance optimization techniques to speed up Pandas operations on large datasets

---

## Chapter List

---

### Chapter 21: Advanced String Operations and Regular Expressions

**Purpose:** Develop full regex fluency for the string extraction, validation, and transformation tasks that simple `.str` methods cannot handle.

**Chapter number continues from Section 3 (Chapters 15–20).**

#### 21.1 Why Regular Expressions Matter for Data Work

- What regex can do that `.str.replace()` and `.str.contains()` cannot
- The cost of writing bad regex: false positives, silent failures, catastrophic backtracking
- The regex testing workflow: always test on a sample before applying to the full column
- Tools: `re` module, Python `re.compile()`, online testers (regex101.com)

#### 21.2 Regex Fundamentals Review

- Character classes: `[A-Z]`, `[0-9]`, `\d`, `\w`, `\s` and their negations
- Quantifiers: `*`, `+`, `?`, `{n}`, `{n,m}` — greedy vs. lazy
- Anchors: `^`, `$`, `\b` (word boundary)
- Groups: `()` for capturing, `(?:)` for non-capturing, `(?P<name>)` for named
- Alternation: `|`
- Lookahead and lookbehind: `(?=...)`, `(?!...)`, `(?<=...)`, `(?<!...)`

#### 21.3 Extraction Patterns for Common Data Types

- **Phone numbers:** normalizing US and international formats to E.164
- **Email addresses:** validation and domain extraction
- **Postal codes:** country-specific patterns (US ZIP, UK postcode, Canadian postal code)
- **Currency amounts:** handling `$`, `€`, `£`, comma/period conventions
- **Product codes and SKUs:** variable-format identifier extraction
- **URLs:** extracting domain, path, and query parameters
- Example: a contact records table with phone numbers in 12 different formats

#### 21.4 Multi-Pattern Column Parsing

- When a single column contains values in multiple formats (heterogeneous column problem)
- Strategy: classify each value's format type first, then apply format-specific parsing
- Using `pd.Series.apply()` with a dispatcher function
- Building a parsing pipeline that is transparent about which format matched each value
- Example: a date column that contains ISO dates, US dates, relative dates ("last Tuesday"), and free text descriptions

#### 21.5 Regex for Data Validation

- Using regex to flag invalid values (not just extract from valid ones)
- Validation vs. cleaning: when to reject, when to fix, when to flag
- Building a regex-based validation report
- The defensive approach: extract into staging columns, validate, then overwrite
- Example: validating email addresses, phone numbers, and postal codes in a CRM export

#### 21.6 Performance: Compiled Patterns and Vectorized Alternatives

- `re.compile()` for patterns used repeatedly — when it matters and when it doesn't
- When to use `.str` methods vs. `re` module directly
- Avoiding catastrophic backtracking in patterns applied to large datasets
- Profiling regex performance with `%timeit`

> **Forward link:** Regex is used in text feature engineering for NLP preprocessing in Section 5, and in building reusable validation functions for the cleaning pipeline in Chapter 24.

---

### Chapter 22: Advanced Datetime Operations

**Purpose:** Handle the full complexity of real-world datetime data: timezone conversion, business-day arithmetic, period-based aggregation, and time-series resampling.

#### 22.1 The Datetime Hierarchy in Python and Pandas

- Python `datetime` vs. Pandas `Timestamp` vs. NumPy `datetime64`
- When each type appears and how to convert between them
- Timezone-naive vs. timezone-aware datetimes — the source of most datetime bugs
- The `pytz` library (legacy) vs. `zoneinfo` (Python 3.9+) for timezone definitions

#### 22.2 Timezone-Aware Operations

- Localizing a naive datetime: `.dt.tz_localize("America/New_York")`
- Converting between timezones: `.dt.tz_convert("UTC")`, `.dt.tz_convert("Europe/London")`
- The UTC-first pattern: always store in UTC, convert to local time for display
- Daylight saving time edge cases: the ambiguous hour and the non-existent hour
- Example: a global transaction dataset where timestamps from three regions need to be aligned to UTC

#### 22.3 Business Day Arithmetic

- `pd.offsets.BDay()` — adding and subtracting business days
- `np.busday_count()` — counting business days between two dates
- Custom business day calendars: excluding holidays with `CustomBusinessDay`
- Computing SLA compliance: "was this resolved within 5 business days of the request?"
- Example: a support ticket dataset where response-time SLA is measured in business hours

#### 22.4 Time-Series Resampling and Aggregation

- `df.resample()`: groupby for time-series data — aggregating to a different frequency
- Upsampling (filling gaps) vs. downsampling (aggregating to coarser intervals)
- Frequency aliases: `"D"` (daily), `"W"` (weekly), `"MS"` (month start), `"QS"` (quarter start)
- Forward-filling gaps after upsampling
- Example: converting daily transaction data to weekly and monthly aggregates for trend analysis

#### 22.5 Rolling and Expanding Window Functions

- `df.rolling(window)`: compute statistics over a sliding window
- `df.expanding()`: compute cumulative statistics from the beginning of the series
- `df.shift(n)`: lag a column by n periods — the lag feature pattern
- Common window statistics: `.mean()`, `.sum()`, `.std()`, `.min()`, `.max()`
- Example: computing 7-day rolling average revenue, 30-day rolling standard deviation, and month-over-month lag for a daily sales series

#### 22.6 Datetime Feature Engineering

- Extracting cyclical features: day of week, month, hour — as sine/cosine encodings for ML
- Holiday indicators: using `holidays` library to flag national holidays
- Days since a reference event: customer tenure, product age, days since last purchase
- Season extraction from dates
- Example: building a full set of datetime features for a customer churn prediction model

> **Forward link:** Rolling window features and lag features are standard inputs to time-series forecasting models. Datetime features (cyclical encodings, holiday flags) appear directly in the feature engineering pipeline for the models in Section 5.

---

### Chapter 23: Working with Excel and Multi-Source Data

**Purpose:** Handle the practical complexity of Excel files and multi-source integration — the most common real-world data delivery formats that introduce schema conflicts and structural inconsistencies.

#### 23.1 Reading Excel Files

- `pd.read_excel()`: key parameters — `sheet_name`, `header`, `skiprows`, `usecols`, `dtype`
- Reading all sheets: `sheet_name=None` returns a dictionary of DataFrames
- Multi-row headers: reading and flattening complex header structures
- Reading tables that do not start at row 1 (common in corporate Excel exports)
- `openpyxl` for reading workbook metadata: sheet names, named ranges, cell comments
- Example: a financial report workbook with 12 monthly sheets, each with a different layout

#### 23.2 Handling Schema Conflicts in Multi-Source Data

- What schema conflicts look like: same column, different names; same concept, different encoding; same time period, different granularity
- The schema reconciliation workflow: catalogue, compare, decide, document
- Building a schema mapping table
- Handling conflicting column types across sources
- Example: integrating CRM data (CSV), ERP data (Excel), and marketing data (JSON) that all contain customer information with different field names and conventions

#### 23.3 Reading JSON and Semi-Structured Data

- `pd.read_json()`: basic JSON reading
- Nested JSON: `pd.json_normalize()` for flattening nested structures
- JSON Lines format (NDJSON): one JSON object per line
- Handling missing keys in nested JSON records
- Example: a REST API response with deeply nested customer records

#### 23.4 The Schema Registry Pattern

- Maintaining a documented registry of all source schemas and their mappings
- Using a schema registry to validate incoming data against expected structure
- Version control for schemas: detecting when a source system has changed its format
- Example: building a simple schema registry for a three-source integration pipeline

#### 23.5 Producing a Unified, Validated Dataset

- The integration pipeline: read each source, apply source-specific cleaning, map to canonical schema, validate, concatenate
- Cross-source consistency checks: does every customer in the transaction data appear in the CRM?
- The integration quality report: a structured summary of what was found in each source and how it was reconciled
- Saving the integrated dataset with metadata: source files, extraction timestamps, row counts

> **Forward link:** Multi-source integration is the standard entry point for real-world ML projects. The unified dataset produced in this chapter becomes the training data for Section 5.

---

### Chapter 24: Large-Scale Data Processing

**Purpose:** Teach the techniques that make Pandas practical at scale — chunked reading, memory optimization, and vectorized alternatives to loops.

#### 24.1 When Pandas Struggles

- The memory model: Pandas loads the entire dataset into RAM
- Signs that you have a memory problem: swapping, OOM errors, kernel restarts
- The options: chunked reading, data type optimization, sampling for development
- Profiling memory usage: `df.memory_usage(deep=True)`, `df.info(memory_usage="deep")`

#### 24.2 Chunked File Reading

- `pd.read_csv(chunksize=N)` returns a `TextFileReader` iterator
- Processing each chunk: filter, aggregate, and accumulate results
- The chunk-and-accumulate pattern: processing 5 million rows without loading them all
- Concatenating chunk-level results into a final summary
- Example: processing a 10-million-row log file to compute daily totals

#### 24.3 Memory Optimization Through Dtype Downcasting

- Integer downcasting: `int64` → `int32` → `int16` → `int8` where range allows
- Float downcasting: `float64` → `float32` for ML features (sufficient precision)
- Categorical dtype for low-cardinality string columns (revisited from Chapter 17)
- `pd.to_numeric(downcast="integer")` and `pd.to_numeric(downcast="float")`
- Example: reducing a 2 GB DataFrame to 400 MB through systematic downcasting

#### 24.4 Vectorized Operations and Performance Anti-Patterns

- The three performance anti-patterns: `.iterrows()`, `.itertuples()` (in loops), and `.apply()` with complex functions
- Vectorized replacements for each anti-pattern
- `np.where()` and `np.select()` as vectorized if/elif/else
- `pd.eval()` and `df.query()` for fast in-memory filtering
- Profiling with `%timeit` and `%time`
- Benchmark: loop vs. apply vs. vectorized operation on 1 million rows

#### 24.5 Parallel Processing with Pandas

- Python's GIL and why multiprocessing is required (not multithreading) for CPU-bound Pandas work
- `multiprocessing.Pool` with `starmap` for parallelizing chunk processing
- When to split by file vs. by row range
- Brief introduction to Dask for datasets that exceed RAM
- Example: parallel processing of 50 monthly CSV files

> **Forward link:** Memory-efficient dtype selection from this chapter directly affects scikit-learn model training time. A `float32` feature matrix uses half the memory of `float64` and trains significantly faster on large datasets.

---

### Chapter 25: Building Repeatable Wrangling Pipelines

**Purpose:** Transform ad-hoc cleaning notebooks into modular, testable, version-controlled data preparation pipelines.

#### 25.1 The Problem with Notebook-First Pipelines

- Why linear notebooks are brittle: order-dependent cells, global state, no tests
- The progression: notebook → functions → module → pipeline
- What a production pipeline looks like vs. what an exploratory notebook looks like
- The goal: a pipeline that can be rerun on next month's data with a single command

#### 25.2 Method Chaining with `.pipe()`

- `.pipe(func)`: apply a function to a DataFrame inside a chain
- Writing chainable cleaning functions: functions that accept and return a DataFrame
- The `(df.pipe(step1).pipe(step2).pipe(step3))` pattern
- Adding logging and progress tracking to chain steps
- Example: a complete cleaning pipeline expressed as a single chained expression

#### 25.3 Writing Modular, Testable Cleaning Functions

- The single-responsibility principle for cleaning functions: one function, one task
- Input validation: asserting expected columns, dtypes, and value ranges before processing
- Informative error messages: what went wrong, which column, what was found vs. expected
- Return consistency: always return a DataFrame of the same shape (unless explicitly dropping rows)
- Writing unit tests for cleaning functions with `pytest` or plain `assert` statements

#### 25.4 Configuration-Driven Pipelines

- Separating configuration from logic: pipeline behavior defined by a config dict or YAML file
- Why configuration-driven design matters: the same pipeline runs on different source files without code changes
- Validating the config before running the pipeline
- Example: a config file that specifies source files, cleaning rules, join keys, and output columns for a monthly integration pipeline

#### 25.5 Logging, Auditing, and Run Reports

- Adding logging to pipeline steps: Python `logging` module vs. print statements
- The audit trail: recording what each step did, how many rows were affected, and when
- Generating an automated run report: a Markdown or HTML document summarizing each pipeline run
- Saving pipeline metadata alongside the output: source files, timestamps, row counts, schema version
- Example: a pipeline that produces a data quality report alongside the cleaned output, automatically

#### 25.6 Version Control for Data Pipelines

- What to version-control: pipeline code, configuration, schema registry, run logs
- What not to version-control: raw data files (use DVC or similar for data versioning)
- Using Git commit messages and tags to document pipeline versions
- The changelog pattern: documenting what changed between pipeline versions
- Brief introduction to DVC (Data Version Control) for tracking dataset versions

> **Forward link:** The pipeline architecture in this chapter is the foundation for the scikit-learn `Pipeline` object in Section 5. The same design principles — modular steps, configuration-driven behavior, fit-on-train-transform-on-test separation — apply directly to ML pipelines.

---

### Chapter 26: A Complete Real-World Wrangling Project

**Purpose:** Apply all of Section 4 (and Section 3 as foundation) to a complete, realistic data preparation project that mirrors what an analyst encounters in professional practice.

#### 26.1 Project Overview and Data Description

- A realistic multi-source dataset: CRM export (Excel), transaction log (large CSV), product catalogue (JSON), marketing attribution (CSV with non-standard encoding)
- Each source has deliberate, realistic problems: schema inconsistencies, missing keys, format variations, large file size, timezone issues
- The analytical goal: produce a unified customer-level feature dataset for a churn prediction model
- Success criteria: a validated, schema-conformant, documented output file ready for Section 5

#### 26.2 Phase 1 — Source Assessment

- Quality assessment on each source independently using the Chapter 15 report function
- Schema comparison: what are the field names, types, and cardinalities in each source?
- The integration plan: which fields are shared identifiers? Which fields appear in only one source? How will conflicts be resolved?
- Deliverable: a source assessment document in Markdown

#### 26.3 Phase 2 — Source-Specific Cleaning

- Applying source-specific cleaning pipelines:
  - CRM Excel: multi-row header handling, sheet consolidation, string cleaning
  - Transaction CSV: chunked reading, dtype optimization, datetime timezone alignment
  - Product JSON: nested JSON normalization, missing key handling
  - Marketing CSV: encoding detection, regex extraction of campaign codes
- Each pipeline uses the `.pipe()` method chaining pattern from Chapter 25
- Deliverable: four clean, typed, validated DataFrames

#### 26.4 Phase 3 — Integration and Validation

- Joining all four sources into a unified customer-level table
- Running the pre-join checklist from Chapter 19 before each merge
- Cross-source validation: counts, coverage, and consistency checks
- Handling integration failures gracefully: rows that cannot be reconciled are flagged, not dropped silently
- Deliverable: a unified DataFrame with a documented reconciliation log

#### 26.5 Phase 4 — Feature Construction

- Building the final feature matrix for Section 5:
  - Customer-level aggregates: recency, frequency, monetary value (RFM features)
  - Rolling window features from the transaction history
  - Datetime-derived features: tenure, days since last purchase, purchase frequency
  - Product mix features: revenue share by category, category diversity score
  - Missing value indicator columns for important features
- Deliverable: a wide-format feature matrix, one row per customer

#### 26.6 Phase 5 — Final Validation and Documentation

- Running `data_quality_report()` on the final feature matrix
- Verifying: no unexpected missing values, all dtypes correct, value ranges valid
- Producing the column manifest: every feature documented with name, type, description, and derivation
- Saving the output with metadata: source versions, processing timestamp, row and column counts
- Deliverable: a validated output file and a complete data preparation notebook

> **Forward link:** The feature matrix produced in this chapter is the direct input to Section 5. Every column in the manifest corresponds to a feature that will be evaluated, selected, transformed, and used to train a predictive model.

---

## Section 4 Capstone Project

**"From Raw Sources to Model-Ready Data"**

The Section 4 capstone is integrated into Chapter 26 — the entire chapter is the capstone. Students produce a complete data preparation project with:

1. A source assessment document
2. Source-specific cleaning pipelines using method chaining
3. A validated, integrated dataset
4. A customer-level feature matrix
5. A final quality report
6. A column manifest

**Assessment criteria:**
- Pipeline is modular (functions, not inline code) and rerunnable from top to bottom
- All schema decisions are documented and justified
- The output passes all quality checks from the Chapter 15 report function
- The column manifest is complete and accurate
- The notebook follows all standards from Chapter 7

---

## Section 4 at a Glance

| Chapter | Core Topic | Key Tools | Forward Link to ML |
|---|---|---|---|
| 21 | Advanced regex | `re`, `.str.extract()` | Text feature engineering, validation |
| 22 | Advanced datetime | `.dt`, `pd.offsets`, `.resample()`, `.rolling()` | Time-series features, lag features |
| 23 | Excel and multi-source | `pd.read_excel()`, `pd.json_normalize()` | Data ingestion for real ML projects |
| 24 | Large-scale processing | Chunked reading, downcasting, vectorization | Memory-efficient feature matrices |
| 25 | Repeatable pipelines | `.pipe()`, `pytest`, config-driven design | scikit-learn `Pipeline` object |
| 26 | Complete wrangling project | All of the above | Direct input to Section 5 |

---

## Appendix D: Regular Expression Quick Reference

*A one-page regex reference covering the syntax patterns used in Chapter 21: character classes, quantifiers, anchors, groups, and the ten most useful data-cleaning patterns with examples.*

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
| `*?`, `+?` | Lazy versions (match as little as possible) |

### D.3 Anchors and Boundaries

| Pattern | Meaning |
|---|---|
| `^` | Start of string (or line with `re.MULTILINE`) |
| `$` | End of string (or line) |
| `\b` | Word boundary |
| `\A` | Absolute start of string |
| `\Z` | Absolute end of string |

### D.4 Groups

| Pattern | Meaning |
|---|---|
| `(pattern)` | Capturing group — captured in result |
| `(?:pattern)` | Non-capturing group — groups without capturing |
| `(?P<name>pattern)` | Named capturing group — accessed by name |
| `(?=pattern)` | Positive lookahead |
| `(?!pattern)` | Negative lookahead |
| `(?<=pattern)` | Positive lookbehind |
| `(?<!pattern)` | Negative lookbehind |

### D.5 Ten Essential Data-Cleaning Patterns

```python
# 1. US phone number — normalize to digits only
r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}"

# 2. Email address — basic validation
r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"

# 3. US ZIP code (5 or 9 digit)
r"\d{5}(?:-\d{4})?"

# 4. Canadian postal code
r"[A-Z]\d[A-Z]\s?\d[A-Z]\d"

# 5. Currency amount — handles $, €, £, commas, decimals
r"[£$€]?\s?[\d,]+(?:\.\d{2})?"

# 6. ISO date (YYYY-MM-DD)
r"\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"

# 7. Product SKU — alphanumeric with optional hyphen separator
r"[A-Z]{2,5}-?\d{4,8}"

# 8. URL — extract domain
r"https?://(?:www\.)?([a-zA-Z0-9\-\.]+\.[a-z]{2,6})"

# 9. Remove all non-alphanumeric characters (keep spaces)
r"[^a-zA-Z0-9\s]"

# 10. Normalize multiple whitespace to single space
r"\s+"
```

### D.6 Common `.str` Accessor Methods with Regex

```python
# Test if pattern matches (returns bool Series)
series.str.contains(r"pattern", na=False, regex=True)

# Extract first match of a group
series.str.extract(r"(?P<field>pattern)")

# Extract ALL non-overlapping matches as a list
series.str.findall(r"pattern")

# Replace pattern with string
series.str.replace(r"pattern", "replacement", regex=True)

# Count occurrences of pattern
series.str.count(r"pattern")

# Split on pattern
series.str.split(r"pattern", expand=True)

# Test if full string matches pattern
series.str.fullmatch(r"^pattern$")
```

---

## Appendix E: Pandas Performance Reference

*A reference for the performance techniques introduced in Chapter 24, organized by problem type.*

### Memory Reduction Techniques

```python
# Audit memory usage
df.memory_usage(deep=True).sum() / 1024**2    # Total MB
df.memory_usage(deep=True)                     # Per column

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

### Chunked Processing Template

```python
import pandas as pd

chunk_results = []
for chunk in pd.read_csv("large_file.csv", chunksize=100_000):
    # Apply per-chunk processing
    chunk_clean = chunk.dropna(subset=["key_col"])
    chunk_agg   = chunk_clean.groupby("group_col")["value"].sum()
    chunk_results.append(chunk_agg)

# Combine and re-aggregate
final = pd.concat(chunk_results).groupby(level=0).sum()
```

### Vectorization vs. Loop Comparison

```python
# SLOW — loop with .iterrows()
for idx, row in df.iterrows():
    df.loc[idx, "result"] = complex_function(row["a"], row["b"])

# FASTER — .apply()
df["result"] = df.apply(lambda row: complex_function(row["a"], row["b"]), axis=1)

# FASTEST — vectorized with np.where / np.select
df["result"] = np.where(df["a"] > 0, df["a"] * df["b"], 0)

# For complex multi-condition logic: np.select
conditions = [df["a"] > 100, df["a"] > 50, df["a"] > 0]
choices    = ["High", "Medium", "Low"]
df["tier"] = np.select(conditions, choices, default="Zero")
```

---

*Next: Section 5 — Predictive Modeling with Scikit-learn*
