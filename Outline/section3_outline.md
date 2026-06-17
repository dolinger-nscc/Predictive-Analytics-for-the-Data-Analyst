# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 3: Introduction to Data Wrangling

## Section Overview

Data is never clean. This is not a complaint — it is the defining condition of analytical work. Every dataset you receive from a real system will have inconsistencies, missing values, the wrong structure, values that made sense to the person who entered them but mean nothing to a machine, and columns that need to be combined, split, renamed, or transformed before they are useful.

**Data wrangling** is the discipline of taking raw data and making it analysis-ready. It is the most time-consuming part of a data analyst's work — studies consistently find that 60 to 80 percent of analytical time is spent cleaning and preparing data, not modeling it. It is also the work that most directly determines whether downstream analysis and models produce valid, trustworthy results. A model trained on dirty data produces dirty predictions, and no amount of algorithmic sophistication can compensate for poor data quality at the source.

This section provides a **systematic introduction** to data wrangling using Pandas. It establishes the core workflow: understand the data, identify quality problems, clean them, reshape the structure as needed, combine datasets, and validate the result. Section 4 extends this foundation into more complex and realistic wrangling scenarios — multi-source integration, large-scale pipelines, advanced reshaping, string and datetime manipulation, and repeatable cleaning functions.

The division between the sections is intentional. Section 3 teaches the fundamental operations on datasets that are recognizably structured, even if imperfect. Section 4 applies those operations to data that is genuinely difficult — the kind that requires judgment, iteration, and defensive coding, not just knowing which function to call.

**Prerequisites:** Section 1 (Python fundamentals) and Section 2 (Pandas basics from Chapter 9, descriptive statistics from Chapter 10).

**Tools used in this section:**
- Pandas (primary)
- NumPy (for vectorized operations and masking)
- Matplotlib / Seaborn (for data quality visualization)

---

## Section Learning Objectives

By the end of Section 3, students will be able to:

1. Conduct a systematic data quality assessment, identifying missing values, duplicates, type errors, and inconsistencies
2. Handle missing data using deletion, imputation, and flagging strategies — with documented justification for each decision
3. Detect and resolve duplicate records using Pandas deduplication tools
4. Standardize data types: convert strings to numerics, parse dates, and fix inferred dtype problems
5. Clean and standardize string data: case, whitespace, encoding issues, and category harmonization
6. Merge and join datasets using inner, left, right, and outer joins, and validate join results
7. Concatenate datasets vertically and horizontally with alignment by column name
8. Reshape data between wide and long format using `melt()` and `pivot()`
9. Rename, reorder, and select columns for downstream analysis
10. Document every data transformation decision in a reproducible Jupyter Notebook

---

## Chapter List

---

### Chapter 15: Understanding Your Data — The Quality Assessment

**Purpose:** Establish a systematic, reproducible data quality assessment workflow. Students leave this chapter with a standard protocol they will apply to every new dataset for the rest of the book.

**Chapter number continues from Section 2 (Chapters 8–14).**

#### 15.1 What Data Quality Means

- The five dimensions of data quality: completeness, consistency, accuracy, validity, and timeliness
- Why data quality problems occur: manual entry, system migration, format changes, integration from multiple sources
- The analyst's responsibility: document, decide, and defend every quality decision
- Quality problems vs. legitimate edge cases: not every anomaly is an error

#### 15.2 Structural Inspection

- Shape, column names, and dtypes: the first three checks
- The `.info()` summary: reading non-null counts as a completeness signal
- Detecting columns with wrong dtypes: numeric columns as `object`, boolean columns as `int`
- Detecting unexpected column count: are all expected columns present?
- Example: a realistic multi-column dataset with several embedded quality issues

#### 15.3 Missing Value Analysis

- `df.isnull()`, `df.isnull().sum()`, and `df.isnull().mean()`
- Missing value heatmap: `seaborn.heatmap(df.isnull())` — visualizing patterns of missingness
- Types of missingness: MCAR, MAR, MNAR — and why the distinction matters for handling
- Missingness by group: is data missing systematically in some subgroups but not others?
- The missing value report: a formatted DataFrame summarizing count, percentage, and dtype for every column
- Example: identifying that a column is 40% missing and that missingness correlates with a specific region

#### 15.4 Duplicate Detection

- Exact duplicates: `df.duplicated()` and `df[df.duplicated()]`
- Key-based duplicates: records with the same identifier but different values
- Deduplication strategy: keep first, keep last, keep most complete, flag for review
- `df.drop_duplicates()` with `subset` and `keep` parameters
- Example: a transaction dataset where the same transaction appears multiple times due to system retry logic

#### 15.5 Value Range and Validity Checks

- Numeric range checks: are values within expected bounds?
- Categorical validity: are all values from an expected set?
- Cross-column consistency: if column A has value X, does column B have a compatible value?
- Detecting impossible combinations: a customer with age 150, revenue of -$50,000, a date in the future
- Building a validation report: a structured summary of all detected violations
- Example: checking a sales dataset for negative quantities, future transaction dates, and unrecognized product codes

#### 15.6 A Reusable Data Quality Report Function

- Bringing together sections 15.2–15.5 into a single callable function
- Returns a structured quality report: missing values, duplicate count, dtype issues, range violations
- Designed to be the first function called on every new dataset
- Output formatted for both print and saving to a Markdown or CSV report

> **Forward link:** Every dataset in Sections 4 and 5 will be subjected to this quality assessment before any transformation or modeling. The habit established here is the professional baseline for all subsequent work.

---

### Chapter 16: Handling Missing Data

**Purpose:** Teach the three fundamental strategies for missing data — deletion, imputation, and flagging — with the judgment framework needed to choose the right one.

#### 16.1 The Three Strategies

- **Deletion:** remove rows or columns with missing values — when it is appropriate and when it is dangerous
- **Imputation:** fill missing values with an estimate — statistical, model-based, or domain-knowledge approaches
- **Flagging:** keep the missing value but add a binary indicator column noting its absence
- Why the right strategy depends on: the type of missingness (MCAR/MAR/MNAR), the proportion missing, and the downstream use
- The documentation requirement: every missing value decision must be stated in a Markdown cell

#### 16.2 Row and Column Deletion

- `df.dropna()`: parameters `subset`, `how`, `thresh`
- When to drop rows: MCAR missingness, small proportion missing, the missing variable is the target
- When to drop columns: > 50% missing, no imputation is defensible, column is irrelevant to the analysis
- The danger of listwise deletion: losing too many rows reduces power and may introduce bias
- Example: a customer dataset where dropping rows with missing email address is appropriate, but dropping rows with missing revenue is not

#### 16.3 Simple Imputation

- Mean imputation: `df.fillna(df.mean())`
- Median imputation: `df.fillna(df.median())` — preferred for skewed distributions
- Mode imputation: for categorical columns
- Forward fill and backward fill: `.ffill()`, `.bfill()` — for time series data where the most recent known value is a reasonable estimate
- Constant imputation: filling with 0, "Unknown", or a sentinel value
- Group-specific imputation: filling with the group mean (`.groupby().transform("mean")`) rather than the global mean
- When simple imputation distorts distributions: illustrating the compression of variance
- Example: imputing missing unit prices with the median price for that product category

#### 16.4 Indicator Variables for Missingness

- The case for always adding a missingness indicator: preserving the information that data was missing
- `df["col_was_missing"] = df["col"].isnull().astype(int)`
- When indicators matter for modeling: MNAR data where absence is itself a signal
- Combining imputation and flagging: the safest approach for important features
- Example: a credit score column that is missing only for high-risk customers — the absence is the signal

#### 16.5 A Missing Data Decision Framework

- Flowchart: for each missing column, what is the proportion missing? What type of missingness? Is it a feature or target? What will it be used for?
- Documented decisions: a structured table in the notebook recording column, strategy, and justification for each missing-data decision
- Example: applying the framework to a dataset with five columns each requiring a different strategy

> **Forward link:** scikit-learn's `SimpleImputer` and `KNNImputer` implement the strategies introduced here within the pipeline API. Students who understand the strategy first will know which scikit-learn imputer to reach for and why.

---

### Chapter 17: Type Conversion and Data Standardization

**Purpose:** Teach the most common and consequential data type problems: numeric columns as strings, boolean columns as integers, and inconsistent categorical representations — and how to fix them systematically.

#### 17.1 Why Type Problems Are Pervasive

- How data arrives with wrong types: CSV inference limitations, database export quirks, manual entry
- The consequences of wrong types: operations that fail silently, statistics that are meaningless, models that refuse to fit
- The type audit: checking every column's dtype against what it should be

#### 17.2 String-to-Numeric Conversion

- `pd.to_numeric()` with `errors="coerce"` — the safest conversion approach
- When conversion silently fails: values with currency symbols, commas, percent signs
- The cleaning-then-converting pattern: `.str.replace()` followed by `pd.to_numeric()`
- Identifying conversion failures: comparing non-null count before and after conversion
- Example: a revenue column containing "$4,820.00", "N/A", and "48200" — cleaning and converting all three

#### 17.3 Parsing Dates and Times

- `pd.to_datetime()`: the universal date parsing function
- Common date format strings: `%Y-%m-%d`, `%d/%m/%Y`, `%m-%d-%Y`
- The `errors="coerce"` parameter for non-parseable dates
- Extracting date components: `.dt.year`, `.dt.month`, `.dt.day`, `.dt.dayofweek`, `.dt.quarter`
- Computing time differences: `df["days_since"] = (pd.Timestamp.today() - df["date"]).dt.days`
- Common date pitfalls: ambiguous formats (01/02/2024 — is it January 2nd or February 1st?), mixed formats within a column, timezone issues
- Example: a transaction log with three different date formats in the same column

#### 17.4 Boolean and Binary Columns

- Detecting boolean-as-integer and boolean-as-string columns
- Converting "Yes"/"No", "True"/"False", "1"/"0", "Y"/"N" to proper Python `bool`
- The `.map()` approach for string-to-boolean conversion
- Ensuring downstream compatibility: scikit-learn expects numeric (0/1) not Python `bool` for many operations

#### 17.5 Categorical Dtype

- When to use Pandas `Categorical` dtype
- Memory savings: categorical vs. object for columns with few unique values
- `pd.Categorical()` and `df["col"].astype("category")`
- Ordered categoricals: for ordinal data like satisfaction ratings or size labels
- How categorical dtype affects groupby operations and memory usage
- Example: converting a region column from `object` to `Categorical` and measuring the memory reduction

> **Forward link:** Categorical encoding for machine learning — one-hot encoding and ordinal encoding — is covered in Section 5. The `Categorical` dtype here is the Pandas representation; the scikit-learn encoders transform it into numeric form for model input.

---

### Chapter 18: String Cleaning and Standardization

**Purpose:** Teach systematic string cleaning as a data preparation discipline, covering the most common real-world problems: whitespace, case, encoding issues, and category harmonization.

#### 18.1 The `.str` Accessor Revisited

- Recap of the `.str` accessor from Chapter 9, now used for data quality purposes
- Chaining string operations: the standard cleaning pipeline
- The importance of order: strip before lower before replace

#### 18.2 Whitespace and Case

- Leading, trailing, and internal whitespace: `.str.strip()`, `.str.lstrip()`, `.str.rstrip()`
- Internal multiple spaces: `.str.replace(r"\s+", " ", regex=True)`
- Case standardization: `.str.lower()`, `.str.upper()`, `.str.title()`
- Why case differences cause silent errors: "East" ≠ "east" ≠ "EAST"
- Example: a region column with "  east ", "East", "EAST", and "east " — all meaning the same thing

#### 18.3 Pattern Matching and Replacement

- Literal replacement: `.str.replace("old", "new")`
- Regex replacement: `.str.replace(r"[^\w\s]", "", regex=True)` — removing punctuation
- Extracting substrings: `.str.extract(r"pattern")` with named capture groups
- Splitting strings: `.str.split(pat, expand=True)` to create multiple columns
- Example: splitting a "FirstName LastName" column into two separate columns; extracting a numeric ID from "SKU-4821"

#### 18.4 Encoding and Special Characters

- ASCII vs. UTF-8 vs. Latin-1: why encoding problems appear
- Detecting non-ASCII characters: `.str.contains(r"[^\x00-\x7F]", regex=True)`
- Normalizing accented characters: `unicodedata.normalize("NFKD", ...)`
- Common special characters that cause problems: curly quotes, em-dashes, non-breaking spaces
- Example: a product name column containing "café", "naïve", and "résumé" — normalization for consistent matching

#### 18.5 Category Harmonization

- The misspelling and abbreviation problem: "United States", "US", "U.S.", "USA", "united states"
- Approaches: manual mapping dictionaries, fuzzy matching with `difflib`, lookup tables
- Building a standardization map: a dictionary mapping raw values to canonical values
- Applying with `.map()` and `.replace()`
- Detecting unmapped values: rows where the map produced `NaN`
- Example: standardizing a country name column with 15 variants of the same country

> **Forward link:** Category harmonization is prerequisite to label encoding and one-hot encoding in scikit-learn. A model trained with "US", "U.S.", and "United States" as separate categories will produce three spurious features instead of one.

---

### Chapter 19: Merging and Joining Datasets

**Purpose:** Teach the four join types and the practical judgment needed to apply them correctly, detect problems in join results, and validate that joins produced the expected output.

#### 19.1 Why Joining Matters

- Real data lives in multiple tables: the normalized database model
- The analyst's job: bring the right tables together for the question at hand
- Join types as a decision: what data do I want to keep when records do not match?
- The cost of wrong joins: silent data loss (too restrictive) or silent data duplication (too permissive)

#### 19.2 The Four Join Types

- **Inner join:** keep only rows with matches in both DataFrames
- **Left join:** keep all rows from the left DataFrame; NaN for non-matching right rows
- **Right join:** keep all rows from the right DataFrame; NaN for non-matching left rows
- **Outer (full) join:** keep all rows from both DataFrames; NaN where no match
- Visualizing joins with Venn diagrams
- `pd.merge()`: the `how` parameter, `on`, `left_on`, `right_on`
- Example: merging a transaction table with a customer table and a product table

#### 19.3 Validating Join Results

- The row count check: does the result have the expected number of rows?
- The duplicate risk: one-to-many joins multiply rows — is that intended?
- The `validate` parameter in `pd.merge()`: `"1:1"`, `"1:m"`, `"m:1"`, `"m:m"`
- Detecting key mismatches: rows that did not match and why
- The anti-join pattern: finding records in A that have no match in B
- Example: a customer-transaction join that unexpectedly produces more rows than transactions — diagnosing a one-to-many relationship in the customer table

#### 19.4 Concatenation

- `pd.concat()`: stacking DataFrames vertically (same columns, different rows)
- `pd.concat()` horizontally: joining DataFrames side-by-side (same rows, different columns)
- The `ignore_index` parameter: resetting the row index after vertical concat
- Column alignment: what happens when DataFrames have different columns
- Adding a source column to track which DataFrame each row came from
- Example: concatenating 12 monthly sales files into a single annual DataFrame

#### 19.5 Common Join Problems and Solutions

- **Duplicate keys:** the same key appears multiple times in one table
- **Mismatched key types:** joining an integer key to a string key
- **Case-sensitive key mismatches:** "East" vs. "east" in the join key
- **Whitespace in keys:** "  SKU-1001" ≠ "SKU-1001"
- **NaN keys:** rows where the join key is missing
- The pre-join checklist: validate key uniqueness, dtype alignment, and value cleaning before merging
- Example: diagnosing and fixing a join that produced NaN-filled result rows

> **Forward link:** Joining datasets is central to feature engineering in Section 5 — adding features from lookup tables, aggregating historical behavior, and enriching feature matrices with external reference data all require joins.

---

### Chapter 20: Reshaping Data

**Purpose:** Teach the wide-to-long and long-to-wide transformations that are required whenever data arrives in the wrong structural format for analysis or modeling.

#### 20.1 Wide vs. Long Format

- Wide format: one row per subject, one column per measurement occasion
- Long format: one row per subject-measurement combination
- Which format is "right": depends entirely on the analytical task
- Tidy data principles (Hadley Wickham): each variable is a column, each observation is a row, each value is a cell
- Examples of each format with the same underlying data

#### 20.2 Wide to Long: `pd.melt()`

- `pd.melt()` syntax: `id_vars`, `value_vars`, `var_name`, `value_name`
- When you need long format: time series analysis, Seaborn grouped visualizations, most statistical tests
- Example: a sales table with monthly columns (Jan_revenue, Feb_revenue, ...) melted to a table with month and revenue columns

#### 20.3 Long to Wide: `df.pivot()` and `df.pivot_table()`

- `df.pivot()`: strict pivot — one row per index-column combination, no aggregation
- `df.pivot_table()`: pivot with aggregation for duplicates
- When you need wide format: feature matrices for machine learning, cross-tabulation reports, comparison tables
- Example: a long-format transaction log pivoted to a customer × month revenue matrix for input to a clustering model

#### 20.4 Stacking and Unstacking with MultiIndex

- `df.stack()` and `df.unstack()`: reshaping MultiIndex DataFrames
- When MultiIndex structures arise: after groupby with multiple levels, after pivot operations
- Resetting to a flat index with `.reset_index()`
- Example: flattening a groupby result for export to CSV

#### 20.5 Renaming, Reordering, and Selecting Columns

- `.rename(columns={...})`: renaming individual columns
- `df.columns = [...]`: bulk rename
- Enforcing snake_case column names programmatically
- `.reindex(columns=[...])`: reordering columns to a specified order
- Selecting columns for the analysis: dropping columns that are irrelevant or redundant
- The "column manifest": documenting which columns are kept, renamed, or dropped and why

> **Forward link:** Reshaping and column selection are the final preparation steps before handing data to scikit-learn. The feature matrix X must be wide format (one column per feature), and selecting the right columns is the foundation of feature selection in Section 5.

---

## Section 3 Capstone Project

**"Clean Data, Trustworthy Analysis"**

Students receive a deliberately messy dataset (provided — approximately 800–1,200 rows, 10–15 columns, realistic quality problems across all dimensions covered in the section).

Working in a professional Jupyter Notebook, students will produce a **data wrangling report** that:

1. **Quality assessment** (Chapter 15): A full quality report — missing values with heatmap, duplicate analysis, dtype audit, and range/validity checks. A Markdown summary of every problem found.
2. **Missing data handling** (Chapter 16): A decision table documenting the strategy chosen for each column with missing values, and the code implementing each decision.
3. **Type conversion** (Chapter 17): Correcting all dtype problems: string-to-numeric, date parsing, boolean standardization. A before/after dtype comparison table.
4. **String cleaning** (Chapter 18): Standardizing at least three string columns, with evidence (value counts before and after) that the cleaning worked.
5. **Join** (Chapter 19): Joining the primary dataset with at least one lookup or reference table (provided), validating the join result, and documenting any key mismatches found.
6. **Reshape** (Chapter 20): At least one melt or pivot operation justified by the analytical task.
7. **Final dataset validation**: Running the quality assessment function from Chapter 15 on the cleaned dataset and confirming that all documented problems have been resolved.
8. **Conclusions**: A Markdown section stating what was found, what was done, and what assumptions were made — written for a colleague who will use this cleaned dataset for modeling.

**Deliverable:** A Jupyter Notebook run clean from top to bottom, where the final cell saves the cleaned dataset to a CSV file.

**Assessment focus:** Documentation quality and decision justification are weighted equally with technical correctness. A student who makes a defensible but imperfect cleaning decision and documents it clearly scores higher than one who makes the same decision without explanation.

---

## Section 3 at a Glance

| Chapter | Core Topic | Key Pandas Tools | Forward Link |
|---|---|---|---|
| 15 | Data quality assessment | `.info()`, `.isnull()`, `.duplicated()` | Pre-modeling data validation |
| 16 | Missing data handling | `.fillna()`, `.dropna()`, `.ffill()` | `SimpleImputer`, `KNNImputer` in sklearn |
| 17 | Type conversion | `pd.to_numeric()`, `pd.to_datetime()`, `.astype()` | Feature dtype requirements for sklearn |
| 18 | String cleaning | `.str` accessor, `.map()`, `.replace()` | Label encoding, one-hot encoding |
| 19 | Merging and joining | `pd.merge()`, `pd.concat()` | Feature engineering from multiple tables |
| 20 | Reshaping | `.melt()`, `.pivot()`, `.pivot_table()` | Feature matrix construction |

---

## Appendix C: Pandas Method Quick Reference for Data Wrangling

*A one-page reference of the most-used Pandas methods in this section, organized by task. Added to the growing appendix collection.*

### Missing Values
```python
df.isnull().sum()                    # Count per column
df.isnull().mean() * 100             # Percent per column
df.dropna(subset=["col"], how="any") # Drop rows with missing in col
df["col"].fillna(df["col"].median()) # Median imputation
df["col"].fillna(method="ffill")     # Forward fill
df.isnull().any(axis=1)              # Boolean mask: any missing per row
```

### Duplicates
```python
df.duplicated().sum()                      # Count duplicates
df[df.duplicated(keep=False)]              # Show all duplicate rows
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
df["col"].str.extract(r"(\d+)")
df["col"].str.split(",", expand=True)
df["col"].map(standardization_dict)
```

### Merging and Joining
```python
pd.merge(left, right, on="key", how="left")
pd.merge(left, right, left_on="lid", right_on="rid", how="inner",
         validate="m:1")
pd.concat([df1, df2], ignore_index=True)
pd.concat([df1, df2], axis=1)
```

### Reshaping
```python
df.melt(id_vars=["id"], value_vars=["Jan","Feb"], var_name="month",
        value_name="revenue")
df.pivot(index="id", columns="month", values="revenue")
df.pivot_table(values="rev", index="region", columns="product",
               aggfunc="sum", fill_value=0)
df.rename(columns={"old": "new"})
df.reindex(columns=["col1","col2","col3"])
```

---

*Next: Section 4 — Data Wrangling Deep Dive*
