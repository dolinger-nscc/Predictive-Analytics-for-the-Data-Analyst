# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 1: Python for Data Analysts

## Chapter 7: Python Style and Best Practices for Data Work

### Learning Objectives

By the end of this chapter, you will be able to:

1. Apply the key rules of PEP 8 to write consistently styled Python code
2. Distinguish between inline comments and docstrings and use each appropriately
3. Recognize over-commented and under-commented code and find the right balance
4. Structure a Jupyter Notebook as a professional analytical document
5. Use markdown cells to write the narrative that connects code to insight
6. Read a Python traceback and identify the error, location, and likely cause
7. Apply systematic debugging strategies using `print()`, variable inspection, and Jupyter tools
8. Avoid the most common Python mistakes made by new data analysts

---

### Introduction

The first six chapters of this section taught you Python as a technical skill: how to write code that runs correctly. This chapter teaches Python as a professional practice: how to write code that other people — including your future self — can read, understand, and trust.

This distinction matters more in analytical work than in almost any other programming context. A web application's code is largely hidden from its users. A data analysis is different: it is a document as much as a program. A Jupyter Notebook gets shared with managers, reviewed by colleagues, submitted for grading, and revisited months later to answer a follow-up question. If the code is unclear, the analysis cannot be validated. If the notebook is disorganized, the story is lost.

The best data analysts write code the way good writers write prose: with clarity, economy, and consideration for the reader. This chapter is about developing that habit.

There is also a pragmatic chapter within this chapter: debugging. Every analyst, from beginner to expert, writes code that does not work on the first try. What separates efficient analysts from frustrated ones is not whether their code has bugs — it is how quickly and systematically they find and fix them. Section 7.4 gives you a concrete, reliable debugging approach.

---

### 7.1 PEP 8: The Python Style Guide

**PEP 8** (Python Enhancement Proposal 8) is the official style guide for Python code. It was written by Python's creator, Guido van Rossum, and defines conventions for formatting Python code so that it is consistently readable across the entire Python community.

Following PEP 8 does not make your code run faster or more correctly. But it makes your code immediately familiar to any Python reader, signals professionalism, and reduces the mental overhead of reading code that someone else wrote — or that you wrote six months ago.

The full PEP 8 document is available at [https://peps.python.org/pep-0008/](https://peps.python.org/pep-0008/). What follows are the rules you will apply most frequently in analytical work.

#### Indentation: Four Spaces

Use four spaces per indentation level. Do not use tabs. Most text editors and Jupyter Notebook convert Tab keypresses to four spaces automatically, but it is worth verifying your editor's settings.

```python
# Correct — 4 spaces
def classify_customer(spend):
    if spend >= 10000:
        return "Gold"
    else:
        return "Standard"

# Wrong — 2 spaces (inconsistent with community standard)
def classify_customer(spend):
  if spend >= 10000:
    return "Gold"
  else:
    return "Standard"
```

#### Line Length: 79 Characters

PEP 8 recommends keeping lines to a maximum of 79 characters. This ensures code is readable on any screen and in side-by-side diff views. Most editors display a vertical guide line at column 79.

When a line is too long, break it using parentheses (Python allows implicit continuation inside any open bracket):

```python
# Too long — hard to read without scrolling
result = some_function(argument_one, argument_two, argument_three, argument_four, argument_five)

# Correct — broken across lines with implicit continuation
result = some_function(
    argument_one,
    argument_two,
    argument_three,
    argument_four,
    argument_five
)
```

Long boolean expressions, function definitions, and import statements are all broken the same way:

```python
# Long conditional broken across lines
if (customer_is_active and
        annual_spend >= 10000 and
        region in ("East", "West") and
        months_since_purchase <= 6):
    tier = "Priority Gold"
```

#### Blank Lines

Blank lines separate logical sections of code and make its structure visible:

- **Two blank lines** before and after top-level function and class definitions
- **One blank line** between methods inside a class, or between logical sections inside a function
- **No trailing whitespace** at the end of lines

```python
import os
import csv


def load_data(filepath):
    """Load sales data from a CSV file."""
    # ... implementation ...
    pass


def process_data(records):
    """Clean and enrich sales records."""
    # ... implementation ...
    pass


def write_output(summary, output_path):
    """Write summary results to a CSV file."""
    # ... implementation ...
    pass


# Script entry point
records = load_data("data/sales_2024.csv")
processed = process_data(records)
write_output(processed, "outputs/summary.csv")
```

Two blank lines between each function definition make the module structure immediately scannable.

#### Naming Conventions

PEP 8 specifies different naming styles for different kinds of identifiers:

| Kind | Convention | Example |
|---|---|---|
| Variables | `snake_case` | `annual_spend`, `region_name` |
| Functions | `snake_case` | `load_data()`, `classify_customer()` |
| Constants | `UPPER_SNAKE_CASE` | `TAX_RATE`, `MAX_RETRIES` |
| Classes | `PascalCase` | `SalesRecord`, `CustomerProfile` |
| Private/internal | Leading underscore | `_helper_function()` |

For the analytical work in this book, variables and functions (`snake_case`) and constants (`UPPER_SNAKE_CASE`) are the most relevant.

#### Imports

Imports belong at the top of a notebook or script, before any other code. Group them in this order, with a blank line between each group:

1. Standard library imports (`os`, `csv`, `math`)
2. Third-party library imports (`numpy`, `pandas`, `sklearn`)
3. Local imports (your own modules)

```python
# Standard library
import os
import csv
from datetime import datetime

# Third-party
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Local
from analytics_utils import load_csv_safe, safe_float
```

Never use wildcard imports (`from os import *`) in data science code. They pollute the namespace with unknown names, making it impossible to tell where a function came from.

#### Spacing Around Operators

```python
# Correct
x = 10
y = x + 5
revenue_per_unit = total_revenue / units_sold

# Wrong — no spaces
x=10
y=x+5
revenue_per_unit=total_revenue/units_sold

# Exception — no spaces around = in keyword arguments
result = percentage_change(old_value=48000, new_value=52300)
```

#### Automated Style Tools

Two tools enforce PEP 8 automatically:

**`flake8`** is a linter — it reads your code without running it and reports every PEP 8 violation with a line number and description. Install it with:

```bash
pip install flake8
```

Run it on a Python file:

```bash
flake8 my_analysis.py
```

**`black`** is an opinionated auto-formatter — it rewrites your code to conform to a consistent style automatically. Run it and your file is formatted:

```bash
pip install black
black my_analysis.py
```

`black` is particularly useful for notebooks. The Jupyter extension `nb-black` formats entire notebooks automatically. Both tools are worth installing early and using routinely.

> **A note on style in notebooks:** Jupyter Notebooks are less amenable to linting than plain Python files, because the notebook format mixes code with metadata. For now, apply PEP 8 conventions manually as you write. When your work moves to production scripts (`.py` files), run `flake8` and `black` as part of your regular workflow.

---

### 7.2 Commenting and Documentation

Comments and docstrings are how you communicate intent — not just to colleagues, but to yourself when you return to code weeks or months later.

#### Inline Comments

An inline comment begins with `#` and appears either on its own line or at the end of a code line. It should explain **why**, not **what** — the code itself already shows what it does; the comment should explain the reasoning behind it.

```python
# Poor comment — restates what the code already says
total = sum(monthly_sales)    # Sum the monthly_sales list

# Better comment — explains why this matters
total = sum(monthly_sales)    # Denominator for market share calculation below

# Poor comment — explains obvious syntax
for i in range(len(records)):    # Loop through each record

# Better — if you need to explain a loop, explain the business logic
# Process each transaction record; skip refunds handled separately below
for record in transaction_records:
    ...
```

**What deserves a comment:**

- Business rules and thresholds (`# Platinum tier requires spend >= 20000 per Q3 policy`)
- Non-obvious algorithmic choices (`# Winsorize at 99th percentile to reduce outlier influence`)
- Workarounds for known data quality issues (`# Source system encodes missing values as -999`)
- Explanations of external dependencies (`# Rate from Bank of Canada 2024-01-15`)

**What does not need a comment:**

- Code that reads clearly on its own
- Restating what a function name or variable name already says
- Commented-out code left in for "just in case" — use version control instead

#### Docstrings

Docstrings (covered in Chapter 5) are the formal documentation attached to functions, classes, and modules. They differ from inline comments in a critical way: they are accessible at runtime through `help()` and the `?` operator, making them part of the program's interface rather than just a note to the reader.

Every function you write should have at minimum a one-line docstring. Functions that are part of shared code or pipelines that will run unattended should have full NumPy-style docstrings.

```python
# Minimum acceptable docstring
def quarterly_total(monthly_values):
    """Return the sum of a list of monthly values for one quarter."""
    return sum(monthly_values)


# Full docstring for a shared pipeline function
def normalize_revenue(values, method="min-max"):
    """
    Normalize a list of revenue values to a [0, 1] scale.

    Parameters
    ----------
    values : list of float
        The revenue values to normalize. Must contain at least two elements.
    method : str, optional
        Normalization method. One of 'min-max' or 'z-score'. Default is 'min-max'.

    Returns
    -------
    list of float
        Normalized values on a [0, 1] scale (for 'min-max') or in standard
        deviation units from the mean (for 'z-score').

    Raises
    ------
    ValueError
        If `method` is not recognized, or if `values` has fewer than 2 elements.

    Examples
    --------
    >>> normalize_revenue([100, 200, 300, 400])
    [0.0, 0.333..., 0.666..., 1.0]
    """
    if len(values) < 2:
        raise ValueError("At least 2 values required for normalization.")

    if method == "min-max":
        min_v, max_v = min(values), max(values)
        if max_v == min_v:
            raise ValueError("Cannot normalize: all values are identical.")
        return [(v - min_v) / (max_v - min_v) for v in values]

    elif method == "z-score":
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        std_dev = variance ** 0.5
        if std_dev == 0:
            raise ValueError("Cannot normalize: standard deviation is zero.")
        return [(v - mean) / std_dev for v in values]

    else:
        raise ValueError(f"Unknown method: '{method}'. Use 'min-max' or 'z-score'.")
```

#### Notebook Markdown Cells as Analytical Narrative

Jupyter Notebooks have a feature no plain Python script has: the ability to intersperse code with rich formatted text. This is the feature that transforms a notebook from a collection of scripts into a readable analytical document.

A Markdown cell can contain:

- Section headings (`# Heading`, `## Subheading`)
- Prose explaining the analytical question, approach, and findings
- Bullet-point summaries of key observations
- LaTeX mathematical notation for formulas
- Tables, images, and links

The best Jupyter Notebooks read like a report that happens to contain executable code. A reader should be able to read the Markdown cells alone and understand what was done and why, then examine the code cells for the technical detail.

```markdown
## Regional Revenue Analysis

We examine revenue by region for Q1 2024, focusing on three questions:

1. Which region generated the highest total revenue?
2. Which region had the highest revenue per transaction?
3. Are there regions that are significantly under-performing relative to their
   transaction volume?

The data covers 847 transactions across four regions. Refunds and cancelled
transactions have been excluded from all calculations below.
```

The code cells that follow this Markdown cell should be clean and focused. The Markdown does the explaining; the code does the computing.

---

### 7.3 Organizing a Jupyter Notebook for Analysis

A well-organized notebook is both a technical artifact and a communication tool. It should be reproducible (running all cells from top to bottom produces the same results every time), readable (a colleague can understand the analysis without asking you to explain it), and maintainable (updating the data source or modifying a threshold does not require hunting through dozens of cells).

#### The Standard Notebook Structure

Here is a recommended structure that works for most analytical notebooks:

```
1. Title and Metadata
   - H1 heading with the analysis title
   - Author, date, version, purpose (1-2 sentences)
   - Link to data sources or context document

2. Imports
   - All import statements in a single cell at the top
   - Grouped: standard library → third-party → local

3. Configuration
   - File paths, thresholds, constants
   - Anything a future editor might need to change
   - Named with UPPER_SNAKE_CASE

4. Data Loading
   - Read raw data from files or databases
   - Print a brief confirmation (row count, column names)
   - No transformation here — keep loading separate from processing

5. Data Exploration (optional for exploratory notebooks)
   - Quick looks at the data: shape, dtypes, sample rows, missing values
   - Not cleaned up — this is scratch work

6. Data Cleaning and Preparation
   - Type conversion, handling missing values, renaming columns
   - Each cleaning step documented with a Markdown explanation

7. Analysis
   - The core analytical work: aggregation, filtering, computation
   - Broken into logical sub-sections with Markdown headings

8. Visualization (covered in Section 2)
   - Charts that support the analytical findings
   - Each chart accompanied by a Markdown interpretation

9. Summary and Conclusions
   - A Markdown section stating the key findings in plain language
   - Numbered findings that can be read without looking at the code

10. Appendix (optional)
    - Sensitivity analyses, alternative approaches, data quality notes
```

Not every notebook needs all ten sections, but every notebook should have at minimum: imports, configuration, data loading, analysis, and conclusions.

#### A Concrete Example: Organized vs. Disorganized

Here is the same analysis written two ways. First, disorganized:

```python
# Cell 1
import csv
records = []
with open("data/sales_2024.csv", "r") as f:
    r = csv.DictReader(f)
    for row in r:
        records.append(row)
total = 0
for rec in records:
    if rec['status'] == 'Complete':
        total += float(rec['unit_price']) * int(rec['quantity'])
print(total)

# Cell 2
d = {}
for rec in records:
    if rec['status'] != 'Complete': continue
    if rec['region'] not in d: d[rec['region']] = 0
    d[rec['region']] += float(rec['unit_price']) * int(rec['quantity'])
for k,v in d.items(): print(k,v)
```

Now organized:

```python
# Cell 1 — Imports
import csv
import os

# Cell 2 — Configuration (Markdown above: "## Configuration")
DATA_FILE     = os.path.join("data", "sales_2024.csv")
STATUS_FILTER = "Complete"

# Cell 3 — Data Loading (Markdown above: "## Load Data")
def load_sales(filepath):
    """Load sales CSV into a list of typed dictionaries."""
    records = []
    with open(filepath, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            records.append({
                "region":     row["region"].strip(),
                "product":    row["product"].strip(),
                "quantity":   int(row["quantity"]),
                "unit_price": float(row["unit_price"]),
                "status":     row["status"].strip(),
                "revenue":    int(row["quantity"]) * float(row["unit_price"]),
            })
    return records

sales = load_sales(DATA_FILE)
print(f"Loaded {len(sales):,} records from {os.path.basename(DATA_FILE)}")

# Cell 4 — Analysis (Markdown above: "## Total Revenue — Complete Transactions Only")
complete = [r for r in sales if r["status"] == STATUS_FILTER]

total_revenue = sum(r["revenue"] for r in complete)
print(f"Total revenue (complete transactions): ${total_revenue:,.2f}")

# Cell 5 — Regional Breakdown (Markdown above: "## Revenue by Region")
region_totals = {}
for record in complete:
    region = record["region"]
    region_totals[region] = region_totals.get(region, 0) + record["revenue"]

print(f"\n{'Region':<12} {'Revenue':>14}")
print("-" * 28)
for region, revenue in sorted(region_totals.items(),
                               key=lambda x: x[1], reverse=True):
    print(f"{region:<12} ${revenue:>12,.2f}")
```

The organized version is longer — but it is immediately clear what each section does, why configuration is separated from logic, and where to look if a result needs to change. The disorganized version is a burden to read and nearly impossible to safely modify.

#### The Golden Rules of Notebook Organization

**Run top to bottom, always.** A notebook that only produces correct results when cells are run in a specific non-sequential order is broken. After completing an analysis, restart the kernel and run all cells from the top to confirm reproducibility.

**One purpose per cell.** Each code cell should do one thing: load data, or clean one field, or compute one aggregate. Long cells that do many things are hard to debug and hard to understand.

**Never leave dead code in the notebook.** Commented-out cells, old approaches, print statements used for debugging — delete them when you are done. Use Git or Jupyter's checkpoint system to keep old versions if needed.

**Separate configuration from logic.** File paths, thresholds, and tuning parameters belong in a dedicated configuration section at the top. If someone needs to run your notebook on a different file or with different parameters, they should be able to change one cell and have the rest just work.

**Write the conclusion before the code.** When starting an analysis, write the Markdown conclusion section with placeholder text first. It forces you to be clear about what question you are answering before you start writing code.

---

### 7.4 Common Python Mistakes and How to Debug Them

Every analyst — regardless of experience — writes code that does not work on the first try. What matters is how quickly and systematically you can diagnose and fix the problem. This section gives you a concrete debugging approach and a catalog of the most common mistakes made by new Python data analysts.

#### Reading a Traceback

When Python encounters an unhandled exception, it prints a **traceback** — a message that tells you exactly what went wrong, where it happened, and what chain of function calls led there.

New users often feel intimidated by tracebacks. With a little practice, they become your most useful debugging tool. Here is how to read one:

```
---------------------------------------------------------------------------
KeyError                                  Traceback (most recent call last)
Cell In[12], line 8
      5 for record in sales_records:
      6     region = record["region"]
      7     amount = float(record["amount"])
----> 8     summary[region]["total"] += amount
      9     summary[region]["count"] += 1
     10

KeyError: 'East'
```

Reading a traceback top to bottom:

1. **The exception type** (`KeyError`) — tells you what category of error occurred
2. **The traceback** — shows the chain of function calls that led to the error, with `---->` pointing to the exact line that failed
3. **The error message** (`'East'`) — the specific detail about what went wrong

In this case: the code tried to access `summary["East"]`, but `"East"` was not a key in `summary` yet. The fix: initialize the dictionary entry before trying to update it.

Common exception types and what they tell you:

| Exception | What it means | Common cause |
|---|---|---|
| `NameError` | Variable does not exist | Typo in variable name; cell not run yet |
| `TypeError` | Wrong type for an operation | String where a number is expected |
| `ValueError` | Right type, wrong value | `float("N/A")` |
| `KeyError` | Dictionary key does not exist | Missing key; misspelled column name |
| `IndexError` | List index out of range | Off-by-one; empty list |
| `AttributeError` | Object has no such method or property | Calling `.strip()` on a number |
| `FileNotFoundError` | File path does not exist | Wrong path; wrong working directory |
| `IndentationError` | Indentation is inconsistent | Mixed tabs and spaces |
| `ZeroDivisionError` | Division by zero | Missing data; unexpected empty group |

#### The Systematic Debugging Approach

When code does not work, resist the instinct to change things randomly until something works. That produces code you do not understand and bugs that reappear. Instead, follow this approach:

**Step 1: Read the error message carefully.** The traceback tells you the exception type, the line number, and a specific message. Start there, not by scanning the whole notebook.

**Step 2: Isolate the problem.** The failing line is the arrow (`---->`). Examine that line in isolation. What types do the variables have? What values do they currently hold?

**Step 3: Inspect intermediate values.** Add `print()` statements to check the state of variables just before the failing line:

```python
for record in sales_records:
    region = record.get("region", "MISSING")
    amount = record.get("amount", "MISSING")

    print(f"DEBUG: region={region!r}, amount={amount!r}")    # Temporary debug line

    summary[region]["total"] += float(amount)
```

The `!r` format in f-strings displays the value with its type representation — helpful for catching unexpected `None` values, trailing spaces, and type mismatches.

**Step 4: Check your assumptions.** The error is often not where you think it is. Common mismatches between what you assume and what is true:

- "This column should be numeric" — but it loaded as a string
- "This dictionary key exists" — but there is a trailing space in the key
- "This file is in the right place" — but the working directory is different
- "This cell was run" — but it was not, so the variable is undefined

**Step 5: Fix one thing at a time.** Change one thing, run the code, observe the result. Do not make three changes and hope one of them works.

#### Using `print()` for Debugging

The most reliable debugging tool in any Python environment is `print()`. It requires no setup, works everywhere, and shows you exactly what a value is at exactly the point in the code where you print it.

```python
# Debugging a type conversion failure
for i, record in enumerate(records):
    raw_amount = record.get("amount", None)

    print(f"Row {i}: raw_amount = {raw_amount!r}, type = {type(raw_amount).__name__}")

    if raw_amount is None:
        print(f"  → Skipping row {i}: missing amount")
        continue

    amount = float(raw_amount)
    record["amount"] = amount
```

Remove debug `print()` statements when you are done — or, if they are useful to keep, convert them to proper log messages (a topic for production pipelines).

A useful pattern for tracking progress through long loops: print every Nth iteration to avoid flooding the output:

```python
for i, record in enumerate(records):
    if i % 100 == 0:
        print(f"Processing record {i} of {len(records)}...")
    # ... rest of processing ...
```

#### The Jupyter Variable Inspector

Jupyter Notebook and JupyterLab both include a **variable inspector** — a panel that shows the name, type, size, and value of every variable currently defined in the kernel. It is useful for checking variable state without adding print statements.

In JupyterLab: View → Right Sidebar → Variable Inspector (may require the `jupyterlab-variableinspector` extension).

In Jupyter Notebook: The `%whos` magic command prints a summary of all defined variables:

```python
%whos
```

Output:
```
Variable        Type      Data/Info
------------------------------------
monthly_sales   list      n=12
records         list      n=847
region_totals   dict      n=4
total_revenue   float     636050.0
```

The `%who` magic lists just the variable names. `%whos` (with the `s`) includes type and value information.

#### Common Analytical Mistakes

Beyond generic Python errors, there are several mistakes specific to data analysis work:

**Running cells out of order.** Jupyter lets you run cells in any sequence, which means it is possible to define a variable in cell 5, delete it in cell 3, and still have it in memory from the earlier run. If your results seem inconsistent, restart the kernel and run all cells from the top.

**Mutating shared data.** When you do `clean_records = records` and then modify `clean_records`, you also modify `records` — they point to the same list in memory. Use `.copy()` or a list comprehension to make an independent copy.

```python
# Wrong — both names point to the same list
clean_records = records
clean_records.append({"id": 999})    # Also modifies 'records'

# Correct — independent copy
clean_records = records.copy()
clean_records.append({"id": 999})    # Only modifies 'clean_records'
```

**Off-by-one errors in ranges.** `range(12)` generates 0 through 11, not 1 through 12. `monthly_sales[6:12]` includes index 6 but not index 12. These are consistent rules, but they cause errors when you forget them.

**Using `==` to compare floats.** As discussed in Chapter 2, floating-point arithmetic can introduce small rounding errors. Never use `==` to test float equality:

```python
# Unreliable
if total == 636050.0:
    print("Match")

# Reliable — check if they are close enough
if abs(total - 636050.0) < 0.01:
    print("Match within tolerance")
```

**Forgetting that string comparisons are case-sensitive.** `"East" == "east"` is `False`. Always normalize string case before comparing:

```python
if record["region"].strip().lower() == "east":
    ...
```

**Modifying a list while iterating over it.** This produces unpredictable behaviour and is one of the hardest bugs to spot:

```python
# WRONG — do not modify a list while iterating over it
for record in records:
    if record["status"] == "Cancelled":
        records.remove(record)    # Skips elements silently

# Correct — build a new filtered list
records = [r for r in records if r["status"] != "Cancelled"]
```

**Trusting that data is clean.** Real data is almost never what it appears to be. Before writing analysis logic, always inspect:
- `type(value)` for critical fields
- The range of values in categorical fields
- Whether numeric fields have any `None`, empty string, or non-numeric values
- Whether counts match expectations

The habit of checking your data before trusting it is the single most valuable defensive practice in data analysis work.

---

### A Professional Notebook Checklist

Before submitting or sharing any Jupyter Notebook, work through this checklist:

**Reproducibility**
- [ ] Kernel restarted and all cells run from top to bottom without error
- [ ] No cells that depend on variables defined in a later cell
- [ ] All file paths use relative paths or clearly documented absolute paths
- [ ] No hardcoded absolute paths that only work on your machine

**Code Quality**
- [ ] All variable and function names are descriptive and `snake_case`
- [ ] Functions have at least a one-line docstring
- [ ] No commented-out code blocks left over from debugging
- [ ] No `print()` debug statements that were meant to be temporary
- [ ] Imports are at the top, grouped, with no wildcard imports

**Documentation**
- [ ] Notebook has a title (H1 Markdown cell) and a brief purpose statement
- [ ] Each major section has a Markdown heading
- [ ] Business rules, thresholds, and data quality decisions are explained in prose
- [ ] The Conclusions section states findings in plain language

**Results**
- [ ] Numbers in the output are formatted appropriately (commas, decimals, currency symbols)
- [ ] All charts (when present) have titles and labeled axes
- [ ] The final output matches what was promised in the purpose statement

This checklist is not bureaucracy — each item on it corresponds to a real problem that causes real confusion in shared analytical work. Treat it as a quality gate before your notebooks leave your hands.

---

### Chapter Summary

This chapter has established the habits and practices that separate competent Python code from professional analytical work:

- **PEP 8** defines the style conventions the Python community follows: four-space indentation, 79-character line limit, `snake_case` for variables and functions, `UPPER_SNAKE_CASE` for constants, imports at the top. `flake8` and `black` enforce these automatically.
- **Commenting** should explain why, not what. Docstrings are for functions and are accessible at runtime. Markdown cells in Jupyter transform code into readable analytical documents — use them generously.
- **Notebook structure** matters as much as code quality. A well-organized notebook separates imports, configuration, loading, processing, analysis, and conclusions. It runs top to bottom without error and tells a clear story through its Markdown cells.
- **Debugging** is a systematic practice, not a random search. Read the traceback carefully, isolate the failing line, inspect intermediate values with `print()`, check your assumptions, and fix one thing at a time.
- **Common mistakes** — running cells out of order, mutating shared data, off-by-one errors, float comparisons with `==`, case-sensitive string comparisons, modifying lists during iteration — are specific and predictable. Knowing them in advance means you recognize and fix them quickly.

The habits in this chapter persist across the entire book. Every notebook in Sections 2 through 5 will be held to the standard established here.

---

### Key Terms

**PEP 8** — Python Enhancement Proposal 8; the official style guide for Python code, defining conventions for formatting, naming, and organizing code.

**Linter** — A tool that reads code without running it and reports style violations or potential errors. `flake8` is the standard Python linter.

**Auto-formatter** — A tool that rewrites code to conform to a style standard automatically. `black` is the dominant Python auto-formatter.

**Inline comment** — A comment beginning with `#` that explains the intent or reasoning behind a line or block of code.

**Docstring** — A string literal placed immediately after a function (or class or module) definition, documenting its purpose, parameters, and return value.

**Traceback** — The error report printed by Python when an unhandled exception occurs, showing the exception type, the failing line, and the chain of function calls that led there.

**Kernel** — The Python process running behind a Jupyter Notebook. Restarting the kernel clears all variable state and forces a clean re-run.

**`%whos`** — A Jupyter magic command that prints a summary of all variables currently defined in the kernel.

**Reproducibility** — The property of an analysis that produces the same results every time it is run from a clean state, given the same inputs.

**Variable inspector** — A Jupyter tool (built-in in JupyterLab, available via extension) that displays the name, type, size, and value of all current variables without requiring `print()` statements.

---

### Review Questions

1. What does PEP 8 stand for, and why does it exist? Does following PEP 8 change how your code runs?
2. Explain the difference between an inline comment and a docstring. Give an example of a situation where each is more appropriate.
3. What is the difference between `%who` and `%whos` in Jupyter? When would you use each?
4. A classmate's notebook runs correctly when they run it, but produces a `NameError` when you try to run it on your own machine. Name two likely causes and how you would diagnose each.
5. Why is `records_copy = records` not a reliable way to make an independent copy of a list? What is the correct approach?
6. Your loop produces incorrect totals but raises no error. Describe, step by step, the debugging process you would follow to find the cause.

---

### Exercises

**Exercise 7.1 — PEP 8 Audit**

The following code contains at least ten PEP 8 violations. Identify each one, explain what the violation is, and rewrite the code to conform to PEP 8:

```python
import csv,os
from datetime import *
TaxRate=0.15
def CalcTax(Amount,rate = TaxRate) :
    Tax=Amount*rate
    return(Tax)
def ProcessRecord(record,filter=True) :
  if filter==True :
    if record['status']=='Complete':
      return (float(record['amount']),(CalcTax(float(record['amount']))))
  else : return(float(record['amount']),0)
records = []
with open('data/sales.csv','r') as F:
    R=csv.DictReader(F)
    for ROW in R : records.append(ROW)
```

**Exercise 7.2 — Comment Quality**

For each of the following comments, decide whether it is (a) a good comment, (b) a poor comment that restates the code, or (c) a missing comment where one is needed. Rewrite the poor ones and add the missing ones:

```python
# 1
total = sum(monthly_sales)  # Add up all the sales values

# 2
CHURN_THRESHOLD = 180  # Days

# 3
records = [r for r in raw_records if r["amount"] is not None]

# 4
tier = "Gold" if spend >= 10000 else "Standard"

# 5
customer_id = int(str(raw_id).zfill(6))
```

**Exercise 7.3 — Notebook Restructuring**

Take the disorganized notebook from section 7.3 and rewrite it as a fully organized notebook following the recommended structure. Add:
- A title Markdown cell with author and purpose
- A configuration section with named constants
- Markdown headings and explanatory prose between each code section
- A conclusions section with three bullet-point findings in plain language

**Exercise 7.4 — Traceback Diagnosis**

For each of the following tracebacks, identify: (a) the exception type, (b) the line that failed, (c) the most likely cause, and (d) the fix:

**Traceback 1:**
```
TypeError: unsupported operand type(s) for +: 'int' and 'str'
  Cell In[8], line 5
      3 total = 0
      4 for record in records:
----> 5     total += record["revenue"]
```

**Traceback 2:**
```
KeyError: 'unit_price'
  Cell In[14], line 3
      1 for row in sales:
      2     qty = int(row["quantity"])
----> 3     price = float(row["unit_price"])
```

**Traceback 3:**
```
ZeroDivisionError: division by zero
  Cell In[21], line 7
      5 for region, stats in region_summary.items():
      6     stats["avg"] = stats["total"] / stats["count"]
----> 7     stats["share"] = stats["total"] / grand_total
```

**Exercise 7.5 — Debugging a Broken Pipeline**

The following pipeline contains three bugs — one that raises an exception, one that produces a wrong result silently, and one that violates the notebook reproducibility rule. Find all three, explain what each one is, and fix them:

```python
# Cell 1
records = [
    {"id": 1, "region": "East",  "amount": "4800", "status": "Complete"},
    {"id": 2, "region": "West",  "amount": "3200", "status": "Complete"},
    {"id": 3, "region": "East",  "amount": "7100", "status": "Pending"},
    {"id": 4, "region": "North", "amount": None,   "status": "Complete"},
    {"id": 5, "region": "East",  "amount": "9200", "status": "Complete"},
]

# Cell 2
totals = {}
for record in records:
    region = record["region"]
    amount = float(record["amount"])     # Bug 1
    if record["status"] == "Complete":
        totals[region] = totals[region] + amount    # Bug 2

# Cell 3 (run BEFORE Cell 2 to reproduce the "wrong order" bug)
grand_total = sum(totals.values())      # Bug 3
print(f"Grand total: ${grand_total:,.2f}")
```

---

### Challenge Problem

**Exercise 7.6 — The Complete Professional Notebook**

Build a complete, professional-quality Jupyter Notebook that performs an end-to-end analysis on a dataset of your choice (or one provided by your instructor). The notebook must:

**Structure:**
- Title cell with author, date, and 2-sentence purpose statement
- Imports cell (grouped correctly)
- Configuration cell with all paths and parameters as named constants
- Data loading section with validation and row count confirmation
- Data exploration section (at least: shape, sample rows, column types, missing value check)
- Data cleaning section (at least three distinct cleaning operations, each explained in Markdown)
- Analysis section with at least three distinct findings, each in its own subsection
- Conclusions section with numbered findings in plain language

**Code quality:**
- All functions have NumPy-style docstrings
- All variable names follow PEP 8
- No commented-out code
- Error handling on all file operations

**Reproducibility:**
- Kernel restarted and run top-to-bottom confirmed before submission
- Checklist from section 7.3 completed and attached as a final Markdown cell

This notebook is the deliverable that demonstrates mastery of Section 1. It will also serve as the template for every analytical notebook you produce in Sections 2 through 5.

---

> **Section Complete.** You have now completed Section 1: Python for Data Analysts. You have built a working environment, mastered Python's core data types and collections, written conditional logic and loops, defined reusable functions with full documentation, connected Python to the file system, and established the professional habits that will support every analysis in this book.
>
> **Section 2** introduces the Python data science ecosystem: NumPy for numerical computing, Pandas for tabular data, and the statistical foundations — descriptive and inferential — that underpin every predictive model in Section 5. The tools become more powerful; the thinking becomes more quantitative. The Python fluency you have developed here is the foundation everything else is built on.

---

*Chapter 7 of 7 — Section 1: Python for Data Analysts*

---

## Appendix A: Command Line Navigation for Windows

**Who this is for:** Windows users who are new to working in a terminal or command prompt.

**Why it matters:** Activating conda environments, launching Jupyter from a specific project folder, and running pip installs all happen at the command line. The graphical Anaconda Navigator handles some of this, but knowing the terminal gives you more control and mirrors professional workflows.

### A.1 Opening the Terminal on Windows

Windows provides three terminal applications. For all Python-related work in this book, use **Anaconda Prompt**:

- **Command Prompt (`cmd`)** — the classic Windows terminal. Limited PATH configuration for Python.
- **PowerShell** — a more powerful Windows terminal. Can be configured for conda but requires extra setup.
- **Anaconda Prompt** — a command prompt pre-configured with the correct PATH settings for conda and Python. This is what we use.

To open Anaconda Prompt:
1. Press the Windows key
2. Type `Anaconda Prompt`
3. Click the result labelled **Anaconda Prompt (Anaconda3)**

You will see a terminal window with a prompt beginning with `(base)`, confirming that the base conda environment is active.

### A.2 Understanding the Prompt

The Anaconda Prompt shows you three pieces of information:

```
(base) C:\Users\patrick>
```

- `(base)` — the currently active conda environment
- `C:\Users\patrick` — the current working directory (where you are in the file system)
- `>` — the cursor, waiting for your command

When you activate a different environment, the first part changes:

```
(data_analyst) C:\Users\patrick>
```

### A.3 Essential Navigation Commands

| Command | What it does | Example |
|---|---|---|
| `dir` | List files and folders in the current directory | `dir` |
| `cd foldername` | Move into a named folder | `cd Documents` |
| `cd ..` | Move up one level to the parent folder | `cd ..` |
| `cd \` | Go to the root of the drive (e.g., `C:\`) | `cd \` |
| `cd C:\Users\patrick\Documents` | Jump directly to an absolute path | *(as shown)* |
| `cls` | Clear the terminal screen | `cls` |
| `mkdir foldername` | Create a new folder | `mkdir data_analyst_textbook` |

**Spaces in folder names:** If a folder name contains spaces, wrap it in double quotes:

```
cd "C:\Users\patrick\My Documents"
```

**Tab completion:** Press the Tab key after typing part of a folder or file name and Windows will auto-complete it. Press Tab again to cycle through multiple matches.

### A.4 Working with Conda from the Terminal

**Create a new environment:**
```bash
conda create --name data_analyst python=3.11
```

**Activate an environment:**
```bash
conda activate data_analyst
```

Your prompt changes from `(base)` to `(data_analyst)`. Always confirm activation before running `pip install`.

**Deactivate and return to base:**
```bash
conda deactivate
```

**List all environments:**
```bash
conda env list
```

**Install a library with pip (environment must be active first):**
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

**Verify an installation:**
```bash
pip show numpy
```

**List all installed packages:**
```bash
pip list
```

### A.5 Launching Jupyter from a Specific Folder

Jupyter's working directory is the folder you launch it from. To ensure your notebooks can find your data files using relative paths, always navigate to your project folder before launching:

```bash
conda activate data_analyst
cd C:\Users\patrick\Documents\data_analyst_textbook\section1
jupyter notebook
```

Jupyter will open in your browser with the `section1` folder as the root. Any relative path like `"data/sales_2024.csv"` will be interpreted from this folder.

To open JupyterLab instead:
```bash
jupyter lab
```

### A.6 Useful Tips

**Arrow keys** scroll through your command history — press Up to repeat the last command.

**`ctrl + C`** stops a running process (including a Jupyter server or an infinite loop running in the terminal).

**Check Python version:**
```bash
python --version
```

**Check conda version:**
```bash
conda --version
```

**Update conda itself:**
```bash
conda update conda
```

> **Note for Mac and Linux users:** Replace `dir` with `ls`, `cls` with `clear`, and use forward slashes in paths. Open the standard Terminal application rather than Anaconda Prompt — all `conda` and `pip` commands are identical across platforms. Mac users can also use Anaconda Navigator's terminal launcher if they prefer a graphical starting point.

---

*End of Section 1: Python for Data Analysts*
*Next: Section 2 — Statistics with Python: NumPy, Pandas, and the Mathematics Behind Predictive Modeling*
