# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 1: Python for Data Analysts

## Chapter 6: Working with Files — Reading and Writing Data

### Learning Objectives

By the end of this chapter, you will be able to:

1. Distinguish between absolute and relative file paths and construct both correctly
2. Use the `os` and `os.path` modules to write cross-platform file handling code
3. Read plain text files using `open()`, `read()`, and `readlines()` with the `with` statement
4. Read structured CSV files using the `csv` module and parse rows into dictionaries
5. Write data to CSV files using `csv.writer` and `csv.DictWriter`
6. Handle file-related errors gracefully using `try`/`except`
7. Build a complete file-based data pipeline: read, process, and write
8. Explain what Pandas `read_csv()` is doing under the hood

---

### Introduction

Every piece of analytical work described in this book so far has used data defined directly in code — lists, dictionaries, and variables typed into a notebook cell. That is useful for learning, but it is not how real analysis works.

Real data lives in files. A database export lands in your downloads folder as a `.csv`. A client sends a tab-delimited text file. An automated system produces daily log files that need to be parsed and summarized. An analysis you complete today needs to be saved so it can be shared, reviewed, and rerun next month.

This chapter connects your Python skills to the file system. You will learn to open files, read their contents, process the data with everything you have learned in Chapters 1 through 5, and write results back out — all in pure Python, using only the standard library.

There is a deliberate reason for doing this the hard way first. In Section 3, Pandas will read an entire CSV file into a DataFrame with a single line: `pd.read_csv("sales.csv")`. That line handles encoding, headers, data types, missing values, and dozens of edge cases automatically. Students who have never read a CSV manually often treat it as magic — they cannot diagnose problems, cannot explain what went wrong, and cannot adapt when the file format deviates from expectation.

After this chapter, you will understand exactly what `pd.read_csv()` is doing. You will know what a header row is, why delimiters matter, what quoting is for, and why some imports fail. That understanding will make you a significantly better analyst when working with Pandas.

---

### 6.1 File Paths and the Working Directory

Before you can open a file in Python, you need to tell Python where to find it. This requires understanding how file paths work — a concept that trips up many beginners because it depends on both the operating system and the current state of the Python session.

#### What Is a File Path?

A file path is the address of a file on your computer's file system. It describes the sequence of folders (directories) that Python must navigate to reach the file.

There are two kinds of paths:

**Absolute paths** start from the root of the file system and specify the complete location of a file, regardless of where your Python session is currently running:

```
# Windows absolute path
C:\Users\patrick\Documents\analysis\sales_data.csv

# Mac / Linux absolute path
/home/patrick/Documents/analysis/sales_data.csv
```

**Relative paths** are relative to the **current working directory** — the folder that Python is currently "standing in." If your working directory is `C:\Users\patrick\Documents\analysis\`, then the relative path to `sales_data.csv` in that folder is simply:

```
sales_data.csv
```

And the relative path to a file one level up would be:

```
../other_folder/another_file.csv
```

The `..` means "go up one level."

#### The Working Directory in Jupyter

When you launch Jupyter Notebook from a specific folder (as recommended in Chapter 1), that folder becomes your working directory. Any relative paths you use in your notebook are interpreted relative to that folder.

You can check your current working directory at any time:

```python
import os

cwd = os.getcwd()
print(cwd)
# Example output: /home/patrick/Documents/data_analyst_textbook/section1
```

And you can list the files in the current directory:

```python
files = os.listdir(".")    # "." means "current directory"
print(files)
# ['chapter1.ipynb', 'chapter2.ipynb', 'data', 'outputs']
```

#### Cross-Platform Path Handling with `os.path`

Windows uses backslashes (`\`) as path separators, while Mac and Linux use forward slashes (`/`). Hardcoding a Windows-style path into your script means it will break on Mac, and vice versa.

The `os.path` module solves this by constructing paths in a way that is appropriate for whatever operating system the code is running on:

```python
import os

# Build a path that works on any OS
data_folder  = "data"
filename     = "sales_2024.csv"
filepath     = os.path.join(data_folder, filename)

print(filepath)
# On Windows:  data\sales_2024.csv
# On Mac/Linux: data/sales_2024.csv
```

`os.path.join()` is the correct way to build file paths in any Python code that might be shared or run on different systems. Avoid constructing paths by concatenating strings with `"/" + filename` or `"\\" + filename`.

Other useful `os.path` functions:

```python
filepath = os.path.join("data", "sales_2024.csv")

# Check if a file exists before trying to open it
print(os.path.exists(filepath))      # True or False

# Split path into directory and filename
directory, filename = os.path.split(filepath)
print(directory)    # "data"
print(filename)     # "sales_2024.csv"

# Get just the file extension
name, ext = os.path.splitext(filename)
print(name)    # "sales_2024"
print(ext)     # ".csv"

# Get the absolute path from a relative one
print(os.path.abspath(filepath))
# /home/patrick/Documents/data_analyst_textbook/section1/data/sales_2024.csv
```

#### Creating Directories

Sometimes your script needs to create an output folder before writing files into it. The `os.makedirs()` function does this, including creating any intermediate directories that do not exist:

```python
output_dir = os.path.join("outputs", "reports", "2024")

# exist_ok=True prevents an error if the directory already exists
os.makedirs(output_dir, exist_ok=True)
```

This is a pattern you will use frequently when building automated reporting pipelines.

#### Recommended Folder Structure for This Chapter

For the examples in this chapter, set up the following folder structure inside your `section1` folder:

```
section1/
├── chapter6/
│   ├── chapter6_notebook.ipynb
│   ├── data/
│   │   ├── sales_log.txt
│   │   └── sales_2024.csv
│   └── outputs/
```

All examples will use relative paths from the `chapter6/` working directory.

---

### 6.2 Reading Plain Text Files

The most fundamental file operation in Python is opening a plain text file and reading its contents. Even if most of your data arrives as CSV, understanding how Python reads text files gives you the foundation to parse any structured format.

#### The `open()` Function

`open()` opens a file and returns a **file object** that you can read from or write to. Its two most important parameters are the path and the **mode**:

| Mode | Meaning |
|---|---|
| `"r"` | Read (default). File must exist. |
| `"w"` | Write. Creates the file if it doesn't exist; overwrites if it does. |
| `"a"` | Append. Creates if it doesn't exist; adds to the end if it does. |
| `"r+"` | Read and write. File must exist. |

```python
# Open a file for reading
file = open("data/sales_log.txt", "r")
content = file.read()
file.close()    # Always close the file when done
```

The `file.close()` call is essential. Open files consume system resources and lock the file from other processes. Forgetting to close a file is a common beginner mistake that can cause subtle problems in long-running scripts.

#### The `with` Statement

The `with` statement is Python's solution to the close-the-file problem. It opens a file, executes the indented block, and then automatically closes the file when the block exits — whether it exits normally or because an exception was raised.

```python
# The preferred pattern — file is automatically closed
with open("data/sales_log.txt", "r") as file:
    content = file.read()

# file is now closed — you can still use 'content'
print(type(content))    # <class 'str'>
print(len(content))     # Number of characters in the file
```

Always use `with open(...)` rather than bare `open()`. It is cleaner, safer, and the universal standard in Python code.

#### Encoding

Text files have an **encoding** — a specification of how characters are stored as bytes. The default encoding varies by operating system (UTF-8 on Mac/Linux, often Windows-1252 on Windows). Always specify the encoding explicitly to avoid surprises when sharing code:

```python
with open("data/sales_log.txt", "r", encoding="utf-8") as file:
    content = file.read()
```

`utf-8` is the standard encoding for data files in modern data science workflows. If you encounter a file that raises a `UnicodeDecodeError`, try `encoding="latin-1"` or `encoding="cp1252"` — common alternatives for older Windows-generated files.

#### Reading Methods

Three methods cover most file reading needs:

**`.read()`** — reads the entire file as a single string:

```python
with open("data/sales_log.txt", "r", encoding="utf-8") as file:
    content = file.read()

print(content[:200])    # Print the first 200 characters
```

**`.readlines()`** — reads all lines into a list, with the newline character `\n` included at the end of each line:

```python
with open("data/sales_log.txt", "r", encoding="utf-8") as file:
    lines = file.readlines()

print(f"Total lines: {len(lines)}")
print(lines[0])    # First line, including trailing \n
```

**Iterating line by line** — the most memory-efficient approach for large files, reads one line at a time without loading the entire file into memory:

```python
with open("data/sales_log.txt", "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()    # Remove leading/trailing whitespace including \n
        if line:               # Skip empty lines
            print(line)
```

For most analytical tasks, iterating line by line is the right default. It works on files of any size without risk of running out of memory.

#### A Practical Example: Parsing a Log File

Suppose a system generates a daily transaction log in the following format:

```
2024-01-15 | TXN-1001 | East | 4800.00 | Complete
2024-01-15 | TXN-1002 | West | 3200.00 | Complete
2024-01-15 | TXN-1003 | East | 7100.00 | Pending
2024-01-15 | TXN-1004 | North | 1950.00 | Complete
2024-01-16 | TXN-1005 | East | 9200.00 | Complete
2024-01-16 | TXN-1006 | South | 8800.00 | Cancelled
2024-01-16 | TXN-1007 | West | 5600.00 | Complete
```

Here is a function that parses this file, filters to complete transactions, and returns a list of dictionaries:

```python
import os

def parse_transaction_log(filepath, status_filter="Complete"):
    """
    Parse a pipe-delimited transaction log file.

    Parameters
    ----------
    filepath : str
        Path to the log file.
    status_filter : str, optional
        Only include transactions with this status. Default is 'Complete'.

    Returns
    -------
    list of dict
        Parsed transaction records matching the status filter.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Log file not found: {filepath}")

    records = []
    fields  = ["date", "transaction_id", "region", "amount", "status"]

    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue    # Skip blank lines

            parts = [part.strip() for part in line.split("|")]

            if len(parts) != len(fields):
                print(f"Warning: skipping malformed line: {line}")
                continue

            record = dict(zip(fields, parts))
            record["amount"] = float(record["amount"])

            if record["status"] == status_filter:
                records.append(record)

    return records


transactions = parse_transaction_log("data/sales_log.txt")
print(f"Complete transactions loaded: {len(transactions)}")

total = sum(t["amount"] for t in transactions)
print(f"Total revenue: ${total:,.2f}")
```

This function applies everything from Chapters 2 through 5: string methods, type conversion, list comprehensions, `zip()`, dictionary construction, and a docstring with error validation. It also previews what Pandas `read_csv()` does when it parses a delimited file — the logic is the same, just dramatically more robust.

---

### 6.3 Reading and Writing CSV Files

The CSV (Comma-Separated Values) format is the most common data exchange format in the analytical world. Almost every database, spreadsheet application, and reporting tool can export to CSV, which makes it the universal language of tabular data.

Python's standard library includes the `csv` module, which handles the complexity of parsing CSV correctly — including quoted fields that contain commas, fields with embedded newlines, and various delimiter conventions.

#### Reading a CSV File with `csv.reader`

Suppose you have a file `sales_2024.csv` with the following contents:

```
transaction_id,date,region,product,quantity,unit_price,status
TXN-1001,2024-01-15,East,Laptop,3,1299.99,Complete
TXN-1002,2024-01-15,West,Monitor,5,449.99,Complete
TXN-1003,2024-01-16,East,Laptop,1,1299.99,Pending
TXN-1004,2024-01-16,North,Keyboard,10,89.99,Complete
TXN-1005,2024-01-17,East,Monitor,2,449.99,Complete
TXN-1006,2024-01-17,South,Laptop,4,1299.99,Cancelled
TXN-1007,2024-01-18,West,Keyboard,8,89.99,Complete
```

Here is how to read it with `csv.reader`:

```python
import csv

with open("data/sales_2024.csv", "r", encoding="utf-8", newline="") as file:
    reader = csv.reader(file)

    header = next(reader)    # Read the first row as the header
    print(f"Columns: {header}")

    rows = []
    for row in reader:
        rows.append(row)

print(f"Data rows loaded: {len(rows)}")
print(f"First row: {rows[0]}")
```

> **The `newline=""` parameter:** When opening a file for CSV reading or writing, always pass `newline=""` to the `open()` call. This prevents Python from translating newline characters, which can cause the `csv` module to misread files that were created on a different operating system.

`csv.reader` returns each row as a **list of strings**. The values are not automatically converted to their appropriate types — every field arrives as a string, just as it appeared in the file. Type conversion is your responsibility.

#### Reading a CSV with `csv.DictReader`

`csv.DictReader` is almost always preferable to `csv.reader` for data analysis work. It reads the header row automatically and returns each subsequent row as a dictionary, with column names as keys:

```python
import csv

def load_sales_csv(filepath):
    """
    Load a sales CSV file into a list of dictionaries with type conversion.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    list of dict
        Parsed sales records with numeric fields converted.
    """
    records = []

    with open(filepath, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            # Type conversion — everything arrives as a string
            record = {
                "transaction_id": row["transaction_id"],
                "date":           row["date"],
                "region":         row["region"].strip(),
                "product":        row["product"].strip(),
                "quantity":       int(row["quantity"]),
                "unit_price":     float(row["unit_price"]),
                "status":         row["status"].strip(),
            }
            record["revenue"] = record["quantity"] * record["unit_price"]
            records.append(record)

    return records


sales = load_sales_csv("data/sales_2024.csv")

print(f"Records loaded: {len(sales)}")
print(f"\nSample record:")
for key, value in sales[0].items():
    print(f"  {key:<16} {value}")
```

Output:
```
Records loaded: 7

Sample record:
  transaction_id   TXN-1001
  date             2024-01-15
  region           East
  product          Laptop
  quantity         3
  unit_price       1299.99
  status           Complete
  revenue          3899.97
```

This is the pattern that `pd.read_csv()` replaces in Section 3 — but the structure it produces (a list of row-dictionaries) is exactly what Pandas stores internally in its DataFrame.

#### Handling Different Delimiters

Not all "CSV" files use commas. Tab-delimited files (`.tsv` or `.txt`) and pipe-delimited files are common in analytics environments. The `csv` module handles them with the `delimiter` parameter:

```python
# Tab-delimited file
with open("data/sales_tab.tsv", "r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file, delimiter="\t")
    for row in reader:
        print(row)

# Pipe-delimited file
with open("data/sales_pipe.txt", "r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file, delimiter="|")
    for row in reader:
        print(row)
```

#### Writing a CSV File with `csv.writer`

`csv.writer` writes rows to a CSV file, handling quoting and delimiter escaping automatically:

```python
import csv

# Data to write
summary_rows = [
    ["Region", "Transactions", "Total Revenue", "Average Revenue"],
    ["East",   3,              5549.95,          1849.98],
    ["West",   2,              2959.91,          1479.96],
    ["North",  1,               899.90,           899.90],
]

with open("outputs/regional_summary.csv", "w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerows(summary_rows)    # Write all rows at once

print("Summary written to outputs/regional_summary.csv")
```

#### Writing with `csv.DictWriter`

When your data is already in dictionary format, `csv.DictWriter` is cleaner — you specify the field names and it handles alignment automatically:

```python
import csv
import os

def write_summary_csv(records, output_path, fields):
    """
    Write a list of dictionaries to a CSV file.

    Parameters
    ----------
    records : list of dict
        The data to write. Each dict must contain all keys in `fields`.
    output_path : str
        Path to the output file.
    fields : list of str
        Column names, in the order they should appear in the output.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields,
                                extrasaction="ignore")
        writer.writeheader()          # Write the column name row
        writer.writerows(records)     # Write all data rows


# Build a regional summary from the loaded sales data
def build_regional_summary(sales):
    """Aggregate sales data by region."""
    summary = {}
    for record in sales:
        if record["status"] != "Complete":
            continue
        region = record["region"]
        if region not in summary:
            summary[region] = {"region": region, "count": 0, "total_revenue": 0.0}
        summary[region]["count"]         += 1
        summary[region]["total_revenue"] += record["revenue"]

    # Compute average and round totals
    for region_data in summary.values():
        region_data["avg_revenue"] = round(
            region_data["total_revenue"] / region_data["count"], 2
        )
        region_data["total_revenue"] = round(region_data["total_revenue"], 2)

    return list(summary.values())


sales   = load_sales_csv("data/sales_2024.csv")
summary = build_regional_summary(sales)

output_fields = ["region", "count", "total_revenue", "avg_revenue"]
write_summary_csv(summary, "outputs/regional_summary.csv", output_fields)

print("Written records:")
for row in summary:
    print(f"  {row['region']:<10} "
          f"Count: {row['count']}  "
          f"Total: ${row['total_revenue']:,.2f}  "
          f"Avg: ${row['avg_revenue']:,.2f}")
```

Output:
```
Written records:
  East       Count: 3  Total: $5,549.95  Avg: $1,849.98
  West       Count: 2  Total: $2,959.91  Avg: $1,479.96
  North      Count: 1  Total: $899.90    Avg: $899.90
```

The `extrasaction="ignore"` parameter tells `DictWriter` to silently skip any dictionary keys that are not in the `fieldnames` list. This is useful when your records contain more fields than you want to write.

---

### 6.4 Introduction to Error Handling

Everything in this chapter assumes the file exists, has the expected format, and contains clean data. In practice, none of those assumptions are guaranteed. Files get moved, renamed, or deleted. Formats change without warning. Values that should be numbers contain text. Encoding mismatches cause characters to render as garbage.

**Error handling** is the practice of anticipating these problems and writing code that responds to them gracefully rather than crashing.

#### Python Exceptions

When Python encounters a problem it cannot recover from, it raises an **exception** — a signal that something went wrong. If the exception is not handled, Python prints a traceback and stops execution.

The exceptions you will encounter most often in file handling work:

| Exception | Cause |
|---|---|
| `FileNotFoundError` | The file path does not exist |
| `PermissionError` | The file exists but cannot be opened (access denied) |
| `UnicodeDecodeError` | The file's encoding does not match the specified encoding |
| `ValueError` | A string value cannot be converted to the expected type |
| `KeyError` | A dictionary key (e.g., a CSV column name) does not exist |
| `IsADirectoryError` | A directory path was given where a file path was expected |

#### The `try` / `except` Pattern

The `try`/`except` block lets you attempt an operation and specify what to do if it fails:

```python
try:
    # Attempt this code
    with open("data/sales_2024.csv", "r", encoding="utf-8") as file:
        content = file.read()
    print("File loaded successfully.")

except FileNotFoundError:
    print("Error: The file was not found. Check the path and try again.")

except PermissionError:
    print("Error: Permission denied. The file may be open in another program.")
```

You can catch multiple exception types, either with separate `except` clauses (to handle them differently) or together in a tuple (to handle them the same way):

```python
try:
    with open("data/sales_2024.csv", "r", encoding="utf-8") as file:
        content = file.read()

except (FileNotFoundError, PermissionError) as error:
    print(f"Could not open file: {error}")
```

The `as error` clause captures the exception object, which contains a descriptive error message you can include in your output.

#### `else` and `finally`

`try`/`except` blocks can include two additional optional clauses:

- **`else`** — runs only if the `try` block succeeded without raising an exception
- **`finally`** — runs always, whether or not an exception was raised, typically used for cleanup

```python
try:
    with open("data/sales_2024.csv", "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        records = list(reader)

except FileNotFoundError:
    print("File not found.")
    records = []

except UnicodeDecodeError:
    print("Encoding error — try opening with encoding='latin-1'.")
    records = []

else:
    print(f"Successfully loaded {len(records)} records.")

finally:
    print("File operation complete.")    # Always runs
```

In most data pipelines, `else` is more useful than `finally` — it lets you execute code that depends on successful file loading only when loading actually succeeded.

#### Handling Type Conversion Errors

A common scenario: you are converting a CSV column to a numeric type, but one or more values are missing or malformed:

```python
def safe_float(value, default=None):
    """
    Convert a value to float, returning a default if conversion fails.

    Parameters
    ----------
    value : str or any
        The value to convert.
    default : float or None, optional
        Value to return if conversion fails. Default is None.

    Returns
    -------
    float or None
    """
    try:
        return float(str(value).replace(",", "").replace("$", "").strip())
    except (ValueError, TypeError):
        return default


print(safe_float("1299.99"))     # 1299.99
print(safe_float("$1,299.99"))   # 1299.99
print(safe_float("N/A"))         # None
print(safe_float(""))            # None
print(safe_float(None))          # None
```

This pattern — a safe conversion function that returns a sentinel value instead of crashing — is one of the most useful building blocks in real-world data pipelines. You will encounter the equivalent in Pandas as `pd.to_numeric(series, errors="coerce")`, which converts non-numeric values to `NaN` rather than raising an error.

#### Building a Robust File Loading Function

Here is a complete, production-quality CSV loading function that incorporates everything in this chapter:

```python
import csv
import os

def load_csv_safe(filepath, required_columns=None, encoding="utf-8"):
    """
    Load a CSV file into a list of dictionaries with comprehensive error handling.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    required_columns : list of str, optional
        Column names that must be present. Raises ValueError if any are missing.
    encoding : str, optional
        File encoding. Default is 'utf-8'.

    Returns
    -------
    list of dict
        Parsed records, or an empty list if loading fails.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If required columns are missing from the file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"File not found: '{filepath}'\n"
            f"Current working directory: {os.getcwd()}"
        )

    records = []

    try:
        with open(filepath, "r", encoding=encoding, newline="") as file:
            reader = csv.DictReader(file)

            # Validate required columns
            if required_columns:
                actual_columns = set(reader.fieldnames or [])
                missing = set(required_columns) - actual_columns
                if missing:
                    raise ValueError(
                        f"Missing required columns: {sorted(missing)}\n"
                        f"Columns found: {sorted(actual_columns)}"
                    )

            for line_number, row in enumerate(reader, start=2):
                records.append(dict(row))

    except UnicodeDecodeError:
        print(f"Encoding error reading '{filepath}'.")
        print(f"Try: load_csv_safe(filepath, encoding='latin-1')")
        return []

    print(f"Loaded {len(records):,} records from '{os.path.basename(filepath)}'")
    return records


# Usage
try:
    sales = load_csv_safe(
        filepath="data/sales_2024.csv",
        required_columns=["transaction_id", "region", "unit_price", "quantity"]
    )
except (FileNotFoundError, ValueError) as error:
    print(f"Loading failed: {error}")
    sales = []

print(f"Records available for analysis: {len(sales)}")
```

This function will be the last raw file-loading code you write in this book. From Section 2 onward, `pd.read_csv()` handles this role — but it accepts the same kinds of parameters (`encoding`, column validation via `usecols`, type coercion via `dtype`) for the same reasons.

#### A Complete File Pipeline

Pulling together everything in this chapter, here is a complete pipeline that reads raw sales data, processes it, and writes a cleaned summary:

```python
import csv
import os

# ---- Configuration ----
INPUT_FILE   = os.path.join("data",    "sales_2024.csv")
OUTPUT_FILE  = os.path.join("outputs", "sales_summary.csv")
STATUS_FILTER = "Complete"

# ---- Step 1: Load raw data ----
try:
    raw_records = load_csv_safe(
        INPUT_FILE,
        required_columns=["transaction_id", "region", "product",
                          "quantity", "unit_price", "status"]
    )
except (FileNotFoundError, ValueError) as error:
    print(f"Pipeline failed at load step: {error}")
    raw_records = []

# ---- Step 2: Process and enrich ----
processed = []
skipped   = 0

for row in raw_records:
    quantity   = safe_float(row.get("quantity"),   default=None)
    unit_price = safe_float(row.get("unit_price"), default=None)

    if quantity is None or unit_price is None:
        skipped += 1
        continue

    if row.get("status", "").strip() != STATUS_FILTER:
        continue

    record = {
        "transaction_id": row["transaction_id"],
        "date":           row["date"],
        "region":         row["region"].strip().title(),
        "product":        row["product"].strip().title(),
        "quantity":       int(quantity),
        "unit_price":     unit_price,
        "revenue":        round(quantity * unit_price, 2),
        "status":         row["status"].strip(),
    }
    processed.append(record)

print(f"Processed: {len(processed)} records  |  Skipped: {skipped}")

# ---- Step 3: Aggregate by region ----
summary = {}
for record in processed:
    region = record["region"]
    if region not in summary:
        summary[region] = {
            "region":        region,
            "transactions":  0,
            "total_revenue": 0.0,
            "units_sold":    0,
        }
    summary[region]["transactions"]  += 1
    summary[region]["total_revenue"] += record["revenue"]
    summary[region]["units_sold"]    += record["quantity"]

for row in summary.values():
    row["avg_revenue"]    = round(row["total_revenue"] / row["transactions"], 2)
    row["total_revenue"]  = round(row["total_revenue"], 2)

# ---- Step 4: Write output ----
output_fields = ["region", "transactions", "units_sold",
                 "total_revenue", "avg_revenue"]
write_summary_csv(
    records=list(summary.values()),
    output_path=OUTPUT_FILE,
    fields=output_fields
)

# ---- Step 5: Print report ----
print(f"\n{'='*60}")
print(f"  SALES SUMMARY — Complete Transactions Only")
print(f"{'='*60}")
print(f"{'Region':<12} {'Txns':>6} {'Units':>7} "
      f"{'Total Rev':>14} {'Avg Rev':>12}")
print(f"{'-'*60}")

for row in sorted(summary.values(),
                  key=lambda x: x["total_revenue"],
                  reverse=True):
    print(f"{row['region']:<12} {row['transactions']:>6} "
          f"{row['units_sold']:>7} "
          f"${row['total_revenue']:>12,.2f} "
          f"${row['avg_revenue']:>10,.2f}")

print(f"{'='*60}")
print(f"\nOutput saved to: {OUTPUT_FILE}")
```

This pipeline — load safely, validate, clean, enrich, aggregate, write, report — is the template you will follow throughout this book. In Section 3, each of these steps collapses into one or two Pandas operations. In Section 5, it becomes a scikit-learn pipeline. The shape stays the same; the tools become more powerful.

---

### Chapter Summary

In this chapter, you connected Python to the file system — the entry point for all real analytical work:

- **File paths** are either absolute (from the root) or relative (from the current working directory). Use `os.path.join()` to construct paths that work on any operating system.
- **Plain text files** are read with `open()` inside a `with` block. Always specify the encoding explicitly (`encoding="utf-8"`). Read line by line for memory efficiency; use `.read()` for small files where the full content is needed at once.
- **CSV files** are read with `csv.DictReader` (which returns rows as dictionaries keyed by column name) and written with `csv.DictWriter`. Always pass `newline=""` when opening files for CSV operations.
- **Error handling** with `try`/`except` makes pipelines robust to missing files, permission errors, encoding problems, and malformed data. Write safe conversion functions that return sentinel values instead of crashing on bad input.
- **The complete pipeline** — load, validate, clean, enrich, aggregate, write, report — is the template that persists across this entire book, regardless of whether the tools are raw Python, Pandas, or scikit-learn.

The most important forward link in this chapter is to `pd.read_csv()`. Having done it manually, you now understand every decision that function makes on your behalf: delimiter handling, header detection, type inference, encoding specification, and missing value treatment. That understanding will make you a far more effective Pandas user from day one.

---

### Key Terms

**Absolute path** — A file path that starts from the root of the file system and fully specifies a file's location, regardless of the current working directory.

**Relative path** — A file path interpreted relative to the current working directory.

**Working directory** — The folder that Python is currently "standing in," used as the starting point for relative paths.

**`os.path.join()`** — A function that constructs a file path from components using the correct separator for the current operating system.

**`open()`** — Python's built-in function for opening a file and returning a file object for reading or writing.

**`with` statement** — A context manager that automatically closes a file (or releases any other resource) when the indented block exits, regardless of whether an exception occurred.

**Encoding** — The specification of how characters are stored as bytes in a text file. UTF-8 is the standard for modern data science workflows.

**`csv.DictReader`** — A CSV reading class that returns each row as a dictionary with column names as keys.

**`csv.DictWriter`** — A CSV writing class that accepts dictionaries and writes them as rows, aligned to a specified list of field names.

**Exception** — A signal raised by Python when it encounters a problem it cannot recover from automatically.

**`try`/`except`** — A control flow structure that attempts a block of code and catches specific exceptions if they occur.

**`FileNotFoundError`** — An exception raised when a file path does not exist.

**`ValueError`** — An exception raised when a value has the correct type but cannot be used in the requested operation (e.g., converting `"N/A"` to a float).

**Sentinel value** — A special value (such as `None`) returned by a function to signal that a normal result could not be produced.

---

### Review Questions

1. What is the difference between an absolute path and a relative path? Give one example of each for the same file.
2. Why is the `with` statement preferred over manually calling `file.close()`? What problem does it solve?
3. What does `newline=""` do when passed to `open()` for CSV operations? What can go wrong if you omit it?
4. What is the difference between `csv.reader` and `csv.DictReader`? In what situations would you prefer each?
5. A CSV column named `"unit_price"` contains the value `"N/A"` for some rows. Your script calls `float(row["unit_price"])` inside a loop. What exception will be raised, and how would you handle it?
6. Explain what `pd.read_csv()` does that the manual CSV reading approach in this chapter does not do automatically. Name at least three things.

---

### Exercises

**Exercise 6.1 — Path Construction**

Without running the code first, predict the output of the following on both Windows and Mac/Linux:

```python
import os
path = os.path.join("data", "2024", "Q1", "sales.csv")
print(path)
print(os.path.dirname(path))
print(os.path.basename(path))
print(os.path.splitext(os.path.basename(path)))
```

Then run it and verify. Write a short paragraph explaining why `os.path.join()` is preferred over string concatenation for building paths.

**Exercise 6.2 — Reading and Counting**

Create a plain text file called `transactions.txt` with at least 15 lines in the following format (pipe-delimited, with a mix of statuses):

```
TXN-1001 | 2024-01-15 | East | 4800.00 | Complete
TXN-1002 | 2024-01-15 | West | 3200.00 | Pending
...
```

Write a function called `count_by_status` that reads this file and returns a dictionary mapping each status to its count. Call the function and print the results.

**Exercise 6.3 — CSV Round-Trip**

Write two functions:

1. `load_products(filepath)` — loads a CSV file of product data (columns: `product_id`, `name`, `category`, `unit_price`, `stock_qty`) into a list of dictionaries with appropriate type conversion
2. `write_low_stock_report(products, threshold, output_path)` — filters products with `stock_qty` below the threshold and writes them to a new CSV file, adding a computed `inventory_value` field (`unit_price × stock_qty`)

Create a sample CSV file, run both functions, and verify the output file contains the correct records.

**Exercise 6.4 — Error Handling Practice**

Write a function called `safe_load_csv` that:
- Accepts a file path and an optional list of required column names
- Handles `FileNotFoundError`, `PermissionError`, `UnicodeDecodeError`, and `ValueError` with distinct, informative error messages
- Returns the loaded records on success and an empty list on any failure
- Prints a summary line on success: `"Loaded N records from filename.csv"`

Test it by deliberately triggering each error type: wrong path, a file with missing columns, a file with wrong encoding, and a file with a non-numeric value in a column you try to convert.

**Exercise 6.5 — Full Pipeline**

Build a complete file pipeline with the following steps:

1. **Input:** A CSV file of employee expense reports (`employee`, `department`, `category`, `amount`, `approved`)
2. **Load:** Read the file using `load_csv_safe()` (or your own equivalent), with required column validation
3. **Clean:** Strip whitespace from string fields; convert `amount` to float using `safe_float()`; convert `approved` to boolean (`"True"` → `True`)
4. **Filter:** Keep only approved expenses
5. **Aggregate:** Total expenses by department and by category
6. **Write:** Save both summaries to separate CSV files in an `outputs/` folder
7. **Report:** Print a formatted summary to the screen

Make up reasonable data for the input file (at least 15 records across at least 3 departments and 4 categories).

---

### Challenge Problem

**Exercise 6.6 — Multi-File Aggregation**

In real analytical environments, data arrives as multiple files — one per month, one per region, one per source system. Write a pipeline that:

1. Reads all `.csv` files from a `data/monthly/` folder using `os.listdir()` and a filter for the `.csv` extension
2. Loads each file using your safe loading function, skipping any files that fail to load
3. Combines all records into a single list, adding a `source_file` field to each record indicating which file it came from
4. Deduplicates records by `transaction_id` (keep the first occurrence if duplicates exist)
5. Produces a combined summary CSV and a summary printed to the screen showing: total files processed, total records loaded, records after deduplication, and total revenue

Create at least three sample monthly CSV files with overlapping transaction IDs to test the deduplication logic.

*This pattern — discovering files dynamically, loading them safely, combining and deduplicating — is the foundation of every automated data ingestion pipeline. In production systems, it is typically handled by tools like Apache Airflow or dbt. In Python, this is how it starts.*

---

> **Looking Ahead:** Chapter 7 closes Section 1 with something that might seem less exciting than the technical content of the previous six chapters — but is arguably just as important: style, documentation, and debugging. The best analysts are not just the ones who can get the code to run. They are the ones whose code other people can read, verify, and build on. Chapter 7 shows you what that looks like in practice.

---

*Chapter 6 of 7 — Section 1: Python for Data Analysts*
*Next: Chapter 7 — Python Style and Best Practices for Data Work*
