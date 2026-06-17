# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 4: Data Wrangling Deep Dive

## Chapter 23: Working with Excel and Multi-Source Data

### Learning Objectives

By the end of this chapter, you will be able to:

1. Read Excel files with complex layouts: multi-row headers, offset tables, and multi-sheet workbooks
2. Use `openpyxl` to inspect workbook metadata before reading
3. Flatten nested JSON structures using `pd.json_normalize()`
4. Handle missing keys in nested JSON records gracefully
5. Catalogue the schemas of multiple source systems and identify conflicts
6. Build a schema mapping table that translates each source's fields to a canonical schema
7. Implement a source-specific cleaning pipeline using `.pipe()` method chaining
8. Validate integration results with cross-source consistency checks
9. Save a unified dataset with embedded metadata for reproducibility

---

### Introduction

Most data analysts who work in corporate environments know the experience: the monthly data arrives as an Excel workbook with twelve sheets — one per month — each formatted slightly differently because a different analyst produced each one. Sheet 1 has a three-row header. Sheet 7 is missing a column. Sheet 12 has an extra summary row at the bottom that will corrupt numeric columns if you read it in.

And that is just one source. The same analytical task often requires integrating data from a CRM system (CSV export), a financial system (Excel), a web analytics platform (JSON API response), and a marketing attribution tool (another CSV, different column naming convention). Each source uses different names for the same concept, different encodings for the same categorical values, and different granularity for the same time dimension.

This chapter addresses both problems: reading data from structurally complex Excel files, and integrating data from multiple sources that were never designed to work together. By the end, you will have a systematic approach to multi-source integration that produces a documented, validated, unified dataset.

---

### 23.1 Reading Excel Files

#### `pd.read_excel()` — Key Parameters

`pd.read_excel()` reads one or more sheets from an Excel workbook into a DataFrame (or dictionary of DataFrames). The most important parameters for handling real-world Excel files:

```python
import pandas as pd
import numpy as np
import json
import os

# Basic read — first sheet, first row as header
df = pd.read_excel("data/sales_report.xlsx")

# Full parameter control
df = pd.read_excel(
    "data/sales_report.xlsx",
    sheet_name  = "January",     # Specific sheet by name (or 0-based integer)
    header      = 2,             # Row index of the header (0-based; default 0)
    skiprows    = [0, 1],        # Skip specific rows before the header
    usecols     = "A:G",         # Read only columns A through G
    skipfooter  = 3,             # Skip the last 3 rows
    dtype       = {              # Override inferred dtypes
        "transaction_id": str,
        "amount":         float,
    },
    na_values   = ["N/A","--","-",""],   # Additional missing value markers
    parse_dates = ["date"],      # Parse these columns as datetime
)
```

#### Reading All Sheets at Once

```python
# sheet_name=None returns a dict: {sheet_name: DataFrame}
all_sheets = pd.read_excel(
    "data/annual_report.xlsx",
    sheet_name=None
)

print(f"Sheets found: {list(all_sheets.keys())}")
for sheet_name, df in all_sheets.items():
    print(f"  {sheet_name:<20} {df.shape}")
```

For a 12-month workbook, this returns twelve DataFrames that you can process individually and concatenate.

#### Using `openpyxl` to Inspect Before Reading

Before reading a complex workbook, inspect its structure with `openpyxl` to understand what you are dealing with:

```python
import openpyxl

# Open the workbook without loading all data into memory
wb = openpyxl.load_workbook("data/annual_report.xlsx", read_only=True)

print("Workbook inspection:")
print(f"  Sheet names: {wb.sheetnames}")

for sheet_name in wb.sheetnames:
    ws = wb[sheet_name]
    print(f"\n  Sheet: {sheet_name}")
    print(f"    Dimensions: {ws.dimensions}")
    print(f"    Max row: {ws.max_row}, Max col: {ws.max_column}")

    # Read first 3 rows to understand header structure
    rows = []
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i >= 3:
            break
        rows.append(row)
    for i, row in enumerate(rows):
        print(f"    Row {i}: {row}")

wb.close()
```

#### Handling Multi-Row Headers

Corporate Excel exports frequently have multi-row headers where the first row contains a section label and the second row contains column names:

```python
# Example: a workbook where row 0 is a title, row 1 is blank, row 2 is the header
# Structure:
#   Row 0: "Q1 2024 Sales Report — East Region"
#   Row 1: (empty)
#   Row 2: "transaction_id | date | product | amount | status"
#   Row 3+: data

df_complex_header = pd.read_excel(
    "data/complex_header.xlsx",
    header     = 2,      # Row 2 (0-indexed) is the actual header
    skiprows   = [0, 1], # Skip rows 0 and 1
    skipfooter = 2,      # Skip summary rows at the bottom
)

# After reading, column names may still need cleaning
df_complex_header.columns = (
    df_complex_header.columns
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", "_", regex=True)
    .str.replace(r"[^\w]", "", regex=True)
)

print("Cleaned column names:")
print(list(df_complex_header.columns))
```

#### Multi-Level Column Headers

Some Excel exports use merged cells to create hierarchical column headers:

```python
# Excel layout:
#         |  Region A  |  Region B  |
#  Month  | Rev | Units| Rev | Units|
# Jan     |...  |...   |...  |...   |

df_multilevel = pd.read_excel(
    "data/regional_summary.xlsx",
    header=[0, 1]    # Two header rows create a MultiIndex
)

print("MultiIndex columns:")
print(df_multilevel.columns.tolist())
# [('Region A', 'Rev'), ('Region A', 'Units'),
#  ('Region B', 'Rev'), ('Region B', 'Units')]

# Flatten to single-level names
df_multilevel.columns = [
    "_".join(str(c).strip() for c in col if str(c) != "Unnamed: 0_level_0")
    for col in df_multilevel.columns
]
print("\nFlattened column names:")
print(list(df_multilevel.columns))
```

#### Processing a Multi-Sheet Workbook

```python
def read_monthly_workbook(filepath, expected_columns=None):
    """
    Read a 12-month Excel workbook where each sheet is one month.

    Parameters
    ----------
    filepath : str
        Path to the Excel workbook.
    expected_columns : list, optional
        Expected column names after normalization.
        Sheets with unexpected schemas are flagged.

    Returns
    -------
    pd.DataFrame
        Combined DataFrame with a 'source_sheet' column.
    dict
        Schema issues found per sheet.
    """
    all_sheets = pd.read_excel(filepath, sheet_name=None, dtype=str)
    frames     = []
    issues     = {}

    for sheet_name, df in all_sheets.items():
        # Normalize column names
        df.columns = (
            df.columns.astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", "_", regex=True)
        )

        # Tag source
        df["source_sheet"] = sheet_name

        # Check schema
        if expected_columns:
            missing = set(expected_columns) - set(df.columns)
            extra   = set(df.columns) - set(expected_columns) - {"source_sheet"}
            if missing or extra:
                issues[sheet_name] = {
                    "missing_cols": sorted(missing),
                    "extra_cols":   sorted(extra)
                }

        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    return combined, issues


# Simulate the workbook with a local file for the exercise
# In practice: replace with your actual workbook path
print("Multi-sheet workbook reading pattern demonstrated.")
print("Key steps:")
print("  1. pd.read_excel(path, sheet_name=None) → dict of DataFrames")
print("  2. Normalize column names in each sheet")
print("  3. Tag each row with its source sheet")
print("  4. Check for schema differences across sheets")
print("  5. pd.concat() to combine all sheets")
```

---

### 23.2 Handling Schema Conflicts in Multi-Source Data

#### What Schema Conflicts Look Like

When data arrives from multiple systems that were built independently, the same concept is almost never represented identically:

| Concept | CRM column | ERP column | Marketing column |
|---|---|---|---|
| Customer identifier | `customer_id` | `cust_no` | `client_id` |
| Customer name | `full_name` | `company_name` | `name` |
| Purchase date | `order_date` | `txn_date` | `conversion_date` |
| Revenue amount | `deal_value` | `net_amount` | `revenue_usd` |
| Customer status | `account_status` | `active_flag` | `is_customer` |

These are not bugs — they are the result of three different teams building three different systems for three different purposes. Integration requires explicitly mapping each source's field to a canonical schema.

#### Creating Synthetic Source Data

```python
rng = np.random.default_rng(42)
n_customers = 50
n_transactions = 200

# ── Source 1: CRM export (CSV) ─────────────────────────────────
crm_data = pd.DataFrame({
    "customer_id":     range(1001, 1001 + n_customers),
    "full_name":       [f"Customer {i}" for i in range(n_customers)],
    "email":           [f"c{i}@example.com" for i in range(n_customers)],
    "account_status":  rng.choice(["Active","Inactive","Prospect"], n_customers,
                                   p=[0.65, 0.20, 0.15]),
    "region":          rng.choice(["East","West","North","South"], n_customers),
    "signup_date":     pd.date_range("2020-01-01", periods=n_customers, freq="W"),
    "deal_value":      rng.lognormal(9, 0.5, n_customers).round(2),
    "account_mgr":     rng.choice(["Alice","Bob","Carol"], n_customers),
})

# ── Source 2: ERP transaction data (Excel-like format) ─────────
erp_data = pd.DataFrame({
    "cust_no":         rng.choice(range(1001, 1001 + n_customers), n_transactions),
    "txn_id":          [f"TXN-{i:05d}" for i in range(n_transactions)],
    "txn_date":        pd.date_range("2023-01-01", periods=n_transactions, freq="D"),
    "net_amount":      rng.lognormal(7.5, 0.5, n_transactions).round(2),
    "product_code":    rng.choice(["SKU-001","SKU-002","SKU-003","SKU-004"],
                                   n_transactions),
    "active_flag":     rng.choice([1, 0], n_transactions, p=[0.85, 0.15]),
    "qty":             rng.integers(1, 10, n_transactions),
    "unit_cst":        rng.lognormal(5.5, 0.3, n_transactions).round(2),
})

# ── Source 3: Marketing attribution (JSON) ─────────────────────
marketing_raw = [
    {
        "client_id":        1001 + (i % n_customers),
        "name":             f"Customer {i % n_customers}",
        "conversion_date":  f"2023-0{(i % 9)+1}-{(i % 28)+1:02d}",
        "revenue_usd":      round(rng.lognormal(8, 0.4), 2),
        "is_customer":      bool(rng.choice([True, False], p=[0.9, 0.1])),
        "channel":          rng.choice(["email","social","search","direct"]),
        "campaign": {
            "id":     f"CAMP-{i % 10:03d}",
            "name":   rng.choice(["Spring Sale","Summer Push","Q4 Drive"]),
            "spend":  round(float(rng.lognormal(6, 0.5)), 2),
        }
    }
    for i in range(150)
]

print("Source data created:")
print(f"  CRM:        {crm_data.shape}")
print(f"  ERP:        {erp_data.shape}")
print(f"  Marketing:  {len(marketing_raw)} JSON records")
```

#### The Schema Reconciliation Workflow

```python
def catalogue_schema(df, source_name):
    """Produce a schema catalogue entry for one source DataFrame."""
    return pd.DataFrame({
        "source":     source_name,
        "column":     df.columns,
        "dtype":      df.dtypes.values,
        "n_unique":   [df[c].nunique() for c in df.columns],
        "null_pct":   [(df[c].isnull().mean() * 100).round(1) for c in df.columns],
        "sample":     [str(df[c].dropna().iloc[0]) if df[c].notna().any() else "—"
                       for c in df.columns],
    })


# Build the schema catalogue
schema_catalogue = pd.concat([
    catalogue_schema(crm_data, "CRM"),
    catalogue_schema(erp_data, "ERP"),
], ignore_index=True)

print("Schema Catalogue:")
print(schema_catalogue.to_string(index=False))
```

#### Building the Canonical Schema and Mapping Table

```python
# Canonical schema — the unified field names and types we will produce
CANONICAL_SCHEMA = {
    "customer_id":  "int64",
    "customer_name":"object",
    "email":        "object",
    "region":       "object",
    "is_active":    "bool",
    "signup_date":  "datetime64[ns]",
    "revenue":      "float64",
    "source":       "object",
}

# Field mapping: canonical_name → {source: source_column_name}
FIELD_MAP = {
    "customer_id":  {"CRM": "customer_id", "ERP": "cust_no",     "MKTG": "client_id"},
    "customer_name":{"CRM": "full_name",   "ERP": None,          "MKTG": "name"},
    "email":        {"CRM": "email",       "ERP": None,          "MKTG": None},
    "region":       {"CRM": "region",      "ERP": None,          "MKTG": None},
    "is_active":    {"CRM": "account_status", "ERP": "active_flag", "MKTG": "is_customer"},
    "revenue":      {"CRM": "deal_value",  "ERP": "net_amount",  "MKTG": "revenue_usd"},
}

# Value mapping: translating source-specific category values to canonical
VALUE_MAP = {
    "is_active": {
        "CRM":  {"Active": True, "Inactive": False, "Prospect": False},
        "ERP":  {1: True, 0: False, "1": True, "0": False},
        "MKTG": {True: True, False: False},
    }
}

print("Field mapping defined:")
for canonical, sources in FIELD_MAP.items():
    print(f"  {canonical:<18} ← {sources}")
```

---

### 23.3 Reading JSON and Semi-Structured Data

#### Flat JSON

```python
import json

# Simple flat JSON array
flat_json = [
    {"id": 1, "name": "Alice", "revenue": 4820.0},
    {"id": 2, "name": "Bob",   "revenue": 3200.0},
]

df_flat = pd.DataFrame(flat_json)
print("Flat JSON → DataFrame:")
print(df_flat.to_string(index=False))
```

#### Nested JSON with `pd.json_normalize()`

The marketing JSON has nested `campaign` objects. `pd.json_normalize()` flattens them:

```python
# Flatten the nested JSON structure
marketing_flat = pd.json_normalize(
    marketing_raw,
    sep="_"    # Separator for nested field names: campaign.id → campaign_id
)

print(f"JSON normalized: {marketing_flat.shape}")
print(f"\nColumns after normalization:")
print(list(marketing_flat.columns))
# ['client_id', 'name', 'conversion_date', 'revenue_usd', 'is_customer',
#  'channel', 'campaign_id', 'campaign_name', 'campaign_spend']
```

For deeply nested structures, specify `record_path` and `meta` to control which list to expand and which fields to carry along:

```python
# Example: a JSON where each customer has a list of transactions
nested_with_list = [
    {
        "customer_id": 1001,
        "name":        "Customer A",
        "transactions": [
            {"txn_id": "TXN-001", "amount": 1200, "date": "2024-01-10"},
            {"txn_id": "TXN-002", "amount": 850,  "date": "2024-02-05"},
        ]
    },
    {
        "customer_id": 1002,
        "name":        "Customer B",
        "transactions": [
            {"txn_id": "TXN-003", "amount": 3400, "date": "2024-01-22"},
        ]
    }
]

# Expand the transactions list — carry customer fields as metadata
txn_expanded = pd.json_normalize(
    nested_with_list,
    record_path = "transactions",              # List to expand into rows
    meta        = ["customer_id", "name"],     # Fields to carry along
    sep         = "_"
)

print("\nExpanded nested JSON:")
print(txn_expanded.to_string(index=False))
```

#### JSON Lines (NDJSON)

JSON Lines format (one JSON object per line) is common for streaming data and API exports:

```python
# Write and read NDJSON
ndjson_data = "\n".join(json.dumps(record) for record in marketing_raw[:5])

# Read NDJSON directly
from io import StringIO
df_ndjson = pd.read_json(StringIO(ndjson_data), lines=True)
print(f"\nNDJSON read: {df_ndjson.shape}")
```

#### Handling Missing Keys in JSON Records

Real-world JSON responses often have inconsistent keys — some records include a field, others omit it entirely:

```python
# JSON with missing keys in some records
inconsistent_json = [
    {"id": 1, "name": "Alice", "email": "alice@example.com", "phone": "902-555-0001"},
    {"id": 2, "name": "Bob",   "email": "bob@example.com"},    # No phone
    {"id": 3, "name": "Carol"},                                 # No email or phone
    {"id": 4, "name": "David", "phone": "902-555-0004"},        # No email
]

# pd.json_normalize handles missing keys → NaN
df_inconsistent = pd.json_normalize(inconsistent_json)
print("Inconsistent JSON (missing keys become NaN):")
print(df_inconsistent.to_string(index=False))

# For deeply nested missing values, use a safe extraction helper
def safe_get(record, *keys, default=None):
    """Safely extract a nested value from a dict, returning default if any key is missing."""
    value = record
    for key in keys:
        if isinstance(value, dict):
            value = value.get(key, default)
        else:
            return default
    return value


# Apply to extract campaign.spend safely
marketing_spend = [
    safe_get(r, "campaign", "spend", default=0.0)
    for r in marketing_raw
]
print(f"\nCampaign spend values extracted: {len(marketing_spend)}")
print(f"  Non-zero: {sum(1 for s in marketing_spend if s > 0)}")
```

---

### 23.4 The Schema Registry Pattern

A schema registry is a structured record of every data source's schema and how its fields map to the canonical schema. It serves three purposes: documentation (what does each source contain?), validation (has the source schema changed?), and mapping (how do we transform each source to the canonical format?).

```python
class SchemaRegistry:
    """
    A registry for managing source schemas and canonical field mappings.

    Maintains a catalogue of source schemas, detects drift when a source
    changes, and provides mapping utilities for integration pipelines.
    """

    def __init__(self, canonical_schema):
        """
        Parameters
        ----------
        canonical_schema : dict
            {field_name: dtype_string} defining the target schema.
        """
        self.canonical_schema = canonical_schema
        self.source_schemas   = {}    # {source_name: {column: dtype}}
        self.field_maps       = {}    # {source_name: {canonical_col: source_col}}
        self.value_maps       = {}    # {source_name: {canonical_col: {raw: canonical}}}

    def register_source(self, source_name, df, field_map, value_map=None):
        """Register a source DataFrame and its field mappings."""
        # Record the current schema
        self.source_schemas[source_name] = {
            col: str(df[col].dtype) for col in df.columns
        }
        self.field_maps[source_name]  = field_map
        if value_map:
            self.value_maps[source_name] = value_map

        print(f"  Registered: {source_name} "
              f"({len(df)} rows, {len(df.columns)} columns)")

    def detect_drift(self, source_name, new_df):
        """
        Compare a new DataFrame against the registered schema.
        Returns a dict of drift findings.
        """
        if source_name not in self.source_schemas:
            return {"error": f"Source '{source_name}' not registered"}

        registered = self.source_schemas[source_name]
        current    = {col: str(new_df[col].dtype) for col in new_df.columns}

        added   = set(current)    - set(registered)
        removed = set(registered) - set(current)
        type_changed = {
            col: (registered[col], current[col])
            for col in set(registered) & set(current)
            if registered[col] != current[col]
        }

        drift = {
            "source":       source_name,
            "columns_added":    sorted(added),
            "columns_removed":  sorted(removed),
            "type_changes":     type_changed,
            "has_drift":        bool(added or removed or type_changed),
        }
        return drift

    def apply_mapping(self, source_name, df):
        """
        Apply field mapping and value mapping to transform a source DataFrame
        to the canonical schema.

        Returns (mapped_df, mapping_report).
        """
        if source_name not in self.field_maps:
            raise ValueError(f"Source '{source_name}' not registered")

        field_map = self.field_maps[source_name]
        value_map = self.value_maps.get(source_name, {})

        df_out  = pd.DataFrame()
        report  = []

        for canonical_col, source_col in field_map.items():
            if source_col is None:
                # Column absent from this source — fill with NaN
                df_out[canonical_col] = np.nan
                report.append({"canonical": canonical_col,
                                "source_col": None, "action": "filled_nan"})
            elif source_col in df.columns:
                series = df[source_col].copy()

                # Apply value mapping if defined
                if canonical_col in value_map:
                    series = series.map(value_map[canonical_col])

                df_out[canonical_col] = series
                report.append({"canonical": canonical_col,
                                "source_col": source_col, "action": "mapped"})
            else:
                df_out[canonical_col] = np.nan
                report.append({"canonical": canonical_col,
                                "source_col": source_col,
                                "action": "source_col_missing"})

        df_out["source"] = source_name
        return df_out, pd.DataFrame(report)

    def summary(self):
        """Print a summary of registered sources."""
        print(f"Schema Registry — {len(self.source_schemas)} sources registered")
        for source_name, schema in self.source_schemas.items():
            mapped = len(self.field_maps.get(source_name, {}))
            print(f"  {source_name:<10}: {len(schema)} columns, "
                  f"{mapped} canonical fields mapped")


# Register all three sources
registry = SchemaRegistry(canonical_schema=CANONICAL_SCHEMA)

print("Registering sources:")
registry.register_source(
    "CRM", crm_data,
    field_map = FIELD_MAP["customer_id"]  # Simplified — real map covers all fields
)
```

---

### 23.5 Producing a Unified, Validated Dataset

#### Source-Specific Cleaning Pipelines

Each source gets its own cleaning pipeline applied before integration:

```python
def clean_crm(df):
    """Clean and prepare CRM source data."""
    return (
        df
        .pipe(lambda d: d.rename(columns=str.lower))
        .pipe(lambda d: d.assign(
            full_name       = d["full_name"].str.strip().str.title(),
            email           = d["email"].str.strip().str.lower(),
            region          = d["region"].str.strip().str.title(),
            account_status  = d["account_status"].str.strip().str.title(),
            is_active       = d["account_status"].map(
                                {"Active": True, "Inactive": False, "Prospect": False}
                              ),
            signup_date     = pd.to_datetime(d["signup_date"], errors="coerce"),
        ))
        .pipe(lambda d: d.assign(source="CRM"))
        .pipe(lambda d: d.rename(columns={
            "customer_id": "customer_id",
            "full_name":   "customer_name",
            "deal_value":  "revenue",
        }))
    )


def clean_erp(df):
    """Clean and prepare ERP transaction data."""
    return (
        df
        .pipe(lambda d: d.rename(columns=str.lower))
        .pipe(lambda d: d.assign(
            customer_id = pd.to_numeric(d["cust_no"], errors="coerce"),
            revenue     = pd.to_numeric(d["net_amount"], errors="coerce"),
            is_active   = d["active_flag"].astype(bool),
            txn_date    = pd.to_datetime(d["txn_date"], errors="coerce"),
        ))
        .pipe(lambda d: d.assign(source="ERP"))
    )


def clean_marketing(records):
    """Clean and prepare marketing JSON data."""
    df = pd.json_normalize(records, sep="_")
    return (
        df
        .pipe(lambda d: d.rename(columns={
            "client_id":    "customer_id",
            "name":         "customer_name",
            "revenue_usd":  "revenue",
            "is_customer":  "is_active",
        }))
        .pipe(lambda d: d.assign(
            customer_id     = pd.to_numeric(d["customer_id"], errors="coerce"),
            revenue         = pd.to_numeric(d["revenue"],     errors="coerce"),
            conversion_date = pd.to_datetime(d["conversion_date"], errors="coerce"),
            source          = "MKTG",
        ))
    )


# Apply cleaning pipelines
crm_clean    = clean_crm(crm_data)
erp_clean    = clean_erp(erp_data)
mktg_clean   = clean_marketing(marketing_raw)

print("Cleaned source shapes:")
print(f"  CRM:  {crm_clean.shape}")
print(f"  ERP:  {erp_clean.shape}")
print(f"  MKTG: {mktg_clean.shape}")
```

#### Cross-Source Consistency Checks

Before combining, verify that the sources are consistent with each other:

```python
def cross_source_consistency_check(sources_dict, id_col="customer_id"):
    """
    Check consistency across multiple source DataFrames.

    Reports: ID coverage, revenue discrepancies, duplicate IDs.
    """
    print("Cross-Source Consistency Check")
    print("=" * 55)

    id_sets = {
        name: set(df[id_col].dropna().astype(int))
        for name, df in sources_dict.items()
        if id_col in df.columns
    }

    # Coverage: which IDs appear in which sources?
    all_ids = set.union(*id_sets.values())
    print(f"\nTotal unique customer IDs across all sources: {len(all_ids)}")
    for name, ids in id_sets.items():
        coverage = len(ids) / len(all_ids) * 100
        print(f"  {name:<8}: {len(ids):>5,} IDs ({coverage:.1f}% coverage)")

    # IDs in CRM but not in ERP (no transactions)
    if "CRM" in id_sets and "ERP" in id_sets:
        crm_only = id_sets["CRM"] - id_sets["ERP"]
        erp_only = id_sets["ERP"] - id_sets["CRM"]
        print(f"\n  CRM customers with no ERP transactions: {len(crm_only)}")
        print(f"  ERP transactions with no CRM record:   {len(erp_only)}")
        if erp_only:
            print(f"  ⚠ {len(erp_only)} orphan transaction IDs — investigate")

    # Revenue discrepancy check between CRM (deal value) and ERP (net amount)
    if "CRM" in sources_dict and "ERP" in sources_dict:
        crm_rev = sources_dict["CRM"].groupby("customer_id")["revenue"].sum()
        erp_rev = sources_dict["ERP"].groupby("customer_id")["revenue"].sum()
        common  = crm_rev.index.intersection(erp_rev.index)

        if len(common) > 0:
            discrepancy = (crm_rev[common] - erp_rev[common]).abs()
            large_discrepancy = (discrepancy > discrepancy.quantile(0.95))
            print(f"\n  Revenue discrepancies (CRM vs ERP) for {len(common)} shared customers:")
            print(f"  Mean absolute difference:  ${discrepancy.mean():,.2f}")
            print(f"  Customers with large diff: {large_discrepancy.sum()}")


cross_source_consistency_check({
    "CRM":  crm_clean,
    "ERP":  erp_clean,
    "MKTG": mktg_clean,
})
```

#### The Integration Pipeline

```python
def integrate_sources(cleaned_sources, canonical_columns, id_col="customer_id"):
    """
    Integrate multiple cleaned source DataFrames into a unified dataset.

    Parameters
    ----------
    cleaned_sources : dict
        {source_name: cleaned_DataFrame}
    canonical_columns : list
        Ordered list of columns in the output.
    id_col : str
        The customer/entity identifier column.

    Returns
    -------
    pd.DataFrame
        Unified dataset.
    dict
        Integration metadata (row counts, missing rates).
    """
    metadata = {
        "sources_integrated": list(cleaned_sources.keys()),
        "rows_per_source":    {},
        "timestamp":          pd.Timestamp.now().isoformat(),
    }

    frames = []
    for source_name, df in cleaned_sources.items():
        # Select only canonical columns that exist in this source
        available = [c for c in canonical_columns if c in df.columns]
        missing   = [c for c in canonical_columns if c not in df.columns]

        frame = df[available].copy()

        # Add missing canonical columns as NaN
        for col in missing:
            frame[col] = np.nan

        # Ensure column order
        frame = frame[canonical_columns]

        metadata["rows_per_source"][source_name] = len(frame)
        frames.append(frame)
        print(f"  {source_name}: {len(frame):,} rows, "
              f"{len(missing)} canonical cols absent → NaN")

    unified = pd.concat(frames, ignore_index=True)
    metadata["total_rows"] = len(unified)

    return unified, metadata


# Define canonical output columns
CANONICAL_COLS = [
    "customer_id", "customer_name", "email", "region",
    "is_active", "revenue", "source"
]

print("\nIntegrating sources:")
unified_df, integration_meta = integrate_sources(
    {"CRM": crm_clean, "ERP": erp_clean, "MKTG": mktg_clean},
    canonical_columns=CANONICAL_COLS
)

print(f"\nUnified dataset: {unified_df.shape}")
print(f"\nMissing value rates:")
missing_rates = unified_df.isnull().mean() * 100
for col, rate in missing_rates.items():
    print(f"  {col:<20} {rate:.1f}%")
```

#### Saving with Metadata

```python
import json as _json

def save_with_metadata(df, output_path, metadata):
    """
    Save a DataFrame to CSV along with a sidecar metadata JSON file.

    Parameters
    ----------
    df : pd.DataFrame
    output_path : str
        Path to the output CSV file.
    metadata : dict
        Pipeline metadata to save alongside.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save data
    df.to_csv(output_path, index=False)

    # Save metadata
    meta_path = output_path.replace(".csv", "_metadata.json")
    meta_full = {
        **metadata,
        "output_file":    os.path.basename(output_path),
        "output_rows":    len(df),
        "output_columns": list(df.columns),
        "column_dtypes":  {c: str(df[c].dtype) for c in df.columns},
        "missing_rates":  {c: round(df[c].isnull().mean() * 100, 2)
                           for c in df.columns},
    }

    with open(meta_path, "w") as f:
        _json.dump(meta_full, f, indent=2, default=str)

    print(f"Saved: {output_path}")
    print(f"       {meta_path}")


save_with_metadata(unified_df, "outputs/unified_customer_data.csv", integration_meta)
```

---

### Chapter Summary

This chapter addressed the two most common real-world data complexity problems:

- **Excel files** require careful parameter handling: `header` for offset headers, `skiprows`/`skipfooter` for surrounding content, `sheet_name=None` for multi-sheet workbooks. `openpyxl` inspects workbook structure before reading. MultiIndex columns from merged-cell headers are flattened by joining level names.
- **Nested JSON** is flattened with `pd.json_normalize()`. The `record_path` parameter expands nested lists into rows; `meta` carries outer fields along. Missing keys become NaN. `safe_get()` handles deeply nested optional fields.
- **Schema conflicts** arise from independently designed systems using different names, encodings, and granularities for the same concepts. The reconciliation workflow: catalogue all schemas, identify conflicts, define a canonical schema, build field and value maps.
- **The SchemaRegistry class** maintains source schemas, detects drift when source formats change, and provides mapping utilities. It is the foundation for production data pipelines where source systems evolve over time.
- **The integration pipeline** applies source-specific cleaning, maps to canonical columns, performs cross-source consistency checks, concatenates all sources, and saves with embedded metadata documenting every decision.

---

### Key Terms

**Multi-row header** — An Excel layout where multiple rows contain column labels, requiring `header=[0, 1]` or specific `skiprows` to read correctly.

**`openpyxl`** — A Python library for reading and writing Excel files. Used here for workbook inspection before reading with Pandas.

**`pd.json_normalize()`** — Flattens nested JSON dictionaries into a tabular DataFrame. Nested keys are joined with a separator.

**JSON Lines (NDJSON)** — A format where each line is a separate JSON object. Read with `pd.read_json(..., lines=True)`.

**Schema conflict** — A disagreement between two source systems on the name, type, or encoding of a concept they both represent.

**Canonical schema** — The agreed-upon, unified field names and types that all sources are mapped to during integration.

**Field mapping** — A dictionary relating source column names to canonical column names.

**Value mapping** — A dictionary translating source-specific category encodings to canonical values.

**Schema registry** — A structured record of source schemas, field mappings, and value mappings. Detects schema drift when a source format changes.

**Schema drift** — An unannounced change in a source system's column names, types, or structure that breaks an integration pipeline.

**Cross-source consistency check** — A validation that compares shared entities and values across multiple integrated sources to detect orphan records and discrepancies.

---

### Review Questions

1. An Excel file has a three-row header where row 0 is a report title, row 1 is blank, and row 2 contains column names. What `pd.read_excel()` parameters would you use to read the data correctly?
2. `pd.json_normalize()` is called on a list of records where some records have a nested `address` dict and others do not. What happens to the records without `address`?
3. Your ERP system calls a field `net_amount` and your CRM calls the same field `deal_value`. You build a canonical schema that calls it `revenue`. Describe the three-level structure (canonical schema, field map, value map) needed to handle this.
4. After running `cross_source_consistency_check()`, you find 15 customer IDs in the ERP transaction data that do not exist in the CRM. Name three possible explanations and how you would investigate each.
5. What is schema drift, and why does the `SchemaRegistry.detect_drift()` method matter for a monthly integration pipeline?
6. What information should be included in the sidecar metadata JSON file saved alongside an integrated dataset, and why is this information important for reproducibility?

---

### Exercises

**Exercise 23.1 — Multi-Sheet Excel Processing**

Create (or obtain) a multi-sheet Excel workbook with at least 4 sheets where the sheets have slightly different column structures. Write a function that:
1. Inspects all sheet names and dimensions using `openpyxl`
2. Reads each sheet with `pd.read_excel(sheet_name=None)`
3. Normalizes column names to snake_case in each sheet
4. Identifies which sheets have schema differences from the first sheet
5. Produces a combined DataFrame with a `source_sheet` column

**Exercise 23.2 — Nested JSON Normalization**

Create a nested JSON structure representing customer records with embedded `address`, `preferences`, and `purchase_history` lists. Apply `pd.json_normalize()` with appropriate `record_path` and `meta` parameters. Handle the case where some records have empty or missing nested objects. Verify the result shape against your expectations.

**Exercise 23.3 — Schema Reconciliation**

Given three DataFrames representing the same customer population from different source systems (create your own with at least 5 fields that have naming and encoding conflicts), produce:
1. A schema catalogue DataFrame documenting each source's columns
2. A canonical schema definition
3. A field mapping dictionary
4. A value mapping dictionary for at least one categorical field
5. A unified DataFrame produced by applying the mappings

**Exercise 23.4 — Integration Pipeline with Validation**

Build a complete integration pipeline for three data sources (use the CRM, ERP, and marketing data from this chapter or create your own). The pipeline must:
1. Apply source-specific cleaning using `.pipe()` method chaining
2. Run cross-source consistency checks before combining
3. Produce the unified DataFrame
4. Save with embedded metadata
5. Generate a validation report showing missing value rates and ID coverage for the unified dataset

---

### Challenge Problem

**Exercise 23.5 — Automated Schema Drift Detection**

Extend the `SchemaRegistry` class with a `monitor_source()` method that:

1. Accepts a new batch of data from a registered source
2. Runs `detect_drift()` automatically
3. If no drift is detected: proceeds with mapping and returns the mapped DataFrame
4. If columns were added: logs a warning, maps the known fields, ignores the new ones
5. If columns were removed: raises a `SchemaDriftError` with a detailed message indicating which canonical fields will be affected
6. If type changes occurred: attempts automatic coercion and logs a warning if it fails

Test your implementation by simulating schema changes to the CRM source (rename a column, change a column type, add a new column) and verifying that the registry catches and handles each change appropriately.

*Schema drift monitoring is a core capability of enterprise data quality platforms. Production pipelines that process monthly data updates need exactly this capability — without it, a schema change in a source system silently breaks the integration pipeline until someone notices the corrupted output downstream.*

---

> **Looking Ahead:** Chapter 24 addresses the performance boundary: when your dataset is too large to fit comfortably in memory, when your cleaning loops are too slow for production use, and when you need to process dozens of files in parallel rather than one at a time. The techniques in Chapter 24 are what separate analytical code that works in a notebook from code that runs reliably in production.

---

*Chapter 23 of 26 — Section 4: Data Wrangling Deep Dive*
*Next: Chapter 24 — Large-Scale Data Processing*
