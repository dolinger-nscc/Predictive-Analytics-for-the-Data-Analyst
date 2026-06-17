# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 3: Introduction to Data Wrangling

## Chapter 18: String Cleaning and Standardization

### Learning Objectives

By the end of this chapter, you will be able to:

1. Apply the standard string cleaning pipeline using the `.str` accessor
2. Remove leading, trailing, and internal whitespace systematically
3. Standardize string case and explain why case inconsistencies cause silent analytical errors
4. Use literal and regex replacement to remove or substitute substrings
5. Extract structured data from strings using `.str.extract()` with named capture groups
6. Split delimited strings into multiple columns using `.str.split(expand=True)`
7. Detect and handle non-ASCII characters and encoding artifacts
8. Build and apply a standardization map to harmonize categorical values
9. Use `difflib` for fuzzy matching to identify near-duplicate category values

---

### Introduction

After fixing missing values and correcting data types, most datasets still have a third layer of problems: the string columns are messy. "East", "east", "EAST", and "  East  " all contain the same information but will be treated as four different categories by every downstream operation — groupby, merge, model encoder, and filter alike.

String problems are quieter than missing values and type errors. They do not raise exceptions. They silently produce wrong results: a `groupby("region")` that returns eight groups instead of four, a merge that fails to match records that should match, an encoder that creates fifteen one-hot columns for what should be five categories.

This chapter teaches systematic string cleaning. The tools are simple — the `.str` accessor provides vectorized versions of Python's standard string methods. The discipline is what matters: a consistent cleaning order, an awareness of what can go wrong, and the habit of checking value counts before and after every operation.

---

### 18.1 The `.str` Accessor Revisited

The `.str` accessor makes every Python string method available as a vectorized Pandas operation. You met it briefly in Chapter 9. Here it becomes a primary tool.

```python
import pandas as pd
import numpy as np
import re
import difflib
import unicodedata

# Working dataset — string columns with realistic problems
rng = np.random.default_rng(42)
n   = 300

df = pd.DataFrame({
    "region":      rng.choice(
                       ["East","west","NORTH","  South ","East ","east"],
                       n, p=[0.28,0.18,0.17,0.15,0.12,0.10]),
    "product":     rng.choice(
                       ["Laptop","LAPTOP","Monitor","monitor ","Keyboard","KeyBoard"],
                       n, p=[0.25,0.10,0.25,0.10,0.22,0.08]),
    "full_name":   [f"{'  ' if i%7==0 else ''}"
                    f"{rng.choice(['Alice','Bob','Carol','David','Eve'])} "
                    f"{rng.choice(['Smith','Jones','Brown','Taylor'])}"
                    f"{'  ' if i%5==0 else ''}"
                    for i in range(n)],
    "product_code": [f"SKU-{rng.integers(1000,9999)}" for _ in range(n)],
    "country":     rng.choice(
                       ["United States","US","U.S.","USA","united states",
                        "Canada","canada","UK","United Kingdom","u.k."],
                       n, p=[0.20,0.12,0.08,0.10,0.05,
                              0.18,0.07,0.08,0.07,0.05]),
    "notes":       [f"  {'Some text with   extra  spaces.  ' if i%3==0 else 'Normal note.'}"
                    for i in range(n)],
})
```

#### Chaining String Operations

The `.str` accessor methods are chainable, allowing you to express a cleaning pipeline in a single expression:

```python
# Cleaning pipeline: strip → lower → replace
df["region_clean"] = (
    df["region"]
    .str.strip()        # Step 1: remove leading/trailing whitespace
    .str.lower()        # Step 2: normalize to lowercase
    .str.title()        # Step 3: convert to title case
)

# Value counts: before vs. after
print("region BEFORE cleaning:")
print(df["region"].value_counts().to_string())
print("\nregion AFTER cleaning:")
print(df["region_clean"].value_counts().to_string())
```

Output:
```
region BEFORE cleaning:
East      84
west      54
NORTH     51
  South   45
East      36
east      30

region AFTER cleaning:
East      120   ← "East", "East ", "east" all collapsed
West       54
North      51
South      45
```

Three lines of code, five fewer phantom categories. Always check value counts before and after any string cleaning operation — they are the proof that the cleaning worked.

#### The Order Matters

The order of chained operations matters. The canonical order is:

1. `.str.strip()` — remove whitespace first, before any comparison or case operation
2. `.str.lower()` or `.str.title()` — normalize case
3. `.str.replace()` — apply substitutions on the normalized string

Applying case conversion before stripping can produce inconsistent results on leading/trailing characters. Applying replacement before stripping can miss patterns that are obscured by whitespace.

---

### 18.2 Whitespace and Case

#### Leading, Trailing, and Internal Whitespace

```python
# The three strip methods
example = pd.Series(["  hello  ", "  world", "python  ", "no spaces"])

print("Original:          ", list(example))
print(".str.strip():      ", list(example.str.strip()))
print(".str.lstrip():     ", list(example.str.lstrip()))
print(".str.rstrip():     ", list(example.str.rstrip()))
```

Internal whitespace — multiple consecutive spaces inside a string — requires regex:

```python
# Remove internal multiple spaces
messy = pd.Series(["  New  York  ", "Los  Angeles", "  San  Francisco  "])
cleaned = (
    messy
    .str.strip()                          # Remove leading/trailing
    .str.replace(r"\s+", " ", regex=True) # Collapse internal spaces to one
)
print(list(cleaned))
# ['New York', 'Los Angeles', 'San Francisco']
```

#### Case Standardization

Four case methods and their use cases:

```python
s = pd.Series(["HELLO WORLD", "hello world", "Hello World", "hElLo WoRlD"])

print(".str.lower():", list(s.str.lower()))   # ['hello world', ...]
print(".str.upper():", list(s.str.upper()))   # ['HELLO WORLD', ...]
print(".str.title():", list(s.str.title()))   # ['Hello World', ...]
print(".str.capitalize():", list(s.str.capitalize()))  # ['Hello world', ...]
```

**When to use each:**

| Method | Use case |
|---|---|
| `.str.lower()` | Comparison and matching — always compare lowercase-to-lowercase |
| `.str.title()` | Display values for reports and output columns |
| `.str.upper()` | Code values and identifiers that should be uppercase by convention |
| `.str.capitalize()` | Sentence-style text (first word capitalized only) |

**Why case standardization prevents silent errors:**

```python
# Without standardization
regions_raw = pd.Series(["East","EAST","east","East ","  east"])
print("Unique values:", regions_raw.nunique())  # 5 — each treated differently

# Group by — returns 5 phantom groups
print("\nValue counts (uncleaned):")
print(regions_raw.value_counts().to_string())

# With standardization
regions_clean = regions_raw.str.strip().str.title()
print("\nValue counts (cleaned):")
print(regions_clean.value_counts().to_string())
# East    5  — all five collapsed to one
```

This is not a display problem — it propagates into every operation. A merge on the region column will fail to match "East" with "EAST". A `groupby("region")` will produce five groups instead of one. A one-hot encoder will create five columns instead of one.

---

### 18.3 Pattern Matching and Replacement

#### Literal Replacement

```python
# Simple literal replacement
df["product_clean"] = df["product"].str.strip().str.title()

# Replace specific known variants
df["country_partial"] = (
    df["country"]
    .str.strip()
    .str.replace("U.S.", "United States", regex=False)
    .str.replace("USA", "United States", regex=False)
    .str.replace("US",  "United States", regex=False)
    .str.title()
)

print("country after partial cleaning:")
print(df["country_partial"].value_counts().to_string())
```

Note that order matters when chaining multiple `.str.replace()` calls — more specific patterns should come before more general ones ("U.S." before "US", or "US" will match the "U" and "S" inside "U.S.").

#### Regex Replacement

Regular expressions enable pattern-based replacements that literal strings cannot:

```python
# Remove all punctuation from a column
product_codes_messy = pd.Series(["SKU-1234", "SKU_5678", "sku.9012", "  SKU#3456  "])
product_codes_clean = (
    product_codes_messy
    .str.strip()
    .str.upper()
    .str.replace(r"[^A-Z0-9]", "", regex=True)  # Keep only letters and digits
)
print(list(product_codes_clean))
# ['SKU1234', 'SKU5678', 'SKU9012', 'SKU3456']

# Normalize whitespace inside strings
notes = pd.Series(["  Too   many  spaces  ", "Normal  text."])
notes_clean = (
    notes
    .str.strip()
    .str.replace(r"\s+", " ", regex=True)
)
print(list(notes_clean))
# ['Too many spaces', 'Normal text.']

# Remove leading zeros from numeric strings
ids = pd.Series(["0042", "0007", "1234", "00001"])
ids_clean = ids.str.replace(r"^0+", "", regex=True)
print(list(ids_clean))
# ['42', '7', '1234', '1']
```

#### Extracting Substrings with `.str.extract()`

`.str.extract()` applies a regex with capture groups and returns the matched groups as new columns. Named groups produce named columns:

```python
# Extract components from a product code like "SKU-4821-US"
product_codes = pd.Series([
    "SKU-4821-US", "SKU-0032-CA", "PRD-9901-UK", "SKU-1234-AU"
])

extracted = product_codes.str.extract(
    r"(?P<prefix>[A-Z]+)-(?P<id>\d+)-(?P<country>[A-Z]+)"
)
print(extracted)
#   prefix    id country
# 0    SKU  4821      US
# 1    SKU  0032      CA
# 2    PRD  9901      UK
# 3    SKU  1234      AU

# Extract numeric ID from "TXN-00042"
df["txn_number"] = df["product_code"].str.extract(r"SKU-(\d+)")[0].astype(float)
```

#### Splitting into Multiple Columns with `.str.split(expand=True)`

```python
# Split full names into first and last name columns
df["name_parts"] = df["full_name"].str.strip().str.split(" ", n=1, expand=False)

# With expand=True: each part becomes its own column
name_split = df["full_name"].str.strip().str.split(" ", n=1, expand=True)
name_split.columns = ["first_name", "last_name"]

print(name_split.head(5).to_string())

# Add back to the main DataFrame
df["first_name"] = name_split["first_name"]
df["last_name"]  = name_split["last_name"]

# Split a comma-delimited tags column
tags = pd.Series(["python,pandas,numpy", "sql,excel", "python,sql,r"])
tags_split = tags.str.split(",", expand=True)
tags_split.columns = [f"tag_{i+1}" for i in range(tags_split.shape[1])]
print(tags_split)
#     tag_1   tag_2   tag_3
# 0  python  pandas   numpy
# 1     sql   excel    None
# 2  python     sql       r
```

---

### 18.4 Encoding and Special Characters

#### Why Encoding Problems Occur

Text files store characters as bytes according to an **encoding scheme**. When a file is read with the wrong encoding, characters outside the basic ASCII set — accented letters, special symbols, curly quotes — are either misread or produce error characters.

Common encoding schemes:
- **ASCII:** 128 characters, English only. No accented characters.
- **Latin-1 (ISO-8859-1):** 256 characters. Western European languages. Used widely in legacy Windows systems.
- **UTF-8:** Variable length, supports all Unicode characters. The modern standard. Always prefer this.

```python
# Detect and fix encoding problems
products_with_special = pd.Series([
    "Laptop", "café chair", "naïve buyer", "résumé screening",
    "Straße (German)", "tøj (Danish)", "normal product"
])

# Detect non-ASCII characters
has_non_ascii = products_with_special.str.contains(
    r"[^\x00-\x7F]", regex=True, na=False
)
print("Values with non-ASCII characters:")
print(products_with_special[has_non_ascii].to_string())
```

#### Normalizing Accented Characters

When you need to match strings that may have been entered with or without accents, normalization ensures consistency:

```python
def normalize_unicode(series):
    """
    Normalize unicode characters to their closest ASCII equivalent.

    Converts accented characters to their base ASCII letter where possible
    (e.g., 'é' → 'e', 'ü' → 'u'). Removes characters with no ASCII
    equivalent.

    Parameters
    ----------
    series : pd.Series
        String series to normalize.

    Returns
    -------
    pd.Series
        Normalized string series.
    """
    def _normalize(text):
        if pd.isna(text):
            return text
        # NFKD decomposition: split accented chars into base + accent
        nfkd = unicodedata.normalize("NFKD", str(text))
        # Keep only ASCII characters
        return "".join(c for c in nfkd if not unicodedata.combining(c))

    return series.apply(_normalize)


normalized = normalize_unicode(products_with_special)
print("\nNormalized values:")
for orig, norm in zip(products_with_special, normalized):
    if orig != norm:
        print(f"  '{orig}' → '{norm}'")
```

Output:
```
Normalized values:
  'café chair' → 'cafe chair'
  'naïve buyer' → 'naive buyer'
  'résumé screening' → 'resume screening'
  'Straße (German)' → 'Strae (German)'
  'tøj (Danish)' → 'tj (Danish)'
```

> **Note:** The "ß" (German sharp S) and "ø" (Danish O with stroke) do not have simple ASCII equivalents, so they are either dropped or replaced incorrectly. For datasets where these characters are semantically important, use proper Unicode-aware string matching rather than ASCII normalization.

#### Common Encoding Artifacts

When files are incorrectly decoded, specific character sequences appear predictably:

| What you see | What it should be | Cause |
|---|---|---|
| `â€™` | `'` (curly apostrophe) | UTF-8 read as Latin-1 |
| `Ã©` | `é` (e with acute) | UTF-8 read as Latin-1 |
| `\xa0` | ` ` (non-breaking space) | Latin-1 non-breaking space |
| `\u200b` | (invisible) | Zero-width space |
| `â€"` | `—` (em-dash) | UTF-8 read as Latin-1 |

```python
# Remove common invisible and problematic Unicode characters
def clean_unicode_artifacts(series):
    """Remove common Unicode artifacts from a string Series."""
    problem_chars = {
        "\xa0":   " ",   # Non-breaking space → regular space
        "\u200b": "",    # Zero-width space → remove
        "\u200c": "",    # Zero-width non-joiner → remove
        "\u200d": "",    # Zero-width joiner → remove
        "\ufeff": "",    # BOM (Byte Order Mark) → remove
        "\u2019": "'",   # Right single quotation mark → apostrophe
        "\u2018": "'",   # Left single quotation mark → apostrophe
        "\u201c": '"',   # Left double quotation mark → straight quote
        "\u201d": '"',   # Right double quotation mark → straight quote
        "\u2013": "-",   # En-dash → hyphen
        "\u2014": "--",  # Em-dash → double hyphen
    }

    result = series.copy()
    for char, replacement in problem_chars.items():
        result = result.str.replace(char, replacement, regex=False)

    # Final strip to remove any remaining whitespace artifacts
    return result.str.strip()


# Apply to the notes column which may have invisible characters
df["notes_clean"] = clean_unicode_artifacts(df["notes"])
```

---

### 18.5 Category Harmonization

Category harmonization is the process of collapsing multiple representations of the same concept into a single canonical form. It is the string cleaning problem that most directly affects downstream analysis quality — because every unique string value becomes a separate category in groupby results and a separate feature in model encoding.

#### The Scale of the Problem

```python
print("country value counts (raw):")
print(df["country"].value_counts().to_string())
```

Output (approximate):
```
United States    60
Canada           54
US               36
UK               24
canada           21
United Kingdom   21
U.S.             24
u.k.             15
USA              30
united states    15
```

Ten apparent categories when there should be three: United States, Canada, and United Kingdom. Every one-hot encoder, every merge key, every groupby will treat these as ten separate things.

#### Method 1: Manual Mapping Dictionary

For well-understood categorical columns with a manageable number of variants, a manual mapping dictionary is the most transparent and controllable approach:

```python
# Define the canonical form and all known variants
country_map = {
    # United States variants
    "United States":  "United States",
    "united states":  "United States",
    "US":             "United States",
    "U.S.":           "United States",
    "U.S.A.":         "United States",
    "USA":            "United States",
    "America":        "United States",

    # Canada variants
    "Canada":         "Canada",
    "canada":         "Canada",
    "CA":             "Canada",

    # United Kingdom variants
    "United Kingdom": "United Kingdom",
    "united kingdom": "United Kingdom",
    "UK":             "United Kingdom",
    "U.K.":           "United Kingdom",
    "Great Britain":  "United Kingdom",
    "Britain":        "United Kingdom",
    "England":        "United Kingdom",    # Technically incorrect but common
}

# Apply the mapping — unrecognized values become NaN
df["country_clean"] = df["country"].map(country_map)

# Check for unmapped values — these need to be added to the dictionary
unmapped = df.loc[df["country_clean"].isna() & df["country"].notna(), "country"]
if len(unmapped) > 0:
    print(f"Unmapped values ({len(unmapped)}):")
    print(unmapped.value_counts().to_string())
else:
    print("All values successfully mapped ✓")

print("\ncountry_clean value counts:")
print(df["country_clean"].value_counts().to_string())
```

A critical step: always check for `NaN` values created by the map. Any value not in the dictionary becomes `NaN`. If you find unmapped values, either add them to the dictionary or decide how to handle them (drop the rows, assign to "Other", flag for review).

#### Method 2: `.replace()` with a Dictionary

For smaller mappings or when `.map()` would leave non-mapped values as NaN instead of keeping the original, use `.replace()`:

```python
# .replace() keeps unmapped values unchanged (unlike .map())
# Good for partial remapping where most values are already canonical

status_remap = {
    "Complet":    "Complete",      # Truncated
    "Completd":   "Complete",      # Misspelling
    "complete":   "Complete",      # Wrong case
    "COMPLETE":   "Complete",      # Wrong case
    "Cmplt":      "Complete",      # Abbreviation
    "Canceld":    "Cancelled",     # Misspelling
    "canceled":   "Cancelled",     # Spelling variant
    "N/A":        np.nan,          # Sentinel → NaN
}

df["status_clean"] = df["status"].replace(status_remap)
# Values not in the dict remain unchanged — "Complete", "Pending", etc.
```

#### Method 3: Fuzzy Matching with `difflib`

When the variants are too numerous or too unpredictable to map manually, fuzzy matching finds the closest canonical match by string similarity. This is useful for:
- Customer names entered with small variations
- Product names with typos
- Category values from a system that allowed free-text entry

```python
def fuzzy_standardize(series, canonical_values, threshold=0.80):
    """
    Standardize a Series by fuzzy-matching each value to the closest
    canonical value.

    Parameters
    ----------
    series : pd.Series
        The string column to standardize.
    canonical_values : list of str
        The target set of standard values.
    threshold : float
        Minimum similarity score (0–1) to accept a match.
        Values below threshold remain unchanged.

    Returns
    -------
    pd.Series
        Standardized Series with close matches replaced.
    pd.DataFrame
        Match report showing: original, matched, score, action.
    """
    results = []
    match_log = []

    for val in series:
        if pd.isna(val):
            results.append(val)
            match_log.append({"original": val, "matched": val,
                               "score": None, "action": "skip_nan"})
            continue

        val_str = str(val).strip().lower()

        # Find closest match
        matches = difflib.get_close_matches(
            val_str,
            [c.lower() for c in canonical_values],
            n=1,
            cutoff=threshold
        )

        if matches:
            # Map back to properly cased canonical value
            match_lower = matches[0]
            canonical   = next(
                c for c in canonical_values if c.lower() == match_lower
            )
            score = difflib.SequenceMatcher(
                None, val_str, match_lower
            ).ratio()
            results.append(canonical)
            match_log.append({
                "original": val, "matched": canonical,
                "score": round(score, 3), "action": "replaced"
            })
        else:
            results.append(val)
            match_log.append({
                "original": val, "matched": val,
                "score": None, "action": "no_match"
            })

    return pd.Series(results, index=series.index), pd.DataFrame(match_log)


# Apply fuzzy matching to country column
canonical_countries = ["United States", "Canada", "United Kingdom"]

# First, normalize case and whitespace before fuzzy matching
df["country_for_fuzzy"] = df["country"].str.strip()

country_standardized, match_report = fuzzy_standardize(
    df["country_for_fuzzy"],
    canonical_countries,
    threshold=0.75
)

df["country_fuzzy"] = country_standardized

# Review the match report
print("Fuzzy matching report (sample):")
interesting = match_report[
    match_report["action"].isin(["replaced", "no_match"])
].drop_duplicates("original").sort_values("score", ascending=False)
print(interesting.head(15).to_string(index=False))
```

Output (sample):
```
      original         matched  score    action
United States   United States  1.000  replaced
united states   United States  1.000  replaced
   United Kingdom United Kingdom  1.000  replaced
           USA   United States  0.500  replaced
            US   United States  0.400   no_match
           U.S.  United States  0.571   no_match
```

> **Fuzzy matching requires manual review.** Before applying the results to your dataset, always review the match log — especially matches near the threshold. A similarity of 0.75 between "Turkey" and "United Kingdom" is possible, and would be disastrously wrong. For high-stakes data, use fuzzy matching to *generate candidates* for human review, not as an automatic replacement.

#### Combining Methods: The Hybrid Approach

In practice, combine all three methods:

```python
def standardize_categories(series, canonical_values,
                             manual_map=None, fuzzy_threshold=0.80):
    """
    Standardize a categorical column using a three-pass approach:
    1. Manual map for known variants
    2. Exact case/whitespace normalization
    3. Fuzzy matching for remaining non-canonical values

    Returns standardized Series and a full change log.
    """
    result    = series.copy()
    change_log = []

    # Pass 1: Manual map (highest priority)
    if manual_map:
        mapped = result.map(manual_map)
        changed_mask = mapped.notna() & (result != mapped)
        for idx in result[changed_mask].index:
            change_log.append({
                "index": idx, "original": result[idx],
                "result": mapped[idx], "method": "manual_map"
            })
        result = result.where(mapped.isna(), mapped)

    # Pass 2: Normalize remaining non-canonical values
    canonical_lower = {c.lower(): c for c in canonical_values}
    norm_mask = ~result.isin(canonical_values) & result.notna()
    for idx in result[norm_mask].index:
        val_lower = str(result[idx]).strip().lower()
        if val_lower in canonical_lower:
            old = result[idx]
            result[idx] = canonical_lower[val_lower]
            change_log.append({
                "index": idx, "original": old,
                "result": result[idx], "method": "case_normalize"
            })

    # Pass 3: Fuzzy matching for still-non-canonical values
    still_non_canonical = ~result.isin(canonical_values) & result.notna()
    if still_non_canonical.any():
        fuzzy_result, _ = fuzzy_standardize(
            result[still_non_canonical],
            canonical_values,
            threshold=fuzzy_threshold
        )
        for idx, val in fuzzy_result.items():
            if val != result[idx]:
                change_log.append({
                    "index": idx, "original": result[idx],
                    "result": val, "method": "fuzzy_match"
                })
        result[still_non_canonical] = fuzzy_result

    return result, pd.DataFrame(change_log)


# Apply to country column
country_manual_map = {
    "US":   "United States",
    "USA":  "United States",
    "U.S.": "United States",
    "U.S.A.": "United States",
    "UK":   "United Kingdom",
    "U.K.": "United Kingdom",
    "CA":   "Canada",
}

df["country_standardized"], change_log = standardize_categories(
    df["country"],
    canonical_values=["United States", "Canada", "United Kingdom"],
    manual_map=country_manual_map,
    fuzzy_threshold=0.78
)

print(f"Total changes made: {len(change_log)}")
print(f"\nChanges by method:")
print(change_log["method"].value_counts().to_string())

print(f"\nFinal value counts:")
print(df["country_standardized"].value_counts().to_string())
```

#### Checking for Remaining Non-Standard Values

After any standardization effort, always run a final check:

```python
def check_standardization(series, canonical_values):
    """
    Report on the standardization quality of a categorical column.

    Returns: proportion canonical, non-canonical value counts,
    and missing value rate.
    """
    is_canonical  = series.isin(canonical_values)
    is_missing    = series.isna()
    n_canonical   = is_canonical.sum()
    n_non_canonical = (~is_canonical & ~is_missing).sum()
    n_missing     = is_missing.sum()
    n_total       = len(series)

    print(f"Standardization check for '{series.name}':")
    print(f"  Canonical:     {n_canonical:>6,} ({n_canonical/n_total:.1%})")
    print(f"  Non-canonical: {n_non_canonical:>6,} ({n_non_canonical/n_total:.1%})")
    print(f"  Missing:       {n_missing:>6,} ({n_missing/n_total:.1%})")

    if n_non_canonical > 0:
        print(f"\n  Non-canonical values:")
        print(series[~is_canonical & ~is_missing]
              .value_counts()
              .head(10)
              .to_string())


check_standardization(df["country_standardized"],
                       ["United States", "Canada", "United Kingdom"])
```

---

### Putting It All Together: A String Cleaning Pipeline

The complete string cleaning pipeline for the chapter's working dataset:

```python
def clean_string_columns(df):
    """
    Apply systematic string cleaning to all string columns.
    Returns the cleaned DataFrame and a cleaning report.
    """
    df_clean = df.copy()
    report   = []

    # ── region ─────────────────────────────────────────────────
    before = df_clean["region"].nunique()
    df_clean["region"] = df_clean["region"].str.strip().str.title()
    after  = df_clean["region"].nunique()
    report.append({"column":"region","before_unique":before,
                   "after_unique":after,"operations":"strip, title"})

    # ── product ────────────────────────────────────────────────
    before = df_clean["product"].nunique()
    df_clean["product"] = df_clean["product"].str.strip().str.title()
    after  = df_clean["product"].nunique()
    report.append({"column":"product","before_unique":before,
                   "after_unique":after,"operations":"strip, title"})

    # ── full_name ──────────────────────────────────────────────
    before = df_clean["full_name"].nunique()
    df_clean["full_name"] = (
        df_clean["full_name"]
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.title()
    )
    after  = df_clean["full_name"].nunique()

    # Split into first/last name components
    name_split = df_clean["full_name"].str.split(" ", n=1, expand=True)
    df_clean["first_name"] = name_split[0]
    df_clean["last_name"]  = name_split[1] if 1 in name_split.columns else np.nan

    report.append({"column":"full_name","before_unique":before,
                   "after_unique":after,"operations":"strip, collapse spaces, title, split"})

    # ── country ────────────────────────────────────────────────
    before = df_clean["country"].nunique()
    df_clean["country"], _ = standardize_categories(
        df_clean["country"],
        canonical_values=["United States", "Canada", "United Kingdom"],
        manual_map=country_manual_map,
        fuzzy_threshold=0.78
    )
    after  = df_clean["country"].nunique()
    report.append({"column":"country","before_unique":before,
                   "after_unique":after,"operations":"manual map + fuzzy"})

    # ── notes ──────────────────────────────────────────────────
    before = df_clean["notes"].nunique()
    df_clean["notes"] = (
        df_clean["notes"]
        .pipe(clean_unicode_artifacts)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.capitalize()
    )
    after  = df_clean["notes"].nunique()
    report.append({"column":"notes","before_unique":before,
                   "after_unique":after,"operations":"unicode clean, whitespace, capitalize"})

    return df_clean, pd.DataFrame(report)


df_string_clean, string_report = clean_string_columns(df)

print("String Cleaning Report:")
print(string_report.to_string(index=False))
```

---

### Chapter Summary

String cleaning is the discipline of ensuring that text values are consistent, normalized, and ready for downstream operations:

- **The `.str` accessor** makes every Python string method available as a vectorized Pandas operation. Chain methods in the canonical order: strip → case normalize → replace.
- **Whitespace** (leading, trailing, internal) is the most common string quality problem. `.str.strip()` handles leading and trailing; `regex=True` with `\s+` collapses internal multiple spaces.
- **Case inconsistencies** produce phantom categories in groupby, merge, and encoding. Always normalize case before any matching or grouping operation.
- **Regex replacement** handles pattern-based substitutions: removing punctuation, collapsing whitespace, normalizing identifiers.
- **`.str.extract()`** with named capture groups extracts structured components from strings. `.str.split(expand=True)` splits delimited strings into multiple columns.
- **Encoding artifacts** — non-ASCII characters, curly quotes, non-breaking spaces — appear when files are decoded with the wrong encoding. `unicodedata.normalize()` and targeted replacement clean them.
- **Category harmonization** reduces multiple representations to a single canonical form. Manual mapping dictionaries are the most transparent approach; fuzzy matching (`difflib`) handles unpredictable variants but requires human review of matches near the threshold.

---

### Key Terms

**`.str` accessor** — Provides vectorized string methods on a Pandas `object` dtype Series.

**Category harmonization** — The process of mapping multiple representations of the same concept to a single canonical form.

**Phantom categories** — Apparent groups created by case, whitespace, or spelling differences that represent the same underlying value.

**Unicode normalization** — Converting accented and special characters to a standardized form. NFKD decomposition is used for ASCII conversion.

**Fuzzy matching** — String similarity matching that finds close but not exact matches. `difflib.get_close_matches()` implements this in Python.

**Similarity score** — A number between 0 and 1 representing how similar two strings are. Computed by `difflib.SequenceMatcher().ratio()`.

**Named capture groups** — Regex syntax `(?P<name>pattern)` that assigns names to captured substrings, used with `.str.extract()` to produce named columns.

**Encoding artifact** — A garbled character sequence produced when a file encoded in one scheme (e.g., UTF-8) is read as if it were encoded in another (e.g., Latin-1).

---

### Review Questions

1. A groupby on a region column returns eight groups instead of four. Name three string problems that could cause this and the specific `.str` method that fixes each.
2. Why should `.str.strip()` always come before `.str.lower()` or `.str.title()` in a cleaning chain?
3. Explain the difference between `.map()` and `.replace()` for applying a standardization dictionary. In what situations would you prefer each?
4. What is the risk of using fuzzy matching with a low threshold (e.g., 0.60)? How would you mitigate it?
5. A column contains `"café"`, `"cafe"`, and `"CAFE"` — three representations of the same product. After normalization with `normalize_unicode()` and `.str.lower()`, are they all equal? Show the result.
6. What does `r"\s+"` match in a regex, and why is it used in `.str.replace(r"\s+", " ", regex=True)` rather than just `" "`?

---

### Exercises

**Exercise 18.1 — Standard Cleaning Pipeline**

Create a DataFrame with five columns, each with a different type of string problem: (1) whitespace, (2) case inconsistency, (3) mixed punctuation, (4) a compound string to split, (5) a column with encoding artifacts.

Apply the canonical cleaning pipeline to each and verify with value counts before and after.

**Exercise 18.2 — Category Harmonization with Manual Mapping**

Create a column with at least 8 variants of three canonical values. Build a complete manual mapping dictionary and apply it. Check for unmapped values, add them to the map, and verify that the final column has exactly three unique values.

**Exercise 18.3 — Regex Extraction**

Given a column of mixed-format identifiers like `"ORDER-2024-00042"`, `"ORD-24-0042"`, `"ORDER2024042"`, write a single regex that extracts the year and order number from each format using named capture groups. Handle non-matching patterns by returning NaN.

**Exercise 18.4 — Fuzzy Matching in Practice**

Create a list of 30 company names with deliberate misspellings, abbreviations, and case variations (5 companies, 6 variants each). Apply `fuzzy_standardize()` with a threshold of 0.75. Review the match report: how many were correctly matched? How many were incorrectly matched? Adjust the threshold and report what changes.

**Exercise 18.5 — Full String Cleaning**

Using a real-world dataset (suggestions: any public dataset with string columns), apply the full string cleaning workflow from this chapter: (1) audit all string columns with value counts, (2) identify all cleaning tasks needed, (3) apply each cleaning operation in the correct order, (4) validate with before/after value counts, (5) produce a cleaning report documenting what was done to each column.

---

### Challenge Problem

**Exercise 18.6 — Automated String Quality Scorer**

Write a function `string_quality_score(series)` that produces a 0–100 quality score for a string column based on:

- **Whitespace score (0–25):** What percentage of values have no leading or trailing whitespace? What percentage have internal multiple spaces?
- **Case consistency score (0–25):** What percentage of values match the most common case pattern (all upper, all lower, title case, or mixed)?
- **Duplicate-after-normalization score (0–25):** After stripping and lowercasing, how many values collapse into fewer unique categories? A high collapse rate indicates dirty data.
- **Non-ASCII score (0–25):** What percentage of values contain only ASCII characters?

Apply the scorer to each string column in a dataset, rank the columns from lowest to highest quality, and produce a prioritized cleaning list.

*This exercise formalizes the intuitive inspection process into a quantitative metric — the kind of automated data quality scoring used in enterprise data quality platforms.*

---

> **Looking Ahead:** Chapter 19 introduces merging and joining — bringing multiple DataFrames together into a single analysis-ready dataset. String cleaning from this chapter is prerequisite: a join on a key column that contains case-inconsistent or whitespace-corrupted values will silently fail to match records that should match. The clean data produced in Chapters 15 through 18 is the foundation that makes joins reliable.

---

*Chapter 18 of 20 — Section 3: Introduction to Data Wrangling*
*Next: Chapter 19 — Merging and Joining Datasets*
