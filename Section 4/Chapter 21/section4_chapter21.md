# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 4: Data Wrangling Deep Dive

## Chapter 21: Advanced String Operations and Regular Expressions

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain what regular expressions can do that simple string methods cannot, and when each is the right tool
2. Construct and interpret regex patterns using character classes, quantifiers, anchors, groups, and alternation
3. Apply lookahead and lookbehind assertions for context-sensitive pattern matching
4. Extract structured fields (phone numbers, emails, postal codes, product codes) from unstructured strings using named capture groups
5. Handle heterogeneous columns containing values in multiple formats using a dispatcher function
6. Build a regex-based validation report that distinguishes invalid values from valid but dirty ones
7. Apply the defensive staging approach: extract, validate, then overwrite
8. Use compiled patterns and understand when performance matters

---

### Introduction

In Chapter 18, you cleaned string columns using the `.str` accessor — stripping whitespace, normalizing case, replacing known variants with canonical values. Those tools work when the problems are predictable and the values are recognizable.

Real-world string data is often neither. A phone number column might contain `(902) 555-0147`, `902.555.0147`, `+19025550147`, `9025550147`, and `555-0147` — five representations of the same number, none of which can be detected and normalized with a simple `.str.replace()`. A product code column might mix `SKU-4821`, `PRD_9012`, and `ITEM004821` — three different prefixing conventions from three different systems. A free-text notes field might contain embedded dates, dollar amounts, and identifiers that need to be extracted.

**Regular expressions** (regex) are the tool for these problems. A regex is a pattern that describes a structure — not a specific string, but a class of strings that match a defined structure. With regex, you can match a phone number regardless of how it is formatted, validate that an email address conforms to a recognizable structure, and extract a product SKU from a sentence that surrounds it with text.

This chapter builds full regex fluency for data analysts. The emphasis is on the patterns that appear constantly in real data cleaning work — not on the full theoretical scope of regular expression language.

---

### 21.1 Why Regular Expressions Matter for Data Work

#### What Simple Methods Cannot Do

Compare the tools available for three increasingly complex string tasks:

**Task 1: Remove leading/trailing whitespace from a region column.**

This is what `.str.strip()` is for. It is the right tool. No regex needed.

**Task 2: Extract the numeric part from product codes like `SKU-4821`, `PRD-0032`, `ITEM-9901`.**

The prefix varies. The separator varies. A simple `.str.replace()` cannot handle this without multiple chained calls that are fragile to new variants. The regex `r"[A-Z]+-(\d+)"` extracts the numeric part from any code of this pattern in one operation.

**Task 3: Validate that phone numbers in a contact list are in a recognizable US format.**

You cannot enumerate all the valid formats in a replacement dictionary — there are too many. Regex `r"^(\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$"` tests whether a value matches any valid US phone format in one expression.

#### The Cost of Bad Regex

Regex is powerful, but poorly written patterns produce silent failures that are worse than no pattern at all:

- **False positives:** a pattern that is too permissive matches values it should not (a phone validation that accepts `1234567890` as valid even when it is clearly a placeholder)
- **False negatives:** a pattern that is too strict rejects valid values (a phone pattern that rejects numbers written with dots instead of hyphens)
- **Catastrophic backtracking:** certain regex patterns, applied to certain inputs, cause exponential runtime — a pattern that takes 0.001 seconds on a normal string can take 30 seconds on a pathological one

The safeguard against all three: always test your pattern on a representative sample before applying it to the full dataset, using both expected valid inputs and known edge cases.

#### The Regex Testing Workflow

```python
import re
import pandas as pd

# Step 1: Define the pattern
phone_pattern = re.compile(
    r"^(\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}$"
)

# Step 2: Test on a small sample of known values — both expected and edge cases
test_values = [
    # Should match
    "(902) 555-0147",
    "902-555-0147",
    "902.555.0147",
    "9025550147",
    "+1 902 555 0147",
    "+1-902-555-0147",
    # Should NOT match
    "555-0147",           # Missing area code
    "1234567890123",      # Too long
    "abc-def-ghij",       # Not digits
    "902 555",            # Incomplete
    "",                   # Empty
    "(902) 555-01470",    # Extra digit
]

print("Pattern test results:")
print(f"{'Value':<25} {'Match':>8}")
print("-" * 35)
for val in test_values:
    match = bool(phone_pattern.match(val))
    flag = "✓" if match else "✗"
    print(f"  {val:<23} {flag:>6}")
```

**Online testing:** For complex patterns, [regex101.com](https://regex101.com) provides an interactive interface where you can paste your pattern and test strings, see which parts matched, and get an explanation of each component. Use it during development; verify in Python before committing.

---

### 21.2 Regex Fundamentals Review

This section covers the regex syntax you will use in the analytical patterns of the rest of the chapter. If you are already comfortable with regex, skim section headings for anything new.

#### Character Classes

A character class matches any single character from a defined set:

```python
import re

# Literal character class: match any one of these characters
print(re.findall(r"[aeiou]", "hello world"))     # ['e', 'o', 'o']

# Range: match any letter a-z
print(re.findall(r"[a-z]+", "Hello World 123"))  # ['ello', 'orld']

# Negation: match any character NOT in the set
print(re.findall(r"[^a-z\s]+", "Hello World 123"))  # ['H', 'W', '123']
```

**Shorthand character classes:**

| Pattern | Equivalent | Matches |
|---|---|---|
| `\d` | `[0-9]` | Any digit |
| `\D` | `[^0-9]` | Any non-digit |
| `\w` | `[A-Za-z0-9_]` | Word character |
| `\W` | `[^A-Za-z0-9_]` | Non-word character |
| `\s` | `[ \t\n\r\f\v]` | Whitespace |
| `\S` | `[^ \t\n\r\f\v]` | Non-whitespace |
| `.` | (any except `\n`) | Any single character |

```python
# Practical use: extract all numbers from a string
amounts = "Revenue: $4,820.00; Cost: $1,200.00; Profit: $3,620.00"
numbers = re.findall(r"\d+(?:\.\d+)?", amounts.replace(",", ""))
print(numbers)    # ['4820.00', '1200.00', '3620.00']
```

#### Quantifiers

Quantifiers specify how many times a pattern must match:

| Pattern | Meaning | Example | Matches |
|---|---|---|---|
| `*` | Zero or more | `a*` | `""`, `"a"`, `"aaa"` |
| `+` | One or more | `\d+` | `"1"`, `"123"` |
| `?` | Zero or one | `colou?r` | `"color"`, `"colour"` |
| `{n}` | Exactly n | `\d{4}` | `"2024"` |
| `{n,m}` | Between n and m | `\d{2,4}` | `"12"`, `"1234"` |
| `{n,}` | n or more | `\d{3,}` | `"123"`, `"12345"` |

**Greedy vs. lazy:** By default, quantifiers are **greedy** — they match as much as possible. Adding `?` after a quantifier makes it **lazy** — it matches as little as possible:

```python
text = "<b>bold</b> and <i>italic</i>"

# Greedy: matches everything from first < to last >
greedy = re.findall(r"<.+>", text)
print(greedy)    # ['<b>bold</b> and <i>italic</i>']

# Lazy: matches each tag individually
lazy   = re.findall(r"<.+?>", text)
print(lazy)      # ['<b>', '</b>', '<i>', '</i>']
```

In data cleaning, lazy quantifiers are usually what you want when extracting text between delimiters.

#### Anchors

Anchors do not match characters — they match positions:

```python
# ^ matches the START of a string (or line with re.MULTILINE)
# $ matches the END of a string

codes = pd.Series(["SKU-1234", "ITEM-SKU-5678", "SKU-9012-EXTRA"])

# Without anchors — matches SKU anywhere
print(codes.str.contains(r"SKU-\d{4}"))
# [True, True, True]   ← ITEM-SKU-5678 and SKU-9012-EXTRA both match

# With anchors — matches only strings that ARE exactly this pattern
print(codes.str.fullmatch(r"SKU-\d{4}"))
# [True, False, False]  ← Only "SKU-1234" is the complete pattern
```

`\b` matches a **word boundary** — the position between a word character and a non-word character:

```python
text = "The cat catalog category concatenate"

# Without word boundary — matches 'cat' anywhere it appears
print(re.findall(r"cat", text))
# ['cat', 'cat', 'cat', 'cat', 'cat']  ← matches inside words

# With word boundary — matches only the standalone word 'cat'
print(re.findall(r"\bcat\b", text))
# ['cat']  ← only the isolated word
```

#### Groups

Groups have two purposes: they capture matched text for extraction, and they allow quantifiers and alternation to apply to multi-character sequences.

```python
# Capturing group — the matched text is returned
date_str  = "Invoice date: 2024-03-15"
match     = re.search(r"(\d{4})-(\d{2})-(\d{2})", date_str)
if match:
    print(match.group(0))    # Full match: '2024-03-15'
    print(match.group(1))    # Group 1: '2024'
    print(match.group(2))    # Group 2: '03'
    print(match.group(3))    # Group 3: '15'

# Named capturing group — accessed by name
match = re.search(
    r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})",
    date_str
)
if match:
    print(match.group("year"))    # '2024'
    print(match.group("month"))   # '03'
    print(match.group("day"))     # '15'
    print(match.groupdict())      # {'year': '2024', 'month': '03', 'day': '15'}

# Non-capturing group — groups without extracting
# Use (?:...) when you need grouping for quantifiers but not the captured text
phone = "902-555-0147"
match = re.match(r"(?:\d{3})-(\d{3})-(\d{4})", phone)
print(match.groups())    # ('555', '0147')  — area code group not captured
```

#### Alternation

The `|` operator matches either the left or the right pattern:

```python
# Match any North American country code
countries = pd.Series(["US", "USA", "United States", "CA", "Canada", "MX", "Mexico"])

pattern = r"\b(?:US|USA|United States)\b"
is_us   = countries.str.contains(pattern, na=False)
print(is_us)
# True, True, True, False, False, False, False
```

#### Lookahead and Lookbehind

**Lookahead** `(?=...)` matches a position followed by a pattern — without including the pattern in the match:

```python
# Extract numbers that are followed by a currency symbol
amounts = "4820USD 1200GBP 3620EUR"
numbers_before_currency = re.findall(r"\d+(?=USD|GBP|EUR)", amounts)
print(numbers_before_currency)    # ['4820', '1200', '3620']
```

**Lookbehind** `(?<=...)` matches a position preceded by a pattern:

```python
# Extract numbers that come after a currency symbol
amounts2 = "$4,820 £1,200 €3,620"
# Remove commas first for simplicity
amounts2_clean = amounts2.replace(",", "")
numbers_after_symbol = re.findall(r"(?<=[$£€])\d+", amounts2_clean)
print(numbers_after_symbol)    # ['4820', '1200', '3620']
```

**Negative lookahead** `(?!...)` matches a position NOT followed by a pattern:

```python
# Match 'file' only when NOT followed by '.py'
files = ["file.py", "file.csv", "file.txt", "file.json"]
non_python = [f for f in files if re.search(r"file(?!\.py)", f)]
print(non_python)    # ['file.csv', 'file.txt', 'file.json']
```

In Pandas, apply these with `.str.contains()` or `.str.extract()`:

```python
# Extract price that follows a $ symbol
prices = pd.Series(["$1,299.99", "Price: $449.99", "Cost: €89.99", "Free"])
extracted = prices.str.extract(r"(?<=\$)([\d,]+\.?\d*)")
print(extracted)
```

---

### 21.3 Extraction Patterns for Common Data Types

The patterns in this section cover the string types you will encounter most frequently in business data. Each is a production-ready pattern with a worked example.

#### Setup: A Realistic Contact Records Dataset

```python
import pandas as pd
import numpy as np
import re

rng = np.random.default_rng(42)
n   = 200

# Simulated messy contact records with multiple format variants
contacts = pd.DataFrame({
    "contact_id": range(1, n + 1),
    "phone": [
        rng.choice([
            "(902) 555-0147", "902.555.0148", "9025550149",
            "+1-902-555-0150", "902 555 0151", "1 (902) 555-0152",
            "555-0153",           # Missing area code — invalid
            "902-555-01547890",   # Too many digits — invalid
            "N/A", "n/a", "",     # Missing
        ])
        for _ in range(n)
    ],
    "email": [
        rng.choice([
            "alice@example.com", "bob.jones@corp.co.uk",
            "carol+tag@example.org", "dave@example",   # Invalid — no TLD
            "eve@@double.com",                          # Invalid — double @
            "frank@.invalid.com",                       # Invalid — leading dot
            "N/A", "",
        ])
        for _ in range(n)
    ],
    "postal_code": [
        rng.choice([
            "B3H 1A7", "b3h1a7", "B3H-1A7",   # Canadian
            "90210", "10001-5432",               # US ZIP
            "SW1A 2AA", "sw1a2aa",               # UK postcode
            "INVALID", "12345678",               # Invalid
            "",
        ])
        for _ in range(n)
    ],
    "product_code": [
        rng.choice([
            "SKU-4821", "sku-4822", "PRD_9012", "ITEM004823",
            "SKU4824", "item-4825",               # Variants
            "NOCODE", "N/A", "",                  # Non-matching
        ])
        for _ in range(n)
    ],
    "revenue_str": [
        rng.choice([
            "$4,820.00", "$1,299.99", "€3,620.50", "£899.00",
            "4820", "1299.99",
            "$-500.00",    # Negative (refund)
            "N/A", "",
        ])
        for _ in range(n)
    ],
    "website": [
        rng.choice([
            "https://www.example.com/products/laptop",
            "http://corp.co.uk/contact",
            "https://shop.example.org/item?id=4821&cat=electronics",
            "www.noprotocol.com",       # Missing protocol
            "not a url",
            "",
        ])
        for _ in range(n)
    ],
})

print(f"Contact dataset: {contacts.shape}")
```

#### Phone Number Normalization

The goal: detect valid phone numbers regardless of formatting, extract digits only, and flag invalid entries.

```python
# Comprehensive US/Canadian phone pattern
# Matches: (NXX) NXX-XXXX, NXX-NXX-XXXX, NXX.NXX.XXXX, +1-NXX-NXX-XXXX
PHONE_PATTERN = re.compile(
    r"^"
    r"(?:\+?1[-.\s]?)?"         # Optional country code: +1 or 1
    r"(?:\((\d{3})\)|(\d{3}))"  # Area code: (NXX) or NXX
    r"[-.\s]?"                   # Optional separator
    r"(\d{3})"                   # Exchange: NXX
    r"[-.\s]?"                   # Optional separator
    r"(\d{4})"                   # Subscriber: XXXX
    r"$"
)

def normalize_phone(phone_str):
    """
    Normalize a phone number string to the format NXX-NXX-XXXX.

    Parameters
    ----------
    phone_str : str or None
        The raw phone number string.

    Returns
    -------
    tuple of (str or None, str)
        (normalized_phone, status)
        status is one of: 'valid', 'missing', 'invalid'
    """
    if pd.isna(phone_str) or str(phone_str).strip().lower() in ("n/a", "na", ""):
        return None, "missing"

    clean = str(phone_str).strip()
    match = PHONE_PATTERN.match(clean)

    if match:
        # Extract groups — area code may be in group 1 or 2
        area    = match.group(1) or match.group(2)
        exchange = match.group(3)
        number   = match.group(4)
        return f"{area}-{exchange}-{number}", "valid"

    return clean, "invalid"


# Apply to the DataFrame
phone_results = contacts["phone"].apply(normalize_phone)
contacts["phone_normalized"] = phone_results.apply(lambda x: x[0])
contacts["phone_status"]     = phone_results.apply(lambda x: x[1])

print("Phone normalization summary:")
print(contacts["phone_status"].value_counts().to_string())
print("\nSample results:")
sample = contacts[["phone","phone_normalized","phone_status"]].drop_duplicates("phone")
print(sample.sort_values("phone_status").head(12).to_string(index=False))
```

#### Email Validation and Domain Extraction

```python
# RFC 5322-compliant email validation is extremely complex.
# This pattern covers 99%+ of real-world valid email addresses.
EMAIL_PATTERN = re.compile(
    r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
)

def validate_email(email_str):
    """Validate an email and extract its domain."""
    if pd.isna(email_str) or str(email_str).strip().lower() in ("n/a", "na", ""):
        return None, None, "missing"

    email = str(email_str).strip().lower()

    if not EMAIL_PATTERN.match(email):
        return email, None, "invalid"

    domain = email.split("@")[1]
    return email, domain, "valid"


email_results              = contacts["email"].apply(validate_email)
contacts["email_clean"]    = email_results.apply(lambda x: x[0])
contacts["email_domain"]   = email_results.apply(lambda x: x[1])
contacts["email_status"]   = email_results.apply(lambda x: x[2])

print("\nEmail validation summary:")
print(contacts["email_status"].value_counts().to_string())

print("\nTop email domains (valid addresses only):")
print(contacts.loc[contacts["email_status"]=="valid", "email_domain"]
              .value_counts().head(10).to_string())
```

#### Postal Code Detection and Normalization

Postal codes vary by country in both format and validation rules. The approach: detect the likely country from the format, then validate and normalize accordingly.

```python
# Country-specific postal code patterns
POSTAL_PATTERNS = {
    "CA": re.compile(r"^([A-Za-z]\d[A-Za-z])[-\s]?(\d[A-Za-z]\d)$"),   # Canadian
    "US": re.compile(r"^(\d{5})(?:[-\s](\d{4}))?$"),                      # US ZIP
    "UK": re.compile(r"^([A-Za-z]{1,2}\d{1,2}[A-Za-z]?)\s?(\d[A-Za-z]{2})$"),  # UK
}

def parse_postal_code(postal_str):
    """
    Detect the country and normalize a postal code.

    Returns (normalized_code, country_code, status).
    """
    if pd.isna(postal_str) or str(postal_str).strip() in ("", "N/A", "INVALID"):
        return None, None, "missing"

    raw = str(postal_str).strip().upper().replace("-", " ")

    # Try each country pattern
    for country, pattern in POSTAL_PATTERNS.items():
        match = pattern.match(raw)
        if match:
            groups = [g for g in match.groups() if g]
            if country == "CA":
                normalized = f"{groups[0].upper()} {groups[1].upper()}"
            elif country == "US":
                normalized = groups[0] if len(groups) == 1 else f"{groups[0]}-{groups[1]}"
            elif country == "UK":
                normalized = f"{groups[0].upper()} {groups[1].upper()}"
            return normalized, country, "valid"

    return raw, None, "invalid"


postal_results              = contacts["postal_code"].apply(parse_postal_code)
contacts["postal_normalized"] = postal_results.apply(lambda x: x[0])
contacts["postal_country"]    = postal_results.apply(lambda x: x[1])
contacts["postal_status"]     = postal_results.apply(lambda x: x[2])

print("\nPostal code summary:")
print(contacts["postal_status"].value_counts().to_string())
print("\nBy country:")
print(contacts.loc[contacts["postal_status"]=="valid", "postal_country"]
              .value_counts().to_string())
```

#### Product Code Extraction

```python
# Extract the numeric ID from any variant of a product code format
# Handles: SKU-4821, PRD_9012, ITEM004823, SKU4824, item-4825
PRODUCT_CODE_PATTERN = re.compile(
    r"(?:SKU|PRD|ITEM|sku|prd|item)"  # Known prefixes (case-insensitive flag below)
    r"[-_]?"                            # Optional separator
    r"0*"                               # Optional leading zeros
    r"(\d{4,8})",                       # 4-8 digit product ID
    re.IGNORECASE                       # Case-insensitive matching
)

def extract_product_id(code_str):
    """Extract the numeric product ID from any known code format."""
    if pd.isna(code_str) or str(code_str).strip().lower() in ("n/a", "nocode", ""):
        return None, "missing"

    match = PRODUCT_CODE_PATTERN.search(str(code_str))
    if match:
        return int(match.group(1)), "valid"
    return None, "invalid"


code_results              = contacts["product_code"].apply(extract_product_id)
contacts["product_id"]    = code_results.apply(lambda x: x[0])
contacts["product_status"] = code_results.apply(lambda x: x[1])

print("\nProduct code extraction summary:")
print(contacts["product_status"].value_counts().to_string())
```

#### Currency Amount Extraction

```python
# Extract numeric amounts from strings with currency symbols
# Handles: $4,820.00, €3,620.50, £899.00, 4820, -$500.00
CURRENCY_PATTERN = re.compile(
    r"(-?)"               # Optional negative sign
    r"[£$€]?"             # Optional currency symbol
    r"(-?)"               # Optional negative sign after symbol
    r"([\d,]+)"           # Integer part (may include commas)
    r"(?:\.(\d{1,2}))?"   # Optional decimal part
)

CURRENCY_SYMBOL_MAP = {"$": "USD", "€": "EUR", "£": "GBP", None: "USD"}

def extract_amount(amount_str):
    """Extract numeric amount and currency code from a formatted string."""
    if pd.isna(amount_str) or str(amount_str).strip() in ("N/A", ""):
        return None, None, "missing"

    raw = str(amount_str).strip()

    # Detect currency symbol
    symbol = None
    for sym in ["$", "€", "£"]:
        if sym in raw:
            symbol = sym
            break
    currency = CURRENCY_SYMBOL_MAP.get(symbol, "USD")

    match = CURRENCY_PATTERN.search(raw)
    if not match:
        return None, None, "invalid"

    neg1, neg2, integer_part, decimal_part = match.groups()
    is_negative = bool(neg1 or neg2)

    try:
        amount = float(integer_part.replace(",", ""))
        if decimal_part:
            amount = float(f"{integer_part.replace(',', '')}.{decimal_part}")
        if is_negative:
            amount = -amount
        return amount, currency, "valid"
    except (ValueError, AttributeError):
        return None, None, "invalid"


rev_results              = contacts["revenue_str"].apply(extract_amount)
contacts["revenue"]      = rev_results.apply(lambda x: x[0])
contacts["currency"]     = rev_results.apply(lambda x: x[1])
contacts["revenue_status"] = rev_results.apply(lambda x: x[2])

print("\nRevenue extraction summary:")
print(contacts["revenue_status"].value_counts().to_string())
print(f"\nRevenue stats (valid records):")
valid_rev = contacts.loc[contacts["revenue_status"]=="valid", "revenue"]
print(f"  Count: {len(valid_rev)}")
print(f"  Mean:  ${valid_rev.mean():,.2f}")
print(f"  Min:   ${valid_rev.min():,.2f}")
print(f"  Max:   ${valid_rev.max():,.2f}")
```

#### URL Component Extraction

```python
# Extract protocol, domain, path, and query parameters from URLs
URL_PATTERN = re.compile(
    r"^(?:(?P<protocol>https?|ftp)://)?"  # Optional protocol
    r"(?:www\.)?"                           # Optional www
    r"(?P<domain>[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})"  # Domain
    r"(?P<path>/[^\?#]*)?"                  # Optional path
    r"(?:\?(?P<query>[^#]*))?"              # Optional query string
    r"(?:#(?P<fragment>.*))?"               # Optional fragment
)

def parse_url(url_str):
    """Extract components from a URL string."""
    if pd.isna(url_str) or str(url_str).strip() == "":
        return {k: None for k in ["protocol","domain","path","query","status"]}

    raw   = str(url_str).strip()
    match = URL_PATTERN.match(raw)

    if not match or not match.group("domain"):
        return {"protocol": None, "domain": None,
                "path": None, "query": None, "status": "invalid"}

    return {
        "protocol": match.group("protocol") or "http",
        "domain":   match.group("domain"),
        "path":     match.group("path") or "/",
        "query":    match.group("query"),
        "status":   "valid"
    }


url_parsed = contacts["website"].apply(parse_url).apply(pd.Series)
for col in ["protocol", "domain", "path", "query"]:
    contacts[f"url_{col}"] = url_parsed[col]
contacts["url_status"] = url_parsed["status"]

print("\nURL parsing summary:")
print(contacts["url_status"].value_counts().to_string())
print("\nTop domains:")
print(contacts.loc[contacts["url_status"]=="valid", "url_domain"]
              .value_counts().head(5).to_string())
```

---

### 21.4 Multi-Pattern Column Parsing

Some columns contain values in genuinely different formats — not just dirty versions of the same format, but structurally different representations of the same concept. A single regex cannot handle all of them.

The solution is a **dispatcher function**: classify each value's format type first, then route it to the appropriate parser.

#### Example: A Heterogeneous Date Column

Consider a date column that arrived from three different source systems:

```python
# A date column with four different format types
mixed_dates = pd.Series([
    "2024-01-15",          # ISO format
    "01/15/2024",          # US format
    "15/01/2024",          # EU format
    "Jan 15, 2024",        # Long text format
    "January 15th, 2024",  # Verbose text format
    "15-Jan-2024",         # Mixed numeric/abbreviated
    "Last Tuesday",        # Relative — cannot parse deterministically
    "TBD",                 # Unknown
    "2024Q1",              # Quarter reference
    "",                    # Missing
    "2024-13-45",          # Invalid — impossible date
])

# ── Define patterns for each format ──────────────────────────────
PATTERNS = {
    "iso":     re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    "us":      re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"),
    "eu":      re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$"),    # Ambiguous with US
    "text_long": re.compile(
        r"^(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
        r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}$",
        re.IGNORECASE
    ),
    "mixed":   re.compile(
        r"^\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{4}$",
        re.IGNORECASE
    ),
    "quarter": re.compile(r"^\d{4}Q[1-4]$"),
    "relative":re.compile(r"^(?:last|next|this)\s+\w+$", re.IGNORECASE),
}

def classify_date_format(value):
    """Classify a date string into one of the known format categories."""
    if pd.isna(value) or str(value).strip() in ("", "TBD", "N/A"):
        return "missing"

    val = str(value).strip()

    for fmt_name, pattern in PATTERNS.items():
        if pattern.match(val):
            return fmt_name

    return "unknown"


def parse_date_by_format(value):
    """
    Parse a date string to a pandas Timestamp based on its detected format.

    Returns (parsed_date, format_detected, status).
    """
    fmt = classify_date_format(value)

    if fmt == "missing":
        return None, fmt, "missing"

    val = str(value).strip()

    try:
        if fmt == "iso":
            ts = pd.to_datetime(val, format="%Y-%m-%d")
        elif fmt in ("us", "eu"):
            # Disambiguate US vs EU by checking if first segment > 12 (must be day)
            parts = val.split("/")
            if int(parts[0]) > 12:
                ts = pd.to_datetime(val, format="%d/%m/%Y")   # EU
                fmt = "eu"
            else:
                ts = pd.to_datetime(val, format="%m/%d/%Y")   # Assume US
                fmt = "us"
        elif fmt == "text_long":
            ts = pd.to_datetime(val.replace("st,","").replace("nd,","")
                                   .replace("rd,","").replace("th,",""))
        elif fmt == "mixed":
            ts = pd.to_datetime(val, format="%d-%b-%Y")
        elif fmt == "quarter":
            year, quarter = int(val[:4]), int(val[5])
            month = (quarter - 1) * 3 + 1
            ts = pd.Timestamp(year=year, month=month, day=1)
        else:
            return None, fmt, "cannot_parse"

        # Validate: reject impossible future dates
        if ts > pd.Timestamp.today() + pd.DateOffset(years=1):
            return None, fmt, "invalid_future"

        return ts, fmt, "valid"

    except (ValueError, OverflowError):
        return None, fmt, "invalid"


# Apply the dispatcher to the Series
results = mixed_dates.apply(parse_date_by_format)
results_df = pd.DataFrame(results.tolist(),
                           columns=["parsed_date","format_detected","status"])

print("Multi-format date parsing results:")
print(pd.concat([mixed_dates.rename("raw"),
                  results_df], axis=1).to_string())
```

#### The Dispatcher Pattern: Structure

```python
def dispatcher_pipeline(series, parsers, default_parser=None):
    """
    Apply different parsers to different rows based on value classification.

    Parameters
    ----------
    series : pd.Series
        The column to parse.
    parsers : dict
        {format_name: callable} where callable takes a string value
        and returns a (result, status) tuple.
    default_parser : callable, optional
        Applied to values that match no known format.

    Returns
    -------
    pd.DataFrame
        Columns: original value, parsed result, format matched, status.
    """
    rows = []
    for val in series:
        matched_fmt = None
        result      = None
        status      = "unmatched"

        for fmt_name, (pattern, parser) in parsers.items():
            if isinstance(val, str) and pattern.match(val.strip()):
                result, status = parser(val.strip())
                matched_fmt    = fmt_name
                break

        if matched_fmt is None and default_parser:
            result, status = default_parser(val)
            matched_fmt    = "default"

        rows.append({
            "raw":          val,
            "parsed":       result,
            "format":       matched_fmt,
            "status":       status,
        })

    return pd.DataFrame(rows)
```

---

### 21.5 Regex for Data Validation

Validation answers a different question than extraction. Extraction asks: "what is in this string?" Validation asks: "is this string acceptable?"

The distinction matters for the handling decision:
- **Invalid and fixable:** flag and clean (a phone number with one extra digit might be a typo)
- **Invalid and not fixable:** flag and exclude (a completely garbled email address has no recoverable information)
- **Valid but dirty:** clean and keep (a correctly formatted phone number with different punctuation)

#### Building a Regex Validation Report

```python
def regex_validation_report(df, validation_rules):
    """
    Apply a set of regex validation rules to a DataFrame and produce a report.

    Parameters
    ----------
    df : pd.DataFrame
    validation_rules : dict
        {column_name: {'pattern': regex_pattern, 'description': str,
                       'nullable': bool}}

    Returns
    -------
    pd.DataFrame
        Report with one row per column: column, total, valid, invalid, missing,
        invalid_rate, sample_invalid.
    """
    rows = []
    for col, rule in validation_rules.items():
        if col not in df.columns:
            continue

        series  = df[col]
        pattern = re.compile(rule["pattern"])
        nullable= rule.get("nullable", True)

        n_total   = len(series)
        n_missing = series.isna().sum() + (series == "").sum() + \
                    (series.astype(str).str.lower().isin(["n/a","na","none","null"])).sum()
        n_present = n_total - n_missing

        # Validate non-missing, non-empty values
        present_mask = ~series.isna() & (series != "") & \
                       ~series.astype(str).str.lower().isin(["n/a","na","none","null"])
        present_vals = series[present_mask].astype(str)

        valid_mask   = present_vals.str.fullmatch(rule["pattern"])
        n_valid      = valid_mask.sum()
        n_invalid    = (~valid_mask).sum()

        # Sample invalid values
        invalid_sample = list(present_vals[~valid_mask].unique()[:4])

        rows.append({
            "column":        col,
            "description":   rule.get("description", ""),
            "total":         n_total,
            "missing":       n_missing,
            "valid":         n_valid,
            "invalid":       n_invalid,
            "invalid_rate":  round(n_invalid / n_present * 100, 1) if n_present else 0,
            "sample_invalid":str(invalid_sample) if invalid_sample else "—",
        })

    return pd.DataFrame(rows)


# Define validation rules for the contact dataset
validation_rules = {
    "phone": {
        "pattern":     r"^(\+?1[-.\s]?)?(\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})$",
        "description": "US/Canadian phone number",
        "nullable":    True,
    },
    "email": {
        "pattern":     r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$",
        "description": "Valid email address",
        "nullable":    True,
    },
    "postal_code": {
        "pattern":     (r"^([A-Z]\d[A-Z][-\s]?\d[A-Z]\d|"    # Canadian
                        r"\d{5}(?:-\d{4})?|"                    # US ZIP
                        r"[A-Z]{1,2}\d{1,2}[A-Z]?\s?\d[A-Z]{2})$"),  # UK
        "description": "Postal code (CA/US/UK)",
        "nullable":    True,
    },
    "product_code": {
        "pattern":     r"^(?:SKU|PRD|ITEM)[-_]?\d{4,8}$",
        "description": "Product code",
        "nullable":    False,
    },
}

report = regex_validation_report(contacts, validation_rules)
print("Regex Validation Report:")
print("=" * 80)
for _, row in report.iterrows():
    print(f"\n{row['column']} — {row['description']}")
    print(f"  Valid:   {row['valid']:>6,} | Invalid: {row['invalid']:>6,} "
          f"({row['invalid_rate']:.1f}%) | Missing: {row['missing']:>6,}")
    if row["sample_invalid"] != "—":
        print(f"  Sample invalid: {row['sample_invalid']}")
```

#### The Defensive Staging Approach

Never overwrite the original column directly when applying regex transformations. Extract to a staging column, validate, then promote to the final column:

```python
def safe_regex_transform(df, source_col, target_col, transform_func, validate_pattern=None):
    """
    Apply a transformation to a column safely using staging.

    1. Apply transform to a staging column
    2. Optionally validate the result
    3. If validation fails for a row, keep the original value (or set NaN)
    4. Assign the staging column to the target column
    """
    # Step 1: Transform to staging
    staging_col = f"_staging_{target_col}"
    df[staging_col] = df[source_col].apply(transform_func)

    if validate_pattern:
        pattern = re.compile(validate_pattern)

        # Step 2: Identify rows where staging value fails validation
        invalid_mask = (
            df[staging_col].notna() &
            ~df[staging_col].astype(str).str.fullmatch(validate_pattern)
        )

        if invalid_mask.sum() > 0:
            print(f"  Warning: {invalid_mask.sum()} transformed values "
                  f"failed validation — keeping original for these rows")
            df.loc[invalid_mask, staging_col] = df.loc[invalid_mask, source_col]

    # Step 3: Promote staging to target
    df[target_col] = df[staging_col]
    df = df.drop(columns=[staging_col])

    return df


# Apply: normalize phone numbers and validate the result
def phone_transform(val):
    result, status = normalize_phone(val)
    return result if status == "valid" else None

contacts = safe_regex_transform(
    contacts,
    source_col        = "phone",
    target_col        = "phone_clean",
    transform_func    = phone_transform,
    validate_pattern  = r"^\d{3}-\d{3}-\d{4}$"  # Normalized format check
)

print("\nPhone transformation staging check:")
print(f"  Original non-null: {contacts['phone'].notna().sum()}")
print(f"  Cleaned non-null:  {contacts['phone_clean'].notna().sum()}")
print(f"  Lost (invalid):    "
      f"{contacts['phone'].notna().sum() - contacts['phone_clean'].notna().sum()}")
```

---

### 21.6 Performance: Compiled Patterns and Vectorized Alternatives

#### When `re.compile()` Matters

Python caches recently compiled regex patterns automatically, so compiling a pattern at the module level provides negligible benefit when it is used only a few times. It matters when:

- The same pattern is called millions of times inside a loop
- The pattern is dynamically constructed and would otherwise be recompiled each call

```python
import time

# Generate a large test Series
test_series = pd.Series([
    "(902) 555-0147", "not a phone", "555-0147",
    "9025550147", "N/A"
] * 100_000)    # 500,000 values

# Method 1: Uncompiled (inside .str.contains)
start = time.time()
result1 = test_series.str.contains(
    r"^(\+?1[-.\s]?)?(\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})$",
    na=False
)
t1 = time.time() - start

# Method 2: Compiled (with .apply and re.compile)
compiled = re.compile(
    r"^(\+?1[-.\s]?)?(\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})$"
)
start = time.time()
result2 = test_series.apply(lambda x: bool(compiled.match(str(x))) if pd.notna(x) else False)
t2 = time.time() - start

print(f"str.contains (vectorized): {t1:.3f}s")
print(f"apply with compiled:       {t2:.3f}s")
print(f"\nKey insight: .str methods are FASTER than .apply — always prefer")
print(f"vectorized .str methods when the pattern is applied across a full Series.")
```

**The most important performance rule:** Pandas `.str.contains()`, `.str.extract()`, and `.str.replace()` are implemented in Cython and are significantly faster than Python `.apply()` with the `re` module. Use the `.str` accessor for full-column operations; use the `re` module for row-level logic where per-value context matters.

#### Avoiding Catastrophic Backtracking

Catastrophic backtracking occurs when a regex engine tries an exponential number of possible ways to match a string before concluding there is no match. It is caused by **nested quantifiers** on overlapping character classes:

```python
# DANGEROUS pattern — nested quantifiers with overlapping classes
# The pattern "(\w+)+" on a long string of digits with no match can hang
dangerous_pattern = r"^(\w+)+ $"    # Note the + after the group AND after \w

# The engine tries every possible way to partition the word characters
# into groups — exponential in the string length for a failing match

# SAFE equivalent
safe_pattern = r"^\w+ $"    # Just one quantifier on the character class

# Test the difference
test_string = "aaaaaaaaaaaaaaaaaaaaaa!"    # Long string that does NOT match

# Safe pattern — fast
start = time.time()
re.match(safe_pattern, test_string)
print(f"Safe pattern:      {time.time() - start:.6f}s")

# Dangerous pattern — potentially very slow; we test only briefly
# (In production, catastrophic backtracking can take minutes or crash)
```

**Rules to avoid catastrophic backtracking:**
1. Never nest quantifiers inside groups that have quantifiers: `(\w+)+` → use `\w+` instead
2. Avoid alternation between overlapping patterns: `(a+|[a-z]+)+`
3. Use possessive quantifiers or atomic groups when available (Python 3.11+ supports `(?>...)`)
4. Test patterns on intentionally pathological inputs — long strings that do not match

---

### A Complete String Extraction Pipeline

```python
def contact_data_pipeline(raw_df):
    """
    Complete contact data extraction and validation pipeline.

    Extracts, normalizes, and validates phone, email, postal code,
    product code, revenue, and URL columns. Returns the enriched
    DataFrame and a validation report.
    """
    df = raw_df.copy()

    # ── Phone ─────────────────────────────────────────────────────
    phone_results = df["phone"].apply(normalize_phone)
    df["phone_normalized"] = phone_results.apply(lambda x: x[0])
    df["phone_status"]     = phone_results.apply(lambda x: x[1])

    # ── Email ──────────────────────────────────────────────────────
    email_results = df["email"].apply(validate_email)
    df["email_clean"]  = email_results.apply(lambda x: x[0])
    df["email_domain"] = email_results.apply(lambda x: x[1])
    df["email_status"] = email_results.apply(lambda x: x[2])

    # ── Postal code ────────────────────────────────────────────────
    postal_results = df["postal_code"].apply(parse_postal_code)
    df["postal_normalized"] = postal_results.apply(lambda x: x[0])
    df["postal_country"]    = postal_results.apply(lambda x: x[1])
    df["postal_status"]     = postal_results.apply(lambda x: x[2])

    # ── Product code ───────────────────────────────────────────────
    code_results = df["product_code"].apply(extract_product_id)
    df["product_id"]     = code_results.apply(lambda x: x[0])
    df["product_status"] = code_results.apply(lambda x: x[1])

    # ── Revenue ────────────────────────────────────────────────────
    rev_results = df["revenue_str"].apply(extract_amount)
    df["revenue"]        = rev_results.apply(lambda x: x[0])
    df["currency"]       = rev_results.apply(lambda x: x[1])
    df["revenue_status"] = rev_results.apply(lambda x: x[2])

    # ── Overall extraction summary ─────────────────────────────────
    status_cols = [c for c in df.columns if c.endswith("_status")]
    summary = {}
    for col in status_cols:
        field = col.replace("_status", "")
        summary[field] = df[col].value_counts().to_dict()

    return df, summary


df_processed, pipeline_summary = contact_data_pipeline(contacts)

print("Pipeline Summary:")
print("=" * 55)
for field, counts in pipeline_summary.items():
    print(f"\n{field}:")
    for status, count in sorted(counts.items()):
        pct = count / len(df_processed) * 100
        print(f"  {status:<15} {count:>5} ({pct:.1f}%)")
```

---

### Chapter Summary

This chapter has built full regex fluency for analytical data work:

- **Regular expressions** describe patterns, not specific strings. They handle the extraction, validation, and transformation problems that exceed what `.str.replace()` and `.str.strip()` can solve.
- **The regex testing workflow** — always test on a representative sample with known good and bad inputs before applying to a full column — is the professional standard.
- **Core syntax:** character classes (`\d`, `\w`, `\s`), quantifiers (`+`, `?`, `{n,m}`), anchors (`^`, `$`, `\b`), groups (capturing, non-capturing, named), alternation (`|`), and lookahead/lookbehind assertions.
- **Extraction patterns** for phone numbers, emails, postal codes, currency amounts, product codes, and URLs cover the majority of real-world field types in business datasets.
- **The dispatcher pattern** handles heterogeneous columns containing values in multiple formats: classify the format first, then route to the appropriate parser.
- **Validation with regex** distinguishes invalid values from valid-but-dirty ones. The defensive staging approach — extract to a staging column, validate, then promote — protects the original data from being overwritten before the result is confirmed.
- **Performance:** always prefer Pandas `.str` vectorized methods over `.apply()` with `re` for full-column operations. Avoid nested quantifiers to prevent catastrophic backtracking.

---

### Key Terms

**Regular expression (regex)** — A pattern that describes a class of strings, used for matching, extraction, validation, and transformation.

**Character class** — A set of characters that can match a single position: `[A-Z]`, `\d`, `\w`, `\s`.

**Quantifier** — A modifier specifying how many times a pattern must match: `*`, `+`, `?`, `{n}`, `{n,m}`.

**Greedy quantifier** — Matches as much as possible. The default behavior.

**Lazy quantifier** — Matches as little as possible. Created by appending `?` to a greedy quantifier: `*?`, `+?`.

**Anchor** — A zero-width assertion matching a position: `^` (start), `$` (end), `\b` (word boundary).

**Capturing group** — A pattern enclosed in parentheses `()`. The matched text is returned in results and accessible via `match.group(n)`.

**Named capturing group** — A capturing group with a label: `(?P<name>pattern)`. Accessed via `match.group("name")`.

**Non-capturing group** — A group `(?:pattern)` that provides grouping without capturing. Used with quantifiers and alternation.

**Lookahead** — `(?=pattern)` asserts the position is followed by pattern without consuming it.

**Lookbehind** — `(?<=pattern)` asserts the position is preceded by pattern without consuming it.

**Dispatcher function** — A function that classifies an input value and routes it to the appropriate handler based on the classification.

**Catastrophic backtracking** — Exponential regex matching time caused by nested quantifiers on overlapping character classes.

**`re.compile()`** — Compiles a regex pattern into a reusable pattern object. Provides modest performance benefit when the same pattern is applied many times in pure Python loops.

---

### Review Questions

1. A phone column contains `"(902) 555-0147"`. Explain why `.str.strip().str.replace("-","").str.replace("(","").str.replace(")","").str.replace(" ","")` is a fragile approach, and what a regex-based solution provides instead.
2. What is the difference between `\d` and `[0-9]`? In what situation might they produce different results?
3. A regex `r"SKU\d+"` matches `"SKU-1234"` when used with `re.search()` but not with `re.fullmatch()`. Explain the difference between these two functions.
4. You need to extract the domain name from email addresses. Which is more appropriate: `.str.split("@")[1]` or a regex approach? Under what conditions would the string split approach fail?
5. Explain catastrophic backtracking in your own words. Give an example of a regex pattern that could trigger it and a safe alternative.
6. Your pipeline validates email addresses with a compiled pattern and finds 15% invalid. You examine the invalid values and find they are all valid emails from a country-specific TLD you did not include (e.g., `.museum`, `.aero`). Is this a validation problem or an extraction problem? How would you fix it?

---

### Exercises

**Exercise 21.1 — Building Regex Patterns from Scratch**

Write regex patterns for each of the following, testing each on at least five valid and three invalid examples:

1. A Canadian Social Insurance Number (SIN): three groups of three digits separated by hyphens, e.g., `123-456-789`
2. A credit card number: four groups of four digits separated by spaces or hyphens
3. A time in HH:MM or HH:MM:SS format (24-hour)
4. A latitude coordinate: optional sign, 1-2 digits, decimal point, 4-6 decimal digits, followed by N/S

**Exercise 21.2 — Phone Number Normalization Pipeline**

Using the `contacts` dataset from this chapter:
1. Analyze the raw phone column and categorize all unique formats present
2. Extend `normalize_phone()` to handle formats your analysis found that the chapter's function missed
3. Produce a before/after report: unique format count before and after normalization, valid/invalid/missing rates

**Exercise 21.3 — Multi-Format Date Dispatcher**

Create a Series with at least 50 date values in at least 6 different formats, including some that are genuinely unparseable. Apply the `parse_date_by_format()` dispatcher. Produce a format distribution report showing: how many values matched each format, how many were valid, and how many were unparseable. Plot the format distribution as a bar chart.

**Exercise 21.4 — Regex Validation Report**

Create a CRM export DataFrame with at least 8 columns that should conform to specific formats (phone, email, postal code, date, product ID, customer tier, URL, and one column of your own choosing). Write validation rules for each column, apply `regex_validation_report()`, and produce a priority-ranked list of which columns need the most cleaning.

**Exercise 21.5 — Product Code Unification**

You have transaction data from three source systems with different product code conventions:
- System A: `SKU-NNNN` (4 digits)
- System B: `PRD_NNNNNN` (6 digits)
- System C: `ITEMNNNNN` (5 digits, no separator)

Write a function that detects the source system from the code format, extracts the numeric ID, and returns a unified code in the format `PRODUCT-NNNNNN` (always 6 digits, zero-padded).

---

### Challenge Problem

**Exercise 21.6 — A Regex-Based Schema Validation Engine**

Build a reusable schema validation engine `SchemaValidator` as a class with the following interface:

```python
class SchemaValidator:
    def __init__(self, schema: dict):
        """
        schema: {
            column_name: {
                'pattern': regex_string,
                'required': bool,
                'nullable': bool,
                'transform': callable or None,  # Auto-fix if possible
                'description': str
            }
        }
        """
        ...

    def validate(self, df: pd.DataFrame) -> dict:
        """
        Validate all columns in df against the schema.
        Returns: {'valid': True/False, 'report': DataFrame, 'errors': list}
        """
        ...

    def validate_and_fix(self, df: pd.DataFrame) -> tuple:
        """
        Validate and apply transform functions to fixable violations.
        Returns: (fixed_df, validation_report)
        """
        ...
```

Implement the class with:
- Column presence checking (required columns that are absent)
- Pattern validation for each column
- Nullable handling (NaN/empty in non-nullable columns is an error)
- Optional auto-fix using the transform callable
- A validation report DataFrame
- A `to_markdown()` method that produces the report as a formatted Markdown table

Test it on the contacts dataset with a comprehensive schema covering all columns.

*This exercise builds the foundation for the schema registry in Chapter 23, where schemas are used to validate incoming data from multiple source systems before integration.*

---

> **Looking Ahead:** Chapter 22 addresses the other major category of complex data: datetime values. Where Chapter 17 taught you to parse dates and extract simple components, Chapter 22 handles the genuinely difficult problems — timezones, business-day arithmetic, resampling across time periods, and rolling window calculations that turn a transaction log into a rich set of temporal features for machine learning.

---

*Chapter 21 of 26 — Section 4: Data Wrangling Deep Dive*
*Next: Chapter 22 — Advanced Datetime Operations*
