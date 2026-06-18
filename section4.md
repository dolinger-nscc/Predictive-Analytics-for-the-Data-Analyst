<a name="section-4"></a>

# Section 4: Data Wrangling Deep Dive

*Chapters 21–26 · Appendices D & E*

**[← Back to Index](README.md)**

*© Patrick Scott Dolinger, 2025 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [patrick.dolinger@nscc.ca](mailto:patrick.dolinger@nscc.ca) · [dolinger.ca](https://dolinger.ca)*

---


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



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-4)**</sub>

---


## Chapter 22: Advanced Datetime Operations

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain the datetime hierarchy in Python and Pandas and convert between each representation
2. Localize timezone-naive datetimes and convert between timezones using the UTC-first pattern
3. Handle daylight saving time edge cases for the ambiguous and non-existent hours
4. Compute business-day-adjusted intervals and flag SLA compliance
5. Resample a time-indexed DataFrame to different frequencies and fill gaps
6. Apply rolling, expanding, and shift window functions to create temporal features
7. Engineer cyclical datetime features using sine/cosine encoding for machine learning
8. Build a complete datetime feature set for a customer churn prediction model

---

### Introduction

Chapter 17 introduced `pd.to_datetime()` and the `.dt` accessor — the tools for parsing dates and extracting simple components like year, month, and day. That is enough for basic time-related operations. It is not enough for the kinds of datetime problems that appear in professional analytical work.

Real-world datetime data is hard in specific, predictable ways. A global e-commerce platform stores transaction timestamps in UTC but needs to analyze them in the local time of each customer's region — and getting timezone conversion wrong shifts every transaction by hours, silently misattributing them to the wrong day or hour. A customer service system measures response time in business days, not calendar days — a ticket opened at 4:59 PM on Friday and resolved at 9:01 AM on Monday took 2 minutes of business time, not 64 hours. A subscription platform needs to know a customer's "30-day rolling revenue" and "revenue 30 days ago" — both require window operations that simple `.groupby()` cannot express.

This chapter handles all three categories: timezone arithmetic, business-day arithmetic, and temporal aggregation. It closes with a section on datetime feature engineering — the transformation of raw timestamps into features that machine learning models can actually learn from.

---

### 22.1 The Datetime Hierarchy in Python and Pandas

Three distinct datetime types coexist in the Python data science ecosystem. They appear in different contexts and have subtly different behaviors:

| Type | Origin | Timezone-aware? | Used for |
|---|---|---|---|
| `datetime.datetime` | Python stdlib | Optional (with `tzinfo`) | Python-level operations, `zoneinfo` |
| `pd.Timestamp` | Pandas | Optional | Pandas scalar datetime |
| `np.datetime64` | NumPy | No | NumPy array element |
| `pd.Series` of `datetime64[ns]` | Pandas | No (or with `tz=`) | DataFrame columns |

```python
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo      # Python 3.9+

# Python datetime
py_dt = datetime(2024, 3, 15, 14, 30, 0)
print(f"Python datetime: {py_dt}  type: {type(py_dt).__name__}")

# Pandas Timestamp — a subclass of Python datetime
pd_ts = pd.Timestamp("2024-03-15 14:30:00")
print(f"Pandas Timestamp: {pd_ts}  type: {type(pd_ts).__name__}")

# NumPy datetime64
np_dt = np.datetime64("2024-03-15T14:30:00")
print(f"NumPy datetime64: {np_dt}  type: {type(np_dt).__name__}")

# They are compatible but not identical
print(f"\npy_dt == pd_ts: {py_dt == pd_ts}")    # True — Timestamp is a datetime subclass
```

#### Timezone-Naive vs. Timezone-Aware

The most consequential distinction in datetime handling is between **naive** datetimes (no timezone information) and **aware** datetimes (include timezone information):

```python
# Naive — no timezone information
naive = pd.Timestamp("2024-03-15 14:30:00")
print(f"Naive:  {naive}  tzinfo: {naive.tzinfo}")    # None

# Aware — includes timezone
aware_utc = pd.Timestamp("2024-03-15 14:30:00", tz="UTC")
aware_est = pd.Timestamp("2024-03-15 14:30:00", tz="America/New_York")
print(f"UTC:    {aware_utc}")
print(f"EST:    {aware_est}")

# Comparing aware and naive raises TypeError
try:
    comparison = naive < aware_utc
except TypeError as e:
    print(f"\nExpected error: {e}")
    print("Cannot compare naive and aware datetimes")
```

This is the most common source of datetime bugs in analytical pipelines: naive timestamps from a CSV file compared against an aware timestamp from an API, silently producing wrong results or crashing.

**The UTC-first rule:** Always work in UTC internally. Convert to local time only at the display layer. This eliminates timezone conversion bugs completely — every operation happens on a single consistent reference frame.

#### Converting Between Types

```python
# Timestamp → Python datetime
pd_ts   = pd.Timestamp("2024-03-15 14:30:00")
py_dt   = pd_ts.to_pydatetime()
print(f"to_pydatetime(): {py_dt}  type: {type(py_dt).__name__}")

# Python datetime → Timestamp
ts_from_py = pd.Timestamp(py_dt)
print(f"From pydatetime: {ts_from_py}")

# numpy datetime64 → Timestamp
np_dt    = np.datetime64("2024-03-15T14:30:00")
ts_from_np = pd.Timestamp(np_dt)
print(f"From numpy: {ts_from_np}")

# Series → datetime64[ns]
dates_str = pd.Series(["2024-01-15", "2024-02-28", "2024-03-10"])
dates_dt  = pd.to_datetime(dates_str)
print(f"\nSeries dtype: {dates_dt.dtype}")    # datetime64[ns]
```

---

### 22.2 Timezone-Aware Operations

#### Localizing Naive Datetimes

A naive datetime has no timezone — it represents a "wall clock" reading with no context. Localizing assigns a timezone to a naive datetime, treating the recorded time as having been observed in that zone:

```python
import pandas as pd
import numpy as np

rng = np.random.default_rng(42)

# Simulate a global transaction dataset with timestamps recorded in local time
n = 300
local_times = pd.date_range("2024-01-01", periods=n, freq="h")

transactions = pd.DataFrame({
    "transaction_id": [f"TXN-{i:05d}" for i in range(n)],
    "timestamp_local": local_times,
    "region":         rng.choice(["East_US", "West_US", "London", "Sydney"], n),
    "revenue":        rng.lognormal(7.5, 0.5, n),
})

# The timestamps are naive — no timezone recorded
print(f"timestamp_local dtype: {transactions['timestamp_local'].dtype}")
print(f"tzinfo: {transactions['timestamp_local'].dt.tz}")    # None

# Map regions to timezone strings
REGION_TIMEZONES = {
    "East_US": "America/New_York",
    "West_US": "America/Los_Angeles",
    "London":  "Europe/London",
    "Sydney":  "Australia/Sydney",
}

# Localize and convert to UTC for each region
def localize_to_utc(group_df, tz_string):
    """Localize a naive timestamp column to the given timezone and convert to UTC."""
    return (
        group_df["timestamp_local"]
        .dt.tz_localize(tz_string, ambiguous="NaT", nonexistent="NaT")
        .dt.tz_convert("UTC")
    )

utc_timestamps = []
for region, tz_str in REGION_TIMEZONES.items():
    mask = transactions["region"] == region
    utc_ts = localize_to_utc(transactions[mask], tz_str)
    utc_timestamps.append(utc_ts)

transactions["timestamp_utc"] = pd.concat(utc_timestamps).sort_index()

print("\nBefore and after UTC conversion (sample):")
sample = transactions[["transaction_id","region","timestamp_local","timestamp_utc"]].head(8)
print(sample.to_string(index=False))
```

#### Converting Between Timezones

Once stored in UTC, converting for display is straightforward:

```python
# Convert UTC to specific local timezones for display
transactions["timestamp_london"] = (
    transactions["timestamp_utc"]
    .dt.tz_convert("Europe/London")
)

transactions["timestamp_sydney"] = (
    transactions["timestamp_utc"]
    .dt.tz_convert("Australia/Sydney")
)

print("\nTimezone comparison for one transaction:")
row = transactions.iloc[100]
print(f"  UTC:    {row['timestamp_utc']}")
print(f"  London: {row['timestamp_london']}")
print(f"  Sydney: {row['timestamp_sydney']}")
```

#### Daylight Saving Time Edge Cases

Daylight saving time (DST) creates two problematic clock moments every year:

**The "spring forward" gap:** Clocks jump forward at 2:00 AM, so times between 2:00 and 3:00 AM do not exist. Any timestamp recorded in this window is **nonexistent**.

**The "fall back" ambiguity:** Clocks fall back at 2:00 AM, so times between 1:00 and 2:00 AM occur twice. Any timestamp recorded in this window is **ambiguous** — it could be the first or second occurrence.

```python
# Demonstrate the spring-forward gap (March 10, 2024 in US Eastern time)
# Clocks spring from 2:00 AM to 3:00 AM — the 2:30 AM hour does not exist

nonexistent_time = pd.Series([pd.Timestamp("2024-03-10 02:30:00")])

# nonexistent="raise" — raises pytz.exceptions.NonExistentTimeError
# nonexistent="NaT"   — converts to NaT (recommended for pipelines)
# nonexistent="shift_forward" — shifts to 3:00 AM (the next valid time)

result_nat   = nonexistent_time.dt.tz_localize("America/New_York",
                                                 nonexistent="NaT")
result_shift = nonexistent_time.dt.tz_localize("America/New_York",
                                                 nonexistent="shift_forward")

print("Spring forward (2024-03-10 02:30 Eastern):")
print(f"  nonexistent='NaT':          {result_nat.iloc[0]}")
print(f"  nonexistent='shift_forward':{result_shift.iloc[0]}")

# Demonstrate the fall-back ambiguity (November 3, 2024 in US Eastern time)
# 1:30 AM occurs twice — once as EDT (UTC-4) and once as EST (UTC-5)

ambiguous_time = pd.Series([pd.Timestamp("2024-11-03 01:30:00")])

result_first  = ambiguous_time.dt.tz_localize("America/New_York",
                                                ambiguous=True)   # First occurrence (EDT)
result_second = ambiguous_time.dt.tz_localize("America/New_York",
                                                ambiguous=False)  # Second occurrence (EST)
result_nat2   = ambiguous_time.dt.tz_localize("America/New_York",
                                               ambiguous="NaT")

print("\nFall back (2024-11-03 01:30 Eastern):")
print(f"  ambiguous=True (first/EDT):  {result_first.iloc[0]}")
print(f"  ambiguous=False (second/EST):{result_second.iloc[0]}")
print(f"  ambiguous='NaT':             {result_nat2.iloc[0]}")
```

**Recommended pipeline approach:** Use `ambiguous="NaT"` and `nonexistent="NaT"` in all automated pipelines. NaT values produced this way are then handled as missing data — inspect them and decide whether to shift or discard. Never use `ambiguous="raise"` in a pipeline that processes production data — it will crash the moment DST transition dates are encountered.

#### A Complete Timezone Pipeline

```python
def align_to_utc(df, timestamp_col, region_col, tz_map,
                  ambiguous="NaT", nonexistent="NaT"):
    """
    Localize a naive timestamp column to UTC, using region-specific timezones.

    Parameters
    ----------
    df : pd.DataFrame
    timestamp_col : str
        Column containing naive timestamps.
    region_col : str
        Column containing region identifiers.
    tz_map : dict
        {region: timezone_string} mapping.
    ambiguous, nonexistent : str
        Handling for DST edge cases. Default 'NaT' for safe pipeline operation.

    Returns
    -------
    pd.DataFrame
        With a new 'timestamp_utc' column. Reports DST issues found.
    """
    df_out = df.copy()
    utc_series = pd.Series(pd.NaT, index=df_out.index, dtype="datetime64[ns, UTC]")

    dst_issues = 0
    for region, tz_str in tz_map.items():
        mask = df_out[region_col] == region
        if not mask.any():
            continue

        localized = (
            df_out.loc[mask, timestamp_col]
            .dt.tz_localize(tz_str, ambiguous=ambiguous, nonexistent=nonexistent)
            .dt.tz_convert("UTC")
        )
        dst_issues += localized.isna().sum() - df_out.loc[mask, timestamp_col].isna().sum()
        utc_series.loc[mask] = localized

    df_out["timestamp_utc"] = utc_series

    if dst_issues > 0:
        print(f"  ⚠ {dst_issues} timestamps became NaT due to DST edge cases")

    return df_out


transactions_utc = align_to_utc(
    transactions.drop(columns=["timestamp_utc","timestamp_london","timestamp_sydney"],
                       errors="ignore"),
    timestamp_col = "timestamp_local",
    region_col    = "region",
    tz_map        = REGION_TIMEZONES
)

print(f"UTC alignment complete: {transactions_utc['timestamp_utc'].notna().sum()} "
      f"of {len(transactions_utc)} rows successfully localized")
```

---

### 22.3 Business Day Arithmetic

Calendar-day arithmetic is straightforward — subtract two dates and count days. Business-day arithmetic requires knowing which days are weekends and which are holidays, and none of that is embedded in timestamps.

#### Adding and Subtracting Business Days

```python
# pd.offsets.BDay() — one business day
today     = pd.Timestamp("2024-03-15")    # Friday
next_bday = today + pd.offsets.BDay(1)    # Monday March 18
prev_bday = today - pd.offsets.BDay(1)    # Thursday March 14

print(f"Today (Friday):   {today.strftime('%A %Y-%m-%d')}")
print(f"+1 business day:  {next_bday.strftime('%A %Y-%m-%d')}")
print(f"-1 business day:  {prev_bday.strftime('%A %Y-%m-%d')}")

# Apply to a Series of timestamps
open_dates = pd.Series([
    pd.Timestamp("2024-03-14"),    # Thursday
    pd.Timestamp("2024-03-15"),    # Friday
    pd.Timestamp("2024-03-16"),    # Saturday
    pd.Timestamp("2024-03-17"),    # Sunday
    pd.Timestamp("2024-03-18"),    # Monday
])

# Deadline: 5 business days after opening
deadlines = open_dates + pd.offsets.BDay(5)
comparison = pd.DataFrame({
    "open_date":    open_dates,
    "open_weekday": open_dates.dt.day_name(),
    "deadline":     deadlines,
    "deadline_day": deadlines.dt.day_name(),
})
print("\n5 business day deadlines:")
print(comparison.to_string(index=False))
```

#### Counting Business Days Between Dates: `np.busday_count()`

```python
# Count business days between two dates
start = np.datetime64("2024-03-15")    # Friday
end   = np.datetime64("2024-03-25")    # Monday (next week)

calendar_days = (pd.Timestamp(end) - pd.Timestamp(start)).days
business_days = np.busday_count(start, end)

print(f"From {start} to {end}:")
print(f"  Calendar days:  {calendar_days}")
print(f"  Business days:  {business_days}")    # 7 (Mon-Fri of week 1, Mon of week 2)
```

#### Custom Business Day Calendars with Holidays

The built-in `BDay()` only excludes weekends. For SLA calculations, you typically need to exclude public holidays as well:

```python
from pandas.tseries.holiday import (
    AbstractHolidayCalendar, Holiday, nearest_workday,
    USFederalHolidayCalendar
)
from pandas.tseries.offsets import CustomBusinessDay

# Option 1: Built-in US Federal Holiday Calendar
us_holidays = USFederalHolidayCalendar()
us_bday     = CustomBusinessDay(calendar=us_holidays)

# A ticket opened the day before Thanksgiving and resolved 2 business days later
thanksgiving_eve = pd.Timestamp("2024-11-27")
resolved         = thanksgiving_eve + 2 * us_bday
print(f"Opened:   {thanksgiving_eve.strftime('%A %Y-%m-%d')}")
print(f"Resolved: {resolved.strftime('%A %Y-%m-%d')}  "
      f"(2 US business days later, skipping Thanksgiving & weekend)")

# Option 2: Custom calendar for a specific country
# (install the 'holidays' library: pip install holidays)
try:
    import holidays as hdays

    # Canadian federal holidays for 2024
    ca_holidays_2024 = hdays.Canada(years=2024)
    ca_holiday_dates = [pd.Timestamp(d) for d in ca_holidays_2024.keys()]

    ca_bday = CustomBusinessDay(holidays=ca_holiday_dates)
    print(f"\nCanadian business days in our transaction period:")
    date_range = pd.date_range("2024-01-01", "2024-01-15", freq=ca_bday)
    for d in date_range:
        print(f"  {d.strftime('%A %Y-%m-%d')}")

except ImportError:
    print("\n(Install 'holidays' library for country-specific holiday calendars)")
    print("  pip install holidays")
```

#### SLA Compliance Calculation

A practical application: computing whether support tickets were resolved within a service level agreement (SLA):

```python
rng = np.random.default_rng(42)
n   = 100

# Support ticket dataset
support_tickets = pd.DataFrame({
    "ticket_id":     [f"TKT-{i:04d}" for i in range(n)],
    "created_at":    pd.date_range("2024-01-02", periods=n, freq="h"),
    "resolved_at":   pd.date_range("2024-01-02", periods=n, freq="h") +
                     pd.to_timedelta(rng.integers(2, 200, n), unit="h"),
    "priority":      rng.choice(["P1","P2","P3"], n, p=[0.15,0.35,0.50]),
})

# SLA targets by priority (business hours to resolve)
SLA_TARGETS = {"P1": 4, "P2": 24, "P3": 72}

def compute_business_hours(start_ts, end_ts, bday_offset):
    """
    Compute business hours between two timestamps.
    Simplified: counts business days × 8 hours.
    """
    if pd.isna(start_ts) or pd.isna(end_ts):
        return None

    # Normalize to dates for business day counting
    start_date = np.datetime64(start_ts.date())
    end_date   = np.datetime64(end_ts.date())

    bdays = np.busday_count(start_date, end_date)

    # Add partial day hours
    start_hour  = start_ts.hour
    end_hour    = end_ts.hour
    hours_start = max(0, 17 - start_hour)   # Hours remaining in first workday (9-17)
    hours_end   = max(0, end_hour - 9)       # Hours elapsed on final workday

    if bdays == 0:
        return max(0, end_hour - start_hour)
    return hours_start + (bdays - 1) * 8 + hours_end


# Count business days (simplified: calendar days × 5/7 approximation)
support_tickets["calendar_hours"] = (
    support_tickets["resolved_at"] - support_tickets["created_at"]
).dt.total_seconds() / 3600

support_tickets["business_days"] = support_tickets.apply(
    lambda row: np.busday_count(
        np.datetime64(row["created_at"].date()),
        np.datetime64(row["resolved_at"].date())
    ),
    axis=1
)

# SLA compliance
support_tickets["sla_target_bdays"] = support_tickets["priority"].map(
    {"P1": 0.5, "P2": 3, "P3": 9}    # Business days equivalent of P1=4h, P2=24h, P3=72h
)

support_tickets["sla_met"] = (
    support_tickets["business_days"] <= support_tickets["sla_target_bdays"]
)

# Summary
print("SLA Compliance Report:")
print("=" * 50)
sla_summary = (
    support_tickets
    .groupby("priority")
    .agg(
        total         = ("ticket_id",   "count"),
        sla_met       = ("sla_met",     "sum"),
        avg_bdays     = ("business_days","mean"),
    )
    .assign(compliance_pct=lambda x: (x["sla_met"] / x["total"] * 100).round(1))
    .round({"avg_bdays": 1})
)
print(sla_summary.to_string())
```

---

### 22.4 Time-Series Resampling and Aggregation

Resampling changes the frequency of a time-indexed dataset. **Downsampling** aggregates fine-grained data to coarser intervals (daily → weekly → monthly). **Upsampling** fills in missing intervals at a finer frequency (monthly → daily with interpolation).

#### Setting Up a Time-Indexed DataFrame

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
rng = np.random.default_rng(42)

# Daily transaction totals over two years
daily_dates   = pd.date_range("2022-01-01", "2023-12-31", freq="D")
daily_revenue = pd.Series(
    # Trend: growing base with weekly seasonality and noise
    (np.arange(len(daily_dates)) * 50 +          # Upward trend
     50000 +                                       # Baseline
     8000 * np.sin(2 * np.pi * np.arange(len(daily_dates)) / 7) +  # Weekly cycle
     rng.normal(0, 3000, len(daily_dates))),       # Random noise
    index=daily_dates,
    name="revenue"
)

# Ensure no negative values
daily_revenue = daily_revenue.clip(lower=0)

print(f"Daily series: {len(daily_revenue)} observations")
print(f"Date range: {daily_revenue.index[0].date()} to {daily_revenue.index[-1].date()}")
print(f"\nAnnual stats:")
for year in [2022, 2023]:
    yr = daily_revenue[str(year)]
    print(f"  {year}: mean=${yr.mean():,.0f}, total=${yr.sum():,.0f}")
```

#### Downsampling: Aggregating to Coarser Frequencies

```python
# Resample to different frequencies
weekly    = daily_revenue.resample("W").sum()        # Weekly total
monthly   = daily_revenue.resample("MS").sum()       # Monthly total (Month Start)
quarterly = daily_revenue.resample("QS").sum()       # Quarterly total (Quarter Start)

print("Frequency comparison — first 6 periods of each:")
print(f"\nWeekly (W):")
print(weekly.head(6).apply(lambda x: f"${x:,.0f}").to_string())

print(f"\nMonthly (MS):")
print(monthly.head(6).apply(lambda x: f"${x:,.0f}").to_string())

print(f"\nQuarterly (QS):")
print(quarterly.head(6).apply(lambda x: f"${x:,.0f}").to_string())
```

**Common frequency aliases:**

| Alias | Frequency |
|---|---|
| `"D"` | Calendar day |
| `"B"` | Business day |
| `"W"` | Weekly (end on Sunday) |
| `"MS"` | Month start |
| `"M"` | Month end |
| `"QS"` | Quarter start |
| `"Q"` | Quarter end |
| `"YS"` or `"AS"` | Year start |
| `"h"` | Hourly |
| `"min"` or `"T"` | Minute |

#### Applying Multiple Aggregations

```python
# Multiple statistics from a single resample
monthly_stats = daily_revenue.resample("MS").agg(
    total  = "sum",
    mean   = "mean",
    std    = "std",
    min    = "min",
    max    = "max",
    count  = "count"
).round(0)

print("\nMonthly statistics:")
print(monthly_stats.head(8).to_string())
```

#### Upsampling: Filling Missing Intervals

```python
# Start from monthly data and upsample to daily
monthly_totals = pd.Series(
    [420000, 385000, 512000, 498000, 531000, 476000],
    index=pd.date_range("2024-01-01", periods=6, freq="MS")
)

# Upsample to daily — creates NaN for all non-month-start dates
daily_upsampled = monthly_totals.resample("D").asfreq()

print(f"Monthly count: {len(monthly_totals)}")
print(f"Daily count:   {len(daily_upsampled)}")
print(f"NaN values:    {daily_upsampled.isna().sum()}")

# Fill strategies
daily_ffill       = daily_upsampled.ffill()          # Forward fill
daily_interpolate = daily_upsampled.interpolate()    # Linear interpolation

# Visualize the comparison
fig, ax = plt.subplots(figsize=(12, 5))
ax.scatter(monthly_totals.index, monthly_totals.values,
           color="black", zorder=5, label="Monthly actuals", s=60)
ax.plot(daily_ffill.index, daily_ffill.values,
        color="steelblue", linewidth=1.5, label="Forward fill", alpha=0.8)
ax.plot(daily_interpolate.index, daily_interpolate.values,
        color="tomato", linewidth=1.5, linestyle="--",
        label="Interpolated", alpha=0.8)
ax.yaxis.set_major_formatter(
    plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"${y/1000:.0f}K")
)
ax.set_title("Upsampling Monthly Revenue to Daily\nForward Fill vs. Interpolation")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/upsampling_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Resampling a DataFrame with Multiple Columns

```python
# Daily transactions with amount and region
daily_txn = pd.DataFrame({
    "amount":   rng.lognormal(7.5, 0.5, len(daily_dates)),
    "quantity": rng.integers(1, 10, len(daily_dates)),
    "region":   rng.choice(["East","West","North","South"], len(daily_dates)),
}, index=daily_dates)

# Resample with different functions per column
monthly_txn = daily_txn.resample("MS").agg(
    total_amount   = ("amount",   "sum"),
    avg_amount     = ("amount",   "mean"),
    total_qty      = ("quantity", "sum"),
    # Most common region each month — mode from a groupby
)

# For categorical columns: use groupby + resample combination
region_monthly = (
    daily_txn
    .groupby([pd.Grouper(freq="MS"), "region"])["amount"]
    .sum()
    .unstack("region")
    .fillna(0)
)
region_monthly.columns.name = None

print("\nMonthly revenue by region (first 4 months):")
print(region_monthly.head(4).applymap(lambda x: f"${x:,.0f}").to_string())
```

---

### 22.5 Rolling and Expanding Window Functions

Rolling and expanding windows are the primary tools for creating **temporal features** — statistics computed over a trailing window that give a model context about what has been happening recently.

#### `df.rolling()` — Sliding Window Statistics

```python
# 7-day rolling average and standard deviation
rolling_7  = daily_revenue.rolling(window=7)
rolling_30 = daily_revenue.rolling(window=30)

daily_revenue_df = pd.DataFrame({
    "revenue":      daily_revenue,
    "ma_7":         rolling_7.mean(),
    "ma_30":        rolling_30.mean(),
    "std_30":       rolling_30.std(),
    "min_30":       rolling_30.min(),
    "max_30":       rolling_30.max(),
})

print("Rolling statistics (first 35 rows shown from day 30):")
print(daily_revenue_df.iloc[28:35].round(0).to_string())
```

> **The warm-up period:** The first `window - 1` values of a rolling computation are NaN because there are not enough preceding observations to fill the window. A 30-day rolling mean produces 29 NaN values at the start. For feature engineering, either use `min_periods=1` (compute with whatever data is available) or accept the NaN values and drop the warm-up rows from the training set.

```python
# min_periods=1: compute even with partial windows
daily_revenue_df["ma_30_partial"] = daily_revenue.rolling(window=30, min_periods=1).mean()

# Compare
print(f"\nNaN count with default min_periods: "
      f"{daily_revenue_df['ma_30'].isna().sum()}")
print(f"NaN count with min_periods=1:       "
      f"{daily_revenue_df['ma_30_partial'].isna().sum()}")
```

#### Rolling Window on a DataFrame Column

```python
# Apply rolling on a DataFrame with proper time index
txn_sorted = daily_txn.sort_index()

txn_sorted["rolling_7d_revenue"]  = txn_sorted["amount"].rolling("7D").mean()
txn_sorted["rolling_30d_revenue"] = txn_sorted["amount"].rolling("30D").mean()
txn_sorted["rolling_30d_std"]     = txn_sorted["amount"].rolling("30D").std()

# Time-based windows ("7D", "30D") use the index directly — no fixed row count
# This handles irregular time series correctly (missing days do not distort the window)
print("\nTime-based rolling vs. row-based rolling:")
print("  '7D' means the last 7 calendar days of data, not the last 7 rows.")
print("  Use time-based windows for irregular time series to get correct windows.")
```

#### Visualizing Rolling Statistics

```python
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

# Revenue with moving averages
axes[0].plot(daily_revenue.index, daily_revenue.values,
             color="lightblue", linewidth=0.8, alpha=0.7, label="Daily revenue")
axes[0].plot(daily_revenue_df["ma_7"].index, daily_revenue_df["ma_7"],
             color="steelblue", linewidth=2, label="7-day MA")
axes[0].plot(daily_revenue_df["ma_30"].index, daily_revenue_df["ma_30"],
             color="navy", linewidth=2.5, label="30-day MA")
axes[0].yaxis.set_major_formatter(
    plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"${y:,.0f}")
)
axes[0].set_title("Revenue with Rolling Moving Averages")
axes[0].legend()

# Rolling standard deviation (volatility)
axes[1].fill_between(daily_revenue_df["std_30"].index,
                     daily_revenue_df["std_30"],
                     color="tomato", alpha=0.4, label="30-day rolling std dev")
axes[1].plot(daily_revenue_df["std_30"].index, daily_revenue_df["std_30"],
             color="tomato", linewidth=1.5)
axes[1].yaxis.set_major_formatter(
    plt.matplotlib.ticker.FuncFormatter(lambda y, _: f"${y:,.0f}")
)
axes[1].set_title("Revenue Volatility (30-Day Rolling Std Dev)")
axes[1].legend()

plt.tight_layout()
plt.savefig("outputs/rolling_statistics.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### `df.expanding()` — Cumulative Statistics

An expanding window grows from the start to the current observation — equivalent to "all data up to this point":

```python
# Expanding (cumulative) statistics
daily_revenue_df["cum_mean"]  = daily_revenue.expanding().mean()
daily_revenue_df["cum_total"] = daily_revenue.expanding().sum()

print("Expanding statistics (last 5 rows):")
print(daily_revenue_df[["revenue","cum_mean","cum_total"]].tail(5).round(0).to_string())
```

Expanding statistics are useful for cumulative KPIs ("total revenue to date", "all-time average order value") and for computing running benchmarks.

#### `df.shift()` — Lag Features

**Lag features** are the values of a variable at previous time points. They are one of the most important inputs to time-series machine learning models because they allow the model to learn how the current value relates to its own recent history:

```python
# Lag features: revenue at previous time points
daily_revenue_df["lag_1d"]  = daily_revenue.shift(1)    # Yesterday's revenue
daily_revenue_df["lag_7d"]  = daily_revenue.shift(7)    # Same day last week
daily_revenue_df["lag_30d"] = daily_revenue.shift(30)   # Same day last month

# Lead features (future values — only valid for targets, not features in live models)
daily_revenue_df["lead_7d"] = daily_revenue.shift(-7)   # Revenue 7 days from now

# Month-over-month change
daily_revenue_df["mom_change"] = (
    (daily_revenue - daily_revenue.shift(30)) / daily_revenue.shift(30) * 100
)

print("Lag features (sample from day 35):")
cols = ["revenue","lag_1d","lag_7d","lag_30d","mom_change"]
print(daily_revenue_df[cols].iloc[32:37].round(1).to_string())
```

---

### 22.6 Datetime Feature Engineering

Machine learning models cannot directly use datetime values — they require numeric inputs. Datetime feature engineering transforms raw timestamps into numeric features that capture the information a model can learn from.

#### Simple Extraction Features

```python
rng = np.random.default_rng(42)
n   = 1000

# Customer event dataset with timestamps
events = pd.DataFrame({
    "customer_id": rng.integers(1001, 1101, n),
    "event_time":  pd.date_range("2023-01-01", periods=n, freq="h"),
    "purchase":    rng.choice([0, 1], n, p=[0.7, 0.3]),
    "amount":      np.where(rng.random(n) < 0.3, rng.lognormal(7, 0.5, n), 0),
})

# Direct extraction features
events["year"]        = events["event_time"].dt.year
events["month"]       = events["event_time"].dt.month
events["day"]         = events["event_time"].dt.day
events["hour"]        = events["event_time"].dt.hour
events["day_of_week"] = events["event_time"].dt.dayofweek    # 0=Mon, 6=Sun
events["quarter"]     = events["event_time"].dt.quarter
events["is_weekend"]  = (events["event_time"].dt.dayofweek >= 5).astype(int)
events["is_month_end"]= events["event_time"].dt.is_month_end.astype(int)
```

#### Cyclical Encoding: Sine and Cosine Features

A naive numeric encoding of `month` treats December (12) and January (1) as far apart when they are actually adjacent on the calendar. **Cyclical encoding** maps circular features onto a unit circle using sine and cosine, so the model sees 12 and 1 as neighbors:

$$\text{month\_sin} = \sin\left(\frac{2\pi \cdot \text{month}}{12}\right), \quad \text{month\_cos} = \cos\left(\frac{2\pi \cdot \text{month}}{12}\right)$$

```python
def cyclical_encode(series, period):
    """
    Encode a cyclical variable as sine and cosine components.

    Parameters
    ----------
    series : pd.Series
        The cyclical variable (e.g., month 1-12, hour 0-23).
    period : int
        The full cycle length (12 for months, 24 for hours, 7 for weekdays).

    Returns
    -------
    tuple of (pd.Series, pd.Series)
        (sin_component, cos_component)
    """
    angle = 2 * np.pi * series / period
    return np.sin(angle), np.cos(angle)


# Encode month, hour, and day of week cyclically
events["month_sin"], events["month_cos"] = cyclical_encode(events["month"], 12)
events["hour_sin"],  events["hour_cos"]  = cyclical_encode(events["hour"],  24)
events["dow_sin"],   events["dow_cos"]   = cyclical_encode(events["day_of_week"], 7)

# Visualize: cyclical encoding preserves adjacency
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Raw month number — December and January appear far apart
axes[0].scatter(range(1, 13), [0]*12, s=200,
                c=range(1, 13), cmap="hsv")
for m in range(1, 13):
    axes[0].annotate(str(m), (m, 0.02), ha="center")
axes[0].set_title("Raw Month Number\n(Dec=12 and Jan=1 appear far apart)")
axes[0].set_xlabel("Month")
axes[0].set_yticks([])

# Cyclical encoding — December and January are neighbors on the circle
sin_vals, cos_vals = cyclical_encode(pd.Series(range(1, 13)), 12)
axes[1].scatter(cos_vals, sin_vals, s=200, c=range(1, 13), cmap="hsv")
for m, (x, y) in enumerate(zip(cos_vals, sin_vals), start=1):
    axes[1].annotate(str(m), (x + 0.05, y + 0.05), fontsize=9)
axes[1].set_title("Cyclical Encoding\n(Dec=12 and Jan=1 are neighbors)")
axes[1].set_xlabel("cos(month)")
axes[1].set_ylabel("sin(month)")
axes[1].set_aspect("equal")
axes[1].axhline(0, color="grey", linewidth=0.5)
axes[1].axvline(0, color="grey", linewidth=0.5)

plt.suptitle("Cyclical Encoding Preserves Calendar Adjacency", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/cyclical_encoding.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Holiday Indicators

```python
try:
    import holidays as hdays

    ca_holidays = hdays.Canada(years=[2023, 2024])

    events["is_holiday"] = events["event_time"].dt.date.apply(
        lambda d: int(d in ca_holidays)
    )
    events["days_to_holiday"] = events["event_time"].apply(
        lambda ts: min(
            [(h_date - ts.date()).days for h_date in ca_holidays.keys()
             if (h_date - ts.date()).days >= 0],
            default=np.nan
        )
    )

    print(f"Holiday indicators added:")
    print(f"  Events on holidays: {events['is_holiday'].sum()}")

except ImportError:
    # Fallback: mark weekends as a proxy for low-activity periods
    events["is_holiday"] = events["is_weekend"]
    print("(holidays library not installed — using weekend as proxy)")
```

#### Days Since Reference Events

"Recency" features measure how long ago a key event occurred:

```python
# Reference dates (could come from customer registration, first purchase, etc.)
reference_date = pd.Timestamp("2023-01-01")
today          = pd.Timestamp("2024-01-01")

events["days_since_ref"]   = (events["event_time"] - reference_date).dt.days
events["days_until_year_end"] = (pd.Timestamp("2023-12-31") - events["event_time"]).dt.days.clip(0)
```

#### Building a Complete Customer Churn Feature Set

Combining all techniques to create a temporal feature matrix suitable for a churn prediction model:

```python
def build_customer_temporal_features(events_df, customer_id_col="customer_id",
                                      timestamp_col="event_time",
                                      amount_col="amount"):
    """
    Build a per-customer temporal feature matrix from an events DataFrame.

    Parameters
    ----------
    events_df : pd.DataFrame
        Long-format event data with one row per event.
    customer_id_col, timestamp_col, amount_col : str
        Column names.

    Returns
    -------
    pd.DataFrame
        Wide-format feature matrix, one row per customer.
    """
    df = events_df.copy().sort_values([customer_id_col, timestamp_col])

    # ── Per-customer aggregate features ──────────────────────────
    agg_features = df.groupby(customer_id_col).agg(
        first_event       = (timestamp_col, "min"),
        last_event        = (timestamp_col, "max"),
        n_events          = (timestamp_col, "count"),
        total_amount      = (amount_col,    "sum"),
        avg_amount        = (amount_col,    "mean"),
        std_amount        = (amount_col,    lambda x: x.std() if len(x) > 1 else 0),
        n_purchases       = ("purchase",    "sum") if "purchase" in df.columns else
                            (amount_col,    lambda x: (x > 0).sum()),
    ).reset_index()

    # ── Recency and tenure ────────────────────────────────────────
    analysis_date = df[timestamp_col].max()

    agg_features["tenure_days"] = (
        analysis_date - agg_features["first_event"]
    ).dt.days

    agg_features["recency_days"] = (
        analysis_date - agg_features["last_event"]
    ).dt.days

    agg_features["purchase_frequency"] = np.where(
        agg_features["tenure_days"] > 0,
        agg_features["n_purchases"] / (agg_features["tenure_days"] / 30),
        0
    )

    # ── Time-of-day preference ─────────────────────────────────────
    hour_features = (
        df.assign(hour=df[timestamp_col].dt.hour)
        .groupby(customer_id_col)["hour"]
        .agg(
            preferred_hour=lambda x: x.mode()[0] if len(x) > 0 else 12,
            pct_business_hours=lambda x: ((x >= 9) & (x <= 17)).mean()
        )
        .reset_index()
    )

    # ── Day-of-week preference ─────────────────────────────────────
    dow_features = (
        df.assign(dow=df[timestamp_col].dt.dayofweek)
        .groupby(customer_id_col)["dow"]
        .agg(pct_weekend=lambda x: (x >= 5).mean())
        .reset_index()
    )

    # ── Month-of-year preference ───────────────────────────────────
    month_features = (
        df.assign(month=df[timestamp_col].dt.month)
        .groupby(customer_id_col)["month"]
        .agg(
            preferred_month=lambda x: x.mode()[0] if len(x) > 0 else 6
        )
        .reset_index()
    )

    # ── Merge all features ─────────────────────────────────────────
    feature_matrix = (
        agg_features
        .merge(hour_features,  on=customer_id_col, how="left")
        .merge(dow_features,   on=customer_id_col, how="left")
        .merge(month_features, on=customer_id_col, how="left")
    )

    # ── Cyclical encoding for time preferences ─────────────────────
    feature_matrix["preferred_hour_sin"], feature_matrix["preferred_hour_cos"] = \
        cyclical_encode(feature_matrix["preferred_hour"],  24)
    feature_matrix["preferred_month_sin"], feature_matrix["preferred_month_cos"] = \
        cyclical_encode(feature_matrix["preferred_month"], 12)

    # Drop raw datetime columns — models need numerics
    feature_matrix = feature_matrix.drop(
        columns=["first_event", "last_event", "preferred_hour", "preferred_month"]
    )

    return feature_matrix


customer_features = build_customer_temporal_features(events)
print(f"Customer feature matrix: {customer_features.shape}")
print(f"\nFeature columns ({customer_features.shape[1]}):")
for col in customer_features.columns:
    print(f"  {col:<35} {str(customer_features[col].dtype)}")

print(f"\nSample customer features:")
print(customer_features.head(3).round(3).T.to_string())
```

---

### Chapter Summary

This chapter has built the complete toolkit for professional datetime work:

- **The datetime hierarchy** has three types: Python `datetime`, Pandas `Timestamp`, and NumPy `datetime64`. All three are interoperable. The critical distinction is timezone-naive vs. timezone-aware — mixing them in operations is a common source of silent bugs.
- **The UTC-first pattern:** always store timestamps in UTC; convert to local time only for display. Use `.dt.tz_localize()` to assign timezone context to naive datetimes, then `.dt.tz_convert("UTC")` to standardize.
- **DST edge cases** — the nonexistent spring-forward hour and the ambiguous fall-back hour — are handled with `nonexistent="NaT"` and `ambiguous="NaT"` in production pipelines. NaT values are then handled as missing data.
- **Business-day arithmetic** uses `pd.offsets.BDay()` for addition/subtraction and `np.busday_count()` for counting. `CustomBusinessDay` adds country-specific holiday calendars.
- **Resampling** with `df.resample()` aggregates time-indexed data to different frequencies. Downsampling produces coarser aggregates; upsampling with `.ffill()` or `.interpolate()` fills gaps.
- **Rolling windows** produce sliding-window statistics for temporal features. `min_periods=1` handles the warm-up period. Time-based windows (`"7D"`) handle irregular series correctly.
- **Lag features** with `df.shift()` are among the most predictive inputs to time-series models, encoding the relationship between a variable and its own recent history.
- **Datetime feature engineering** transforms raw timestamps into ML-compatible features: direct extraction (year, month, hour), cyclical encoding (sine/cosine for circular features), holiday indicators, and recency/tenure measures.

---

### Key Terms

**Timezone-naive datetime** — A datetime with no timezone information. `.tzinfo` is `None`.

**Timezone-aware datetime** — A datetime with explicit timezone information. Enables correct cross-timezone arithmetic.

**UTC (Coordinated Universal Time)** — The global time reference standard. All aware datetimes should be stored in UTC and converted for display.

**`.dt.tz_localize()`** — Assigns a timezone to a naive datetime Series without shifting the wall clock time.

**`.dt.tz_convert()`** — Converts an aware datetime Series from one timezone to another, adjusting the time value.

**DST (Daylight Saving Time)** — Seasonal clock adjustment. Creates nonexistent hours (spring) and ambiguous hours (fall).

**`pd.offsets.BDay()`** — Pandas business day offset. Skips weekends in date arithmetic.

**`np.busday_count()`** — Counts business days between two dates.

**`CustomBusinessDay`** — A business day offset that excludes specified holidays.

**`df.resample()`** — GroupBy for time-indexed data. Groups observations by time interval and applies aggregation functions.

**Downsampling** — Aggregating fine-grained time series to coarser frequency (daily → monthly).

**Upsampling** — Generating more frequent time points from sparse data, filling with forward fill or interpolation.

**`df.rolling(window)`** — Applies a function over a sliding window of fixed size.

**`df.expanding()`** — Applies a function over an expanding window from the series start to the current position.

**`df.shift(n)`** — Shifts a column by n periods, creating lag (positive n) or lead (negative n) features.

**Cyclical encoding** — Representing a circular variable (month, hour, day of week) as sine and cosine components so that the model sees adjacent values as near each other.

**Lag feature** — A feature representing the value of a variable at a previous time point. Captures temporal autocorrelation.

---

### Review Questions

1. A global transaction dataset has timestamps stored as naive datetimes, with a "region" column indicating where each transaction occurred. Describe the full pipeline needed to align all timestamps to UTC.
2. A customer's support ticket was opened at 11:30 PM on a Thursday and resolved at 9:15 AM the following Monday. How many business hours did resolution take? How would you compute this in Pandas?
3. What is the "warm-up period" problem in rolling window calculations, and what are the two ways to handle it? When is each approach appropriate?
4. Explain why a raw numeric encoding of `hour` (0–23) is a poor ML feature, and how cyclical encoding fixes the problem. Draw a conceptual diagram of the encoding.
5. `df.resample("MS").sum()` and `df.groupby(df.index.to_period("M")).sum()` both produce monthly totals. What is the practical difference, and when would you choose each?
6. A rolling 30-day standard deviation of revenue suddenly spikes. What could cause this, and how would you investigate?

---

### Exercises

**Exercise 22.1 — Timezone Pipeline**

Create a dataset of 500 transactions with naive timestamps and a "source_region" column containing values from US/Eastern, US/Pacific, UK, and Japan. Build and apply `align_to_utc()` with appropriate timezone mappings. Verify that:
1. All resulting timestamps are UTC-aware
2. The count of NaT values (DST issues) is documented
3. A sample of 5 rows shows the correct UTC offset for each region

**Exercise 22.2 — SLA Compliance Report**

Using the `support_tickets` dataset from section 22.3, build a comprehensive SLA compliance report that:
1. Computes business days to resolution for each ticket
2. Computes SLA compliance (met / missed) for each priority tier
3. Identifies the week with the worst SLA compliance
4. Plots compliance rates over time as a line chart

**Exercise 22.3 — Resample and Compare**

Using the daily revenue series from section 22.4:
1. Resample to weekly, monthly, and quarterly frequencies
2. For each frequency, compute: total, mean, and rolling 3-period moving average
3. Plot all three frequencies on separate panels with moving averages overlaid
4. Write a Markdown paragraph explaining what each frequency reveals that the others do not

**Exercise 22.4 — Window Feature Engineering**

Using the daily revenue series, create all of the following temporal features:
1. 7-day, 14-day, and 30-day rolling means
2. 30-day rolling standard deviation (volatility)
3. 7-day and 30-day lag values
4. Week-over-week and month-over-month percentage change
5. Cumulative total and cumulative mean

Produce a visualization panel with 4 subplots showing: the raw series, the rolling means, the volatility, and the lag-based changes.

**Exercise 22.5 — Complete Temporal Feature Matrix**

Apply `build_customer_temporal_features()` to the events dataset from section 22.6. Then:
1. Add rolling 7-day and 30-day revenue features per customer (requires groupby + rolling)
2. Add a "days since last purchase" feature
3. Add cyclical encoding for preferred day of week
4. Produce a column manifest for the complete feature matrix

---

### Challenge Problem

**Exercise 22.6 — Time-Series Cross-Validation Split**

When building models on time-series data, random train/test splits are invalid — they allow the model to "see the future" during training. Instead, use **time-series cross-validation**, where each fold trains on all data before a cutoff and tests on the next period.

Write a function `time_series_cv_splits(df, date_col, n_folds=5, test_size_days=30)` that:

1. Sorts the DataFrame by `date_col`
2. Creates `n_folds` splits where:
   - Each training set contains all data before the split date
   - Each test set contains the next `test_size_days` of data after the split date
   - Split dates are evenly spaced across the date range
3. Yields `(train_df, test_df, split_date)` tuples
4. Prints a summary table showing each fold's train size, test size, and date range

Apply your function to the events dataset, and for each fold, compute the mean daily revenue in the training set vs. the test set. Plot these comparisons to visualize how the "future" test set differs from the training window.

*Time-series cross-validation is the correct evaluation framework for all models that will be deployed to predict future events. It appears directly in Section 5 when evaluating time-sensitive models, and it is the standard used in production ML systems for forecasting and customer behavior models.*

---

> **Looking Ahead:** Chapter 23 addresses the most common real-world data delivery format — Excel — and the most common real-world data integration challenge: combining data from multiple source systems that were not designed to work together. Every analyst who works in a corporate environment has encountered a 12-sheet Excel workbook where each sheet has a slightly different column structure. Chapter 23 gives you the tools to handle it systematically.

---

*Chapter 22 of 26 — Section 4: Data Wrangling Deep Dive*
*Next: Chapter 23 — Working with Excel and Multi-Source Data*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-4)**</sub>

---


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



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-4)**</sub>

---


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



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-4)**</sub>

---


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



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-4)**</sub>

---


*[← Back to Index](README.md)*
