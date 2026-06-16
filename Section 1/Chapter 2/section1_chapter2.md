# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 1: Python for Data Analysts

## Chapter 2: Python Basics — Data Types and Variables

### Learning Objectives

By the end of this chapter, you will be able to:

1. Create and name variables following Python conventions
2. Distinguish between Python's core numeric types and apply appropriate arithmetic operations
3. Work with string data using methods for cleaning and formatting text
4. Use f-strings to produce formatted, readable output
5. Write boolean expressions using comparison and logical operators
6. Convert values between data types using Python's built-in conversion functions
7. Use the `type()` function to inspect and troubleshoot data type issues
8. Connect each data type to the kinds of values you encounter in real analytical datasets

---

### Introduction

In Chapter 1, you ran a Python script that computed sales statistics from a list of numbers. You saw `sum()`, `max()`, `min()`, and string formatting in action. But you were using those tools before you understood what they were built on.

This chapter goes back to the foundations. Every piece of data Python works with has a **type** — a classification that determines what it is, what operations can be performed on it, and how Python stores it in memory. Understanding types is not an abstract exercise. It is the single most practical skill for avoiding — and diagnosing — errors in real analytical work.

When Pandas tells you it cannot perform an operation on a column, the problem is almost always a type mismatch. When scikit-learn refuses to fit a model, it is usually because a column contains the wrong kind of value. The fluency you build here will pay dividends every time you touch a dataset.

We will cover four core types in this chapter: **integers**, **floats**, **strings**, and **booleans**. Then we will look at how to convert between them. Along the way, every example will be grounded in the kinds of data analysts actually work with: prices, categories, flags, identifiers, and rates.

---

### 2.1 Variables and Assignment

#### What Is a Variable?

A variable is a name that refers to a value stored in memory. When you write:

```python
annual_revenue = 842500
```

Python stores the number `842500` in memory and attaches the label `annual_revenue` to it. From that point forward, anywhere you use `annual_revenue` in your code, Python substitutes the value it refers to.

Think of it as the data analyst equivalent of a named cell in a spreadsheet. In Excel, you might name cell B2 `Annual_Revenue` and reference it in formulas. Python variables work on the same principle, but they are far more flexible — a variable can hold not just a number but any kind of value Python understands, and it can be used in any kind of expression.

#### The Assignment Operator

The `=` sign in Python is the **assignment operator**. It does not mean "these two things are equal." It means "store the value on the right under the name on the left." This is an important distinction, especially if you have a mathematics background.

```python
# This stores the value 10 in a variable called x
x = 10

# This stores the result of 10 + 5 (which is 15) in a variable called x
# The old value (10) is discarded
x = 10 + 5

# This is NOT valid Python — you cannot assign to an expression
# 10 + 5 = x    <-- this would produce a SyntaxError
```

To test whether two things are equal in Python, we use `==` (two equals signs). We will cover that in section 2.4.

#### Naming Variables

Python variable names must follow a small set of rules:

- They can contain letters, numbers, and underscores (`_`)
- They cannot start with a number
- They are case-sensitive (`Revenue` and `revenue` are two different variables)
- They cannot be Python reserved words (like `for`, `if`, `True`, `return`)

Beyond the rules, there are strong conventions in the Python data science community:

**Use `snake_case`.** All lowercase letters, with words separated by underscores. This is the standard for variable names in Python.

```python
# Good — snake_case, descriptive
monthly_sales = 53100
customer_count = 4287
profit_margin = 0.214

# Avoid — camelCase (common in other languages, not Python convention)
monthlySales = 53100

# Avoid — too short to be meaningful
x = 53100
m = 4287
```

**Be descriptive.** A variable name should tell you what the value represents without requiring you to look at where it was assigned. `revenue_q3` is better than `r`. `is_active_customer` is better than `flag`.

**Be consistent.** If you use `total_sales` in one notebook, do not switch to `salesTotal` in the next. Consistency reduces cognitive load, especially when you return to old code weeks later.

#### Variables as Column Analogies

Here is a mental model worth holding onto as we build toward Pandas: a variable holding a single value is analogous to one cell in a spreadsheet column. The variable name corresponds to the column header, and the value corresponds to the cell contents.

```python
# One row of a customer record, stored as individual variables
customer_id   = 10482
customer_name = "Sandra Okonkwo"
region        = "East"
total_spend   = 14320.75
is_active     = True
```

In Chapter 3, we will group these values into a single structure. In Section 3, we will load thousands of rows like this into a Pandas DataFrame. But the individual variable is where it all starts.

---

### 2.2 Numeric Types: Integers and Floats

Python has two primary numeric types: **integers** (`int`) and **floating-point numbers** (`float`). Understanding the difference matters more in data analysis than it might initially seem.

#### Integers

An integer is a whole number with no decimal component — positive, negative, or zero.

```python
customer_count   = 4287
days_since_login = 14
year             = 2024
rank             = -3       # negative integers are valid
```

In data analysis, integers typically represent counts, identifiers, ranks, or discrete categorical codes. They are exact — there is no ambiguity about what `4287` means.

#### Floats

A float is a number with a decimal point. It represents real-valued quantities that can take fractional values.

```python
revenue       = 142875.50
profit_margin = 0.214
temperature   = -3.7
tax_rate      = 0.13
```

In data analysis, floats represent measurements, rates, proportions, currency amounts, and most computed statistics. Any division in Python that produces a fractional result returns a float, even if both inputs are integers.

```python
# Integer division that produces a float result
total_sales = 637000
num_months  = 12
monthly_avg = total_sales / num_months

print(monthly_avg)       # 53083.333333333336
print(type(monthly_avg)) # <class 'float'>
```

#### When the Difference Matters

The `int` vs. `float` distinction becomes important in several practical situations:

**Counting vs. measuring.** If you are counting customers, the answer must be an integer — you cannot have 4287.3 customers. If you are measuring revenue per customer, a float is appropriate.

**Division.** In Python 3, dividing two integers always produces a float:

```python
print(10 / 2)   # 5.0  — float, even though the result is whole
print(10 // 2)  # 5    — integer (floor division, explained below)
```

**Storage and display.** An integer column in a Pandas DataFrame takes up less memory than a float column. When you load data with missing values, Pandas often converts integer columns to floats automatically (because `NaN`, the missing value marker, is a float concept). You will encounter this in Section 2 and need to know why it happens.

#### Arithmetic Operators

Python supports all standard arithmetic operations, plus a few that are especially useful for data work:

| Operator | Operation | Example | Result |
|---|---|---|---|
| `+` | Addition | `1200 + 350` | `1550` |
| `-` | Subtraction | `5000 - 1200` | `3800` |
| `*` | Multiplication | `450 * 12` | `5400` |
| `/` | Division (always float) | `1000 / 4` | `250.0` |
| `//` | Floor division (integer result) | `1000 // 3` | `333` |
| `%` | Modulo (remainder) | `1000 % 3` | `1` |
| `**` | Exponentiation | `2 ** 10` | `1024` |

The three that are least intuitive for newcomers are `//`, `%`, and `**`.

**Floor division (`//`)** divides and returns only the whole-number part, discarding the remainder. It is useful when you need to assign items to groups or bins.

```python
# How many complete weeks are in 100 days?
days = 100
complete_weeks = days // 7
remaining_days = days % 7

print(f"{complete_weeks} complete weeks, {remaining_days} days remaining")
# 14 complete weeks, 2 days remaining
```

**Modulo (`%`)** returns the remainder after division. In data work it is useful for checking divisibility, cycling through values, or grouping records by position.

```python
# Is this year a leap year? (divisible by 4)
year = 2024
if year % 4 == 0:
    print(f"{year} is a leap year")
```

**Exponentiation (`**`)** raises a number to a power. This comes up in financial calculations (compound interest), statistical formulas (variance involves squaring), and normalization.

```python
# Compound interest: P * (1 + r) ** n
principal    = 10000
annual_rate  = 0.06
years        = 5
future_value = principal * (1 + annual_rate) ** years

print(f"Future value: ${future_value:,.2f}")
# Future value: $13,382.26
```

#### Data Analysis Examples with Numeric Types

Here are three calculations that appear constantly in analytical work:

```python
# --- Percentage change ---
sales_last_year    = 480000
sales_this_year    = 523600
pct_change = ((sales_this_year - sales_last_year) / sales_last_year) * 100

print(f"Year-over-year change: {pct_change:.1f}%")
# Year-over-year change: 9.1%

# --- Revenue per unit ---
total_revenue = 248500
units_sold    = 1420
revenue_per_unit = total_revenue / units_sold

print(f"Revenue per unit: ${revenue_per_unit:.2f}")
# Revenue per unit: $175.00

# --- Profit margin ---
revenue = 523600
cost    = 341200
profit_margin = ((revenue - cost) / revenue) * 100

print(f"Profit margin: {profit_margin:.1f}%")
# Profit margin: 34.8%
```

#### A Note on Floating-Point Precision

One quirk of floating-point arithmetic is worth knowing early: floats are stored in binary, which means some decimal values cannot be represented exactly. This produces small rounding surprises:

```python
print(0.1 + 0.2)
# 0.30000000000000004
```

This is not a Python bug — it is a property of how computers store decimal numbers in binary format, and it affects every programming language. For most analytical purposes it is inconsequential, but it explains why you should never use `==` to compare two floats directly, and why financial systems often use integer arithmetic (cents instead of dollars) or Python's `decimal` module for precision-critical calculations.

For the analytical work in this book, rounding with Python's built-in `round()` function handles this gracefully:

```python
result = 0.1 + 0.2
print(round(result, 2))   # 0.3
```

---

### 2.3 Strings

In data analysis, not all data is numeric. Product names, customer identifiers, city names, status codes, and free-text responses are all stored as **strings** — Python's data type for text.

#### Defining Strings

A string is created by enclosing text in either single quotes (`'`) or double quotes (`"`). Python treats them identically, but choose one and be consistent within a project.

```python
customer_name = "Sandra Okonkwo"
region        = 'East'
product_code  = "SKU-4821"
status        = 'Active'
```

A string can contain any character: letters, numbers, spaces, punctuation, even special characters. The quotes tell Python where the string starts and ends, not what can go inside it.

```python
# A string that contains numbers — still a string, not a numeric type
postal_code  = "B3H 1A7"
phone_number = "902-555-0147"
```

This is a critically important point: `"42"` and `42` are not the same thing in Python. The first is a string; the second is an integer. They look similar but behave completely differently.

```python
print("42" + "8")    # "428"  — string concatenation joins the text
print(42 + 8)        # 50     — numeric addition
```

#### String Methods

Python strings come with a rich set of built-in methods — functions that are attached to string values and perform common text operations. These are indispensable for data cleaning.

You call a method by writing the variable name, a dot, the method name, and parentheses:

```python
city = "  new york  "

print(city.strip())    # "new york"     — removes leading/trailing whitespace
print(city.upper())    # "  NEW YORK  " — converts to uppercase
print(city.lower())    # "  new york  " — converts to lowercase
```

Notice that these methods do not modify the original variable — they return a new string. To keep the result, assign it back to the variable or to a new one:

```python
city = "  new york  "
city_clean = city.strip().lower()    # chain methods: strip first, then lowercase
print(city_clean)    # "new york"
```

Chaining methods — calling one immediately after another — is a common and readable Python pattern.

Here are the string methods you will use most frequently in data cleaning work:

**`.strip()`, `.lstrip()`, `.rstrip()`** — Remove whitespace (or specific characters) from both ends, the left end only, or the right end only. Whitespace is an extremely common source of data quality problems.

```python
entry = "   Active   "
print(entry.strip())    # "Active"
```

**`.upper()` and `.lower()`** — Convert to all uppercase or all lowercase. Essential for case-insensitive comparisons and standardizing categorical values.

```python
# Standardize inconsistent region entries
region1 = "EAST"
region2 = "East"
region3 = "east"

# All three become equal after .lower()
print(region1.lower() == region2.lower() == region3.lower())    # True
```

**`.replace(old, new)`** — Replace all occurrences of one substring with another.

```python
raw_revenue = "$48,250.00"
# Remove dollar sign and commas before converting to float
clean_revenue = raw_revenue.replace("$", "").replace(",", "")
print(clean_revenue)    # "48250.00"
```

**`.split(separator)`** — Split a string into a list of substrings, dividing wherever the separator appears.

```python
full_name = "Sandra Okonkwo"
parts = full_name.split(" ")
print(parts)          # ["Sandra", "Okonkwo"]
print(parts[0])       # "Sandra"
print(parts[1])       # "Okonkwo"
```

**`.startswith(prefix)` and `.endswith(suffix)`** — Return `True` if the string begins or ends with the given text. Useful for filtering records by code patterns.

```python
product_code = "SKU-4821"
print(product_code.startswith("SKU"))    # True
print(product_code.endswith("4821"))     # True
```

**`.strip()` + `.replace()` in a real cleaning scenario:**

```python
# Messy city names from a data entry form
raw_cities = ["  toronto ", "VANCOUVER", "montreal  ", " Calgary"]

# Standardize each entry
clean_cities = []
for city in raw_cities:
    clean_cities.append(city.strip().title())

print(clean_cities)
# ['Toronto', 'Vancouver', 'Montreal', 'Calgary']
```

The `.title()` method (not listed above, but worth knowing) converts a string to title case — the first letter of each word capitalized, the rest lowercase.

#### F-Strings: Formatted Output

When you want to embed variable values inside a piece of text — for a report, a print statement, or a label — Python's **f-strings** are the modern, preferred approach.

An f-string is a string that starts with the letter `f` before the opening quote. Inside the string, you can place variable names (or any Python expression) inside curly braces `{}`, and Python will substitute their values when the string is evaluated.

```python
customer_name = "Sandra Okonkwo"
total_spend   = 14320.75
region        = "East"

print(f"Customer: {customer_name}")
print(f"Region: {region}")
print(f"Total Spend: ${total_spend}")
# Customer: Sandra Okonkwo
# Region: East
# Total Spend: $14320.75
```

F-strings also support **format specifications** inside the curly braces, using a colon followed by a format code. These give you precise control over how numbers are displayed:

| Format code | Meaning | Example | Output |
|---|---|---|---|
| `.2f` | Float with 2 decimal places | `f"{3.14159:.2f}"` | `3.14` |
| `,.2f` | Float with commas and 2 decimal places | `f"{14320.75:,.2f}"` | `14,320.75` |
| `.1%` | Percentage with 1 decimal place | `f"{0.214:.1%}"` | `21.4%` |
| `d` | Integer | `f"{4287:d}"` | `4287` |
| `,d` | Integer with comma separator | `f"{4287:,d}"` | `4,287` |
| `>10` | Right-align in a field of width 10 | `f"{'East':>10}"` | `      East` |

```python
revenue       = 523600
profit_margin = 0.348
customers     = 4287

print(f"Revenue:       ${revenue:>12,.2f}")
print(f"Profit Margin: {profit_margin:>11.1%}")
print(f"Customers:     {customers:>12,d}")
# Revenue:       $   523,600.00
# Profit Margin:        34.8%
# Customers:          4,287
```

The right-alignment and consistent width create output that reads like a formatted report — a small habit that makes your notebooks significantly more professional.

---

### 2.4 Booleans and Comparisons

A **boolean** is a value that is either `True` or `False`. It is Python's way of representing a binary condition — yes or no, on or off, meets the condition or does not.

Booleans seem simple, but they are the foundation of all conditional logic in Python and a critical concept for data filtering. Every time you filter rows in a dataset — "show me only customers in the East region" or "flag transactions over $10,000" — you are working with boolean logic.

#### Boolean Values

```python
is_active     = True
has_churned   = False
above_target  = True
```

Note that `True` and `False` are capitalized in Python. `true` and `false` are not boolean values — they would be interpreted as variable names and would raise a `NameError` if not defined.

#### Comparison Operators

Comparison operators evaluate a condition and return `True` or `False`:

| Operator | Meaning | Example | Result |
|---|---|---|---|
| `==` | Equal to | `5 == 5` | `True` |
| `!=` | Not equal to | `5 != 3` | `True` |
| `<` | Less than | `3 < 5` | `True` |
| `>` | Greater than | `5 > 3` | `True` |
| `<=` | Less than or equal to | `5 <= 5` | `True` |
| `>=` | Greater than or equal to | `3 >= 5` | `False` |

```python
sales         = 14320.75
target        = 12000.00
region        = "East"

print(sales > target)          # True
print(sales == target)         # False
print(region == "East")        # True
print(region == "east")        # False  — comparisons are case-sensitive
```

That last line is a common source of bugs in data work. Two strings are only equal if they match exactly, including case, whitespace, and punctuation. This is why cleaning string data before comparing it matters so much.

#### Logical Operators

Logical operators combine multiple boolean expressions into a single result:

**`and`** — Returns `True` only if both conditions are `True`

```python
sales  = 14320.75
region = "East"

# Flag customers in the East region with sales above $10,000
is_high_value_east = (sales > 10000) and (region == "East")
print(is_high_value_east)    # True
```

**`or`** — Returns `True` if at least one condition is `True`

```python
region = "West"

# Flag customers in either the East or West region
is_coastal = (region == "East") or (region == "West")
print(is_coastal)    # True
```

**`not`** — Inverts a boolean value

```python
is_active = True
print(not is_active)    # False

has_churned = False
print(not has_churned)  # True
```

#### Combining Conditions in Practice

In real data work, you will often need to combine several conditions at once. Use parentheses to make the logic clear — Python follows standard operator precedence, but parentheses remove ambiguity and make the intent explicit.

```python
sales       = 14320.75
region      = "East"
is_active   = True
days_overdue = 0

# A customer is "high priority" if:
# - They are active
# - Their sales exceed $10,000
# - They are in East or West region
# - They have no overdue payments

is_high_priority = (
    is_active and
    (sales > 10000) and
    (region == "East" or region == "West") and
    (days_overdue == 0)
)

print(is_high_priority)    # True
```

Breaking a long boolean expression across multiple lines (with the parentheses holding it together) is good style — it is far more readable than cramming everything onto one line.

#### Booleans as Numbers

One useful property of Python booleans: `True` evaluates to `1` and `False` evaluates to `0` in numeric contexts. This means you can sum a list of boolean values to count how many are `True`:

```python
# Sales for six months
monthly_sales = [48200, 9800, 52100, 11400, 8750, 63000]
target        = 10000

# Which months hit the target?
hit_target = [sale >= target for sale in monthly_sales]
print(hit_target)       # [True, False, True, True, False, True]
print(sum(hit_target))  # 4  — four months hit the target
```

This pattern — using a boolean list to count how many records meet a condition — appears constantly in Pandas, where the entire filtering system is built on boolean arrays.

---

### 2.5 Type Conversion

Now that you understand Python's core types, you need to know how to convert between them. Type conversion — sometimes called **casting** — is one of the most common operations in data cleaning pipelines.

#### The Built-In Conversion Functions

Python provides four conversion functions that correspond to the four types we have covered:

| Function | Converts to | Example | Result |
|---|---|---|---|
| `int()` | Integer | `int(3.9)` | `3` |
| `float()` | Float | `float(42)` | `42.0` |
| `str()` | String | `str(14320.75)` | `"14320.75"` |
| `bool()` | Boolean | `bool(0)` | `False` |

#### Inspecting Types with `type()`

Before converting, you often need to know what type a value already is. The `type()` function returns this information:

```python
revenue      = 523600
margin       = 0.348
customer     = "Sandra Okonkwo"
is_active    = True

print(type(revenue))     # <class 'int'>
print(type(margin))      # <class 'float'>
print(type(customer))    # <class 'str'>
print(type(is_active))   # <class 'bool'>
```

In a Jupyter Notebook, you can also simply evaluate `type(variable)` in a cell and see the result displayed below it.

#### Converting Strings to Numbers

This is the most common real-world conversion scenario. Data loaded from CSV files, web forms, or databases often arrives as strings — even if the values look like numbers.

```python
# These look like numbers but are strings — loaded from a CSV
revenue_str   = "523600"
margin_str    = "0.348"
formatted_str = "14,320.75"

# Convert to numeric types
revenue_int  = int(revenue_str)           # 523600
margin_float = float(margin_str)          # 0.348

# Formatted strings need cleaning before conversion
clean_str    = formatted_str.replace(",", "")
revenue_float = float(clean_str)          # 14320.75

print(type(revenue_int))   # <class 'int'>
print(type(margin_float))  # <class 'float'>
```

#### Converting Numbers to Strings

Sometimes you need to convert a number to a string — for concatenation, for building labels, or for writing to a text file.

```python
year     = 2024
quarter  = 3
label    = "Q" + str(quarter) + "_" + str(year)
print(label)    # "Q3_2024"
```

Note that you cannot concatenate a string and a number directly:

```python
# This will raise a TypeError
label = "Q" + 3    # TypeError: can only concatenate str (not "int") to str

# This works
label = "Q" + str(3)    # "Q3"
```

#### The bool() Conversion: Truthy and Falsy Values

Python has a concept of **truthiness**: every value in Python can be evaluated in a boolean context, not just explicit `True` and `False` values.

The following values evaluate to `False` (they are "falsy"):

- `0` and `0.0`
- `""` (an empty string)
- `None` (Python's null value, covered later)
- Empty collections like `[]` and `{}`

Everything else evaluates to `True` (it is "truthy"). This is useful when checking whether a variable has a meaningful value:

```python
customer_name = ""
revenue       = 0
status        = "Active"

print(bool(customer_name))    # False — empty string
print(bool(revenue))          # False — zero
print(bool(status))           # True  — non-empty string
```

In data pipelines, this is often used to check for missing or empty values before processing them.

#### Type Mismatches: The Source of Most Beginner Errors

The most common error message you will see in data work — from both raw Python and Pandas — is a `TypeError` or a `ValueError` caused by a type mismatch. Understanding what these mean and why they happen will save you significant debugging time.

```python
# TypeError: wrong type for an operation
revenue_str = "523600"
bonus       = revenue_str * 0.10    # TypeError: can't multiply str by float

# Fix: convert first
revenue_int = int(revenue_str)
bonus       = revenue_int * 0.10    # Works: 52360.0

# ValueError: right type, but value cannot be converted
bad_input = "48,250"
value     = float(bad_input)   # ValueError: could not convert string to float
                               # The comma is the problem

# Fix: clean before converting
clean_input = bad_input.replace(",", "")
value       = float(clean_input)    # Works: 48250.0
```

When you see a `TypeError`, your first question should be: "What types are actually involved here, and do they match what this operation expects?" The `type()` function is your primary diagnostic tool.

#### A Complete Data-Cleaning Example

Here is a scenario that ties together everything in this chapter: a set of values read from a messy data source, each needing inspection and cleaning before analysis.

```python
# Raw values as they might arrive from a CSV or web form
raw_id       = "10482"
raw_name     = "  sandra okonkwo  "
raw_spend    = "$14,320.75"
raw_active   = "True"
raw_region   = "EAST"

# Clean and convert each value
customer_id   = int(raw_id)
customer_name = raw_name.strip().title()
total_spend   = float(raw_spend.replace("$", "").replace(",", ""))
is_active     = raw_active == "True"      # Boolean comparison, not conversion
region        = raw_region.strip().title()

# Verify types
print(type(customer_id))    # <class 'int'>
print(type(total_spend))    # <class 'float'>
print(type(is_active))      # <class 'bool'>
print(type(region))         # <class 'str'>

# Formatted output
print(f"\nCustomer Record")
print(f"{'='*30}")
print(f"ID:     {customer_id}")
print(f"Name:   {customer_name}")
print(f"Spend:  ${total_spend:,.2f}")
print(f"Active: {is_active}")
print(f"Region: {region}")
```

Output:
```
Customer Record
==============================
ID:     10482
Name:   Sandra Okonkwo
Spend:  $14,320.75
Active: True
Region: East
```

Notice the line `is_active = raw_active == "True"`. Rather than using `bool()` to convert the string (which would return `True` for any non-empty string, including `"False"`), we compare the string to `"True"`. This returns the correct boolean value based on the content of the string — a more reliable pattern when your data source stores booleans as text.

---

### Chapter Summary

In this chapter, you have built a precise understanding of Python's four core data types and how to work with each one:

- **Integers and floats** represent numeric data. Division always produces a float; floor division (`//`) and modulo (`%`) work with whole numbers. Floating-point precision has limits, but `round()` handles most practical cases.
- **Strings** hold text data. Methods like `.strip()`, `.lower()`, `.replace()`, and `.split()` are essential cleaning tools. F-strings provide clean, readable formatted output.
- **Booleans** represent `True` or `False`. Comparison operators produce booleans; logical operators (`and`, `or`, `not`) combine them. Truthiness allows any value to be evaluated in a boolean context.
- **Type conversion** functions (`int()`, `float()`, `str()`, `bool()`) let you move values between types. The `type()` function tells you what you are working with. Type mismatches are the source of most common errors in data pipelines.

These fundamentals underpin everything you will do in this book. When Pandas raises a `TypeError` on a column operation in Section 3, you will know exactly what it means. When scikit-learn requires numeric input in Section 5, you will understand why and know how to fix it.

---

### Key Terms

**Integer (`int`)** — A whole number with no decimal component. Used for counts, identifiers, and discrete values.

**Float (`float`)** — A number with a decimal point. Used for measurements, rates, proportions, and most computed statistics.

**String (`str`)** — A sequence of characters representing text. Defined with single or double quotes.

**Boolean (`bool`)** — A value that is either `True` or `False`. The foundation of all conditional logic and data filtering.

**Assignment operator (`=`)** — Stores a value under a variable name. Distinct from the equality test operator `==`.

**String method** — A function attached to a string value, called with dot notation (e.g., `.strip()`, `.lower()`).

**F-string** — A formatted string literal that allows variable values and expressions to be embedded directly in text using `{}` syntax.

**Type conversion (casting)** — Converting a value from one data type to another using functions like `int()`, `float()`, `str()`, or `bool()`.

**Truthiness** — The property by which any Python value can be evaluated as `True` or `False` in a boolean context.

**TypeError** — An error raised when an operation is applied to a value of the wrong type.

**ValueError** — An error raised when a value has the right type but an inappropriate value for the requested operation (e.g., converting `"48,250"` directly to a float).

---

### Review Questions

1. What is the difference between the `=` operator and the `==` operator in Python? Why does confusing them cause problems?
2. When you divide two integers in Python 3, what type is always returned? How do you perform division that returns only the whole-number portion of the result?
3. Explain why `"42"` and `42` are not interchangeable in Python. Give one example of an operation where this distinction would cause an error.
4. You have a string variable containing the value `"  VANCOUVER "`. Write a single chained expression that would produce `"Vancouver"`.
5. A colleague's code checks whether a status field is active using `bool(status)`. The field contains either `"Active"` or `"Inactive"`. Explain why this approach produces incorrect results and suggest a fix.
6. What is the difference between a `TypeError` and a `ValueError`? Give a realistic data scenario that would produce each one.

---

### Exercises

**Exercise 2.1 — Type Detective**

Open a new Jupyter Notebook. Without running the code first, predict the output and type for each of the following expressions. Then run them to verify:

```python
a = 10 / 4
b = 10 // 4
c = 10 % 3
d = "5" + "3"
e = int("5") + int("3")
f = bool("")
g = bool("False")
h = str(3.14)
```

Write your predictions as a Markdown cell above the code, then check each one.

**Exercise 2.2 — Financial Calculations**

Create a Jupyter Notebook that defines variables for the following values (use realistic made-up numbers):
- A starting salary
- An annual raise percentage
- Number of years

Then compute and print:
- Salary after each year, for five years (use five separate variables — we will automate this with loops in Chapter 4)
- Total earnings over the five-year period
- Percentage increase from year 1 to year 5

Format all dollar amounts with commas and two decimal places using f-strings.

**Exercise 2.3 — String Cleaning**

The following list contains messy city names as they might arrive from a data entry form. Write code that produces a clean version of each name (stripped, title-cased, and printed):

```python
raw_cities = [
    "  TORONTO ",
    "vancouver",
    "  Montréal",
    "CALGARY   ",
    " halifax  "
]
```

Print each raw name alongside its cleaned version, formatted so the columns line up neatly.

**Exercise 2.4 — Building a Customer Flag**

Define the following variables representing a single customer record:

```python
region       = "West"
annual_spend = 8750.00
is_active    = True
months_since_purchase = 14
```

Write boolean expressions (and print the results) that answer each of the following questions:

1. Is the customer in the East or West region?
2. Is the customer active AND has spent more than $10,000?
3. Is the customer either inactive OR has not purchased in over 12 months?
4. Is the customer a high-value prospect? (Active, spent between $5,000 and $15,000, and purchased within the last 18 months)

**Exercise 2.5 — Type Conversion Pipeline**

The following variables represent raw data as it might arrive from a CSV file — everything is a string:

```python
raw_id       = "20847"
raw_name     = "  JAMES THORNTON  "
raw_revenue  = "$9,450.00"
raw_margin   = "22.4%"
raw_active   = "False"
raw_region   = "north"
```

Write code to clean and convert each value to the appropriate type:
- `customer_id` → integer
- `customer_name` → properly cased string
- `revenue` → float (remove `$` and `,`)
- `profit_margin` → float as a decimal (remove `%`, divide by 100)
- `is_active` → boolean
- `region` → title-cased string

Print the final values with their types confirmed using `type()`.

---

### Challenge Problem

**Exercise 2.6 — Variance by Hand**

One of the statistical concepts you will use throughout this book is **variance** — a measure of how spread out a set of values is. The formula for population variance is:

$$\text{Variance} = \frac{\sum (x_i - \bar{x})^2}{n}$$

Where:
- $x_i$ is each individual value
- $\bar{x}$ is the mean of all values
- $n$ is the count of values

Using only the numeric and type concepts from this chapter (no libraries), compute the population variance for the following monthly sales figures:

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]
```

Steps:
1. Compute the mean
2. For each value, compute the squared difference from the mean (you will need to do this one value at a time — we will automate this in Chapter 4)
3. Sum the squared differences
4. Divide by the count of values

Print the mean and variance with appropriate formatting. In Section 2, you will compute this in one line using NumPy — but doing it by hand first builds the intuition that makes that one line meaningful.

---

> **Looking Ahead:** In Chapter 3, we move from individual values to collections — the Python structures that hold multiple values at once. Lists, tuples, dictionaries, and sets are the tools that bridge individual variables and the tabular data structures of Pandas. You already used a list in Chapter 1. In Chapter 3, you will understand it fully.

---

*Chapter 2 of 7 — Section 1: Python for Data Analysts*
*Next: Chapter 3 — Collections: Storing and Organizing Data*
