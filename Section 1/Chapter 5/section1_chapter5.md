# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 1: Python for Data Analysts

## Chapter 5: Functions — Writing Reusable Analytical Code

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain why functions are essential for analytical work and what problems they solve
2. Define functions using `def`, with parameters and return values
3. Distinguish between parameters and arguments, and between positional and keyword arguments
4. Set default parameter values to make functions flexible
5. Explain variable scope and write self-contained functions that do not depend on global state
6. Write clear, accurate docstrings that document a function's purpose, parameters, and return value
7. Write lambda functions for short, single-expression operations
8. Apply functions across data collections using `map()` and the patterns that lead to `df.apply()`

---

### Introduction

Across the last four chapters, you have written a substantial amount of Python code. You have cleaned strings, computed statistics, classified customers, filtered transactions, and built aggregation pipelines. And if you look back at that code, you will notice a pattern: the same kinds of operations appear repeatedly, written out in full each time.

A classification rule written once for a list of customers has to be rewritten when you need to classify a list of prospects. A cleaning routine applied to one column has to be copied and modified for the next column. A summary calculation from one month's data has to be duplicated for the next.

This is the copy-paste trap — one of the most common, most damaging habits in analytical work. It produces notebooks that are long, fragile, and inconsistent. When the business rule changes (and it always does), you have to find and update every copy. When you make an error, it propagates silently across every duplicate.

**Functions** are the solution. A function is a named, reusable block of code that accepts input, performs an operation, and optionally returns a result. Write it once, call it anywhere, update it in one place.

Beyond reusability, functions are the primary tool for making analytical code readable, testable, and shareable. A notebook full of named functions reads like a document. A notebook full of duplicated imperative code reads like a rough draft.

This chapter also sets up two critical patterns you will use throughout the rest of this book: `df.apply()` in Pandas — which applies a function to every row or column of a DataFrame — and custom transformers in scikit-learn, which are functions packaged for use in machine learning pipelines. The habits you build here pay dividends in every chapter that follows.

---

### 5.1 Why Functions Matter for Analysts

#### The Copy-Paste Problem

Consider this scenario: you have been asked to classify customers into tiers — Platinum, Gold, Silver, or Bronze — based on their annual spend. In Chapter 4 you wrote the classification logic as a block of `if`/`elif`/`else` statements inside a loop. Now your manager asks you to apply the same classification to a second dataset: prospective customers being evaluated for a new loyalty programme.

Without functions, you copy the classification block into a new cell and adapt it slightly. Then a third dataset arrives. Then the tier thresholds change. Now you have three copies of the classification logic, possibly with subtle differences, and no easy way to ensure they stay consistent.

With a function, you write the logic once:

```python
def classify_customer(annual_spend):
    if annual_spend >= 20000:
        return "Platinum"
    elif annual_spend >= 10000:
        return "Gold"
    elif annual_spend >= 5000:
        return "Silver"
    else:
        return "Bronze"
```

And call it wherever it is needed:

```python
tier_existing   = classify_customer(14320)     # "Gold"
tier_prospect   = classify_customer(4800)      # "Silver"
tier_reactivated = classify_customer(22100)    # "Platinum"
```

When the thresholds change, you update one function. Every call site is automatically updated.

#### Functions as Custom Excel Formulas

If you have used Excel, you have used functions — `SUM()`, `AVERAGE()`, `VLOOKUP()`, `IF()`. Python functions work on exactly the same principle: you give the function some inputs, it performs a calculation, and it gives you back a result.

The difference is that in Python, you are not limited to the functions Microsoft built. You define your own. A Python function is a custom formula you write once and reuse across your entire analytical workflow.

#### Define Once, Test Once, Trust Everywhere

There is a subtler benefit to functions that becomes apparent in professional settings: **testability**. When your logic lives in a function, you can test it in isolation by calling it with known inputs and checking the output. A function that returns the right answer for ten hand-checked test cases is a function you can trust when it processes ten thousand rows.

Code that lives inline in a loop or a notebook cell is much harder to test systematically. Functions make your analysis verifiable.

---

### 5.2 Defining and Calling Functions

#### The `def` Statement

A function is defined with the `def` keyword, followed by the function name, a parenthesized list of parameters, and a colon. The function body is indented below the header:

```python
def function_name(parameter1, parameter2):
    # Function body — the code that runs when the function is called
    result = parameter1 + parameter2
    return result
```

The components:

- **`def`** — the keyword that signals a function definition
- **`function_name`** — follows the same `snake_case` naming conventions as variables
- **`parameter1, parameter2`** — the inputs the function expects (zero or more)
- **`return`** — sends a value back to the caller and ends the function

#### Parameters vs. Arguments

These two terms are often used interchangeably, but they mean different things:

- **Parameters** are the variable names listed in the function definition — they are placeholders
- **Arguments** are the actual values passed when the function is called

```python
def percentage_change(old_value, new_value):    # old_value, new_value are PARAMETERS
    change = (new_value - old_value) / old_value * 100
    return round(change, 2)

result = percentage_change(48000, 52300)        # 48000, 52300 are ARGUMENTS
print(result)    # 8.96
```

#### Return Values

The `return` statement does two things: it specifies what value the function sends back to the caller, and it immediately ends the function's execution. Code after a `return` statement in the same block will never run.

```python
def classify_revenue(revenue):
    if revenue >= 100000:
        return "Large"      # Function ends here if revenue >= 100000
    elif revenue >= 25000:
        return "Medium"     # Function ends here if 25000 <= revenue < 100000
    else:
        return "Small"      # Function ends here otherwise

print(classify_revenue(87000))    # "Medium"
print(classify_revenue(142000))   # "Large"
print(classify_revenue(8500))     # "Small"
```

A function can return any Python object — a number, a string, a list, a dictionary, a tuple of multiple values, or even another function. Returning a tuple is the cleanest way to return multiple values:

```python
def summary_stats(values):
    """Return the min, max, mean, and count of a numeric list."""
    n    = len(values)
    mean = sum(values) / n
    return min(values), max(values), round(mean, 2), n

monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

low, high, mean, count = summary_stats(monthly_sales)
print(f"Min: ${low:,.0f}  Max: ${high:,.0f}  Mean: ${mean:,.2f}  N: {count}")
# Min: $38,750  Max: $71,500  Mean: $53,004.17  N: 12
```

#### Functions Without Return Values

Not every function needs to return a value. A function that prints a formatted report, writes data to a file, or modifies a data structure in place may not return anything meaningful. In Python, a function that has no `return` statement (or a bare `return` with no value) implicitly returns `None`.

```python
def print_sales_report(month, sales, target):
    """Print a formatted single-month sales report line."""
    variance = sales - target
    pct      = sales / target * 100
    status   = "✓" if sales >= target else "✗"

    print(f"{status} {month:<5}  "
          f"Actual: ${sales:>8,.0f}  "
          f"Target: ${target:>8,.0f}  "
          f"Variance: ${variance:>+8,.0f}  "
          f"({pct:.1f}%)")

print_sales_report("Jan", 42300, 45000)
print_sales_report("Feb", 38750, 45000)
print_sales_report("Mar", 51200, 45000)
```

Output:
```
✗ Jan    Actual: $  42,300  Target: $  45,000  Variance: $  -2,700  (94.0%)
✗ Feb    Actual: $  38,750  Target: $  45,000  Variance: $  -6,250  (86.1%)
✓ Mar    Actual: $  51,200  Target: $  45,000  Variance: $  +6,200  (113.8%)
```

A common mistake is assigning the result of a void function to a variable, then trying to use it:

```python
result = print_sales_report("Jan", 42300, 45000)
print(result)    # None — there is nothing to assign
```

If a function's purpose is to produce a side effect (printing, writing a file), do not assign its return value. If a function's purpose is to compute a result, always use `return`.

#### Calling Functions on Collections

One of the most important patterns in data analysis is applying a function to every element of a list. You already know how to do this with a loop or a list comprehension:

```python
def classify_customer(annual_spend):
    if annual_spend >= 20000:
        return "Platinum"
    elif annual_spend >= 10000:
        return "Gold"
    elif annual_spend >= 5000:
        return "Silver"
    else:
        return "Bronze"

spend_values = [28400, 12100, 4500, 31200, 1800, 15600, 9200]

# List comprehension — the preferred Pythonic approach
tiers = [classify_customer(spend) for spend in spend_values]
print(tiers)
# ['Platinum', 'Gold', 'Silver', 'Platinum', 'Bronze', 'Gold', 'Silver']
```

Python also provides a built-in `map()` function that applies a function to every element of an iterable:

```python
tiers = list(map(classify_customer, spend_values))
print(tiers)
# ['Platinum', 'Gold', 'Silver', 'Platinum', 'Bronze', 'Gold', 'Silver']
```

`map()` returns a lazy iterator — wrapping it in `list()` forces evaluation and gives you a list. In most data analysis contexts, a list comprehension is cleaner and more readable than `map()`. However, knowing `map()` is important because it is the conceptual foundation of `df.apply()` in Pandas, which applies a function to every row or element of a DataFrame column:

```python
# Pandas equivalent — covered fully in Section 3
# df["tier"] = df["annual_spend"].apply(classify_customer)
```

When you write that line in Section 3, you will know exactly what it is doing: calling `classify_customer` on each value in the `annual_spend` column and collecting the results into a new column.

---

### 5.3 Default and Keyword Arguments

#### Default Parameter Values

Functions can specify default values for parameters. If the caller does not provide a value for that parameter, the default is used. This makes functions more flexible and reduces the amount of information callers need to supply for the common case.

```python
def percentage_change(old_value, new_value, decimals=2):
    """
    Compute the percentage change from old_value to new_value.

    Parameters
    ----------
    old_value : float
        The starting value.
    new_value : float
        The ending value.
    decimals : int, optional
        Number of decimal places to round to. Default is 2.

    Returns
    -------
    float
        Percentage change, rounded to `decimals` places.
    """
    change = (new_value - old_value) / old_value * 100
    return round(change, decimals)

# Using the default (2 decimal places)
print(percentage_change(48000, 52300))       # 8.96

# Overriding the default
print(percentage_change(48000, 52300, 0))    # 9.0
print(percentage_change(48000, 52300, 4))    # 8.9583
```

Default values must appear after non-default parameters in the function signature. Python will raise a `SyntaxError` if you try to define a required parameter after one with a default.

```python
# Valid — required parameters before default parameters
def calculate_tax(amount, rate, include_label=False):
    ...

# Invalid — SyntaxError
def calculate_tax(amount, include_label=False, rate):
    ...
```

#### Keyword Arguments

When calling a function, you can supply arguments by name rather than by position. These are called **keyword arguments**:

```python
def describe_transaction(transaction_id, amount, region, status="Complete"):
    print(f"[{transaction_id}] ${amount:,.2f} — {region} — {status}")

# Positional arguments — order matters
describe_transaction(1001, 4800.00, "East")

# Keyword arguments — order does not matter
describe_transaction(
    amount=4800.00,
    region="East",
    transaction_id=1001
)

# Mixed — positional first, then keyword
describe_transaction(1001, 4800.00, region="East", status="Pending")
```

All three calls above produce equivalent results. Using keyword arguments makes function calls self-documenting — the argument name tells you what the value represents, without having to look up the function definition.

Keyword arguments are especially valuable for functions with many parameters, where remembering the correct order is error-prone:

```python
def build_customer_profile(customer_id, name, region,
                            tier="Bronze", is_active=True,
                            account_manager=None):
    ...

# Without keyword args — is True the is_active or something else?
build_customer_profile(10482, "Sandra Okonkwo", "East", "Gold", True, "J. Kim")

# With keyword args — immediately clear
build_customer_profile(
    customer_id=10482,
    name="Sandra Okonkwo",
    region="East",
    tier="Gold",
    is_active=True,
    account_manager="J. Kim"
)
```

This clarity becomes critical when functions are shared across a team or revisited months after being written.

#### A Flexible Analytical Function

Here is a more complete example showing default and keyword arguments working together in a realistic data analysis context:

```python
def compute_growth_rate(values, annualize=False, periods_per_year=12, decimals=2):
    """
    Compute the total growth rate from the first to the last value in a series.

    Parameters
    ----------
    values : list of float
        An ordered sequence of values (e.g., monthly sales figures).
    annualize : bool, optional
        If True, annualize the total growth rate. Default is False.
    periods_per_year : int, optional
        Number of periods in a year. Used only if annualize=True. Default is 12.
    decimals : int, optional
        Rounding precision for the result. Default is 2.

    Returns
    -------
    float
        Growth rate as a percentage.
    """
    if len(values) < 2:
        return 0.0

    total_growth = (values[-1] - values[0]) / values[0] * 100

    if annualize:
        n_periods = len(values) - 1
        # Convert total growth to an annualized rate
        total_return = 1 + total_growth / 100
        annualized   = (total_return ** (periods_per_year / n_periods) - 1) * 100
        return round(annualized, decimals)

    return round(total_growth, decimals)

monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

print(compute_growth_rate(monthly_sales))
# 69.03  — total growth from Jan to Dec

print(compute_growth_rate(monthly_sales, annualize=True))
# 86.12  — annualized equivalent growth rate

print(compute_growth_rate(monthly_sales, annualize=True, decimals=1))
# 86.1
```

Notice how the keyword argument `annualize=True` reads like plain English inside the function call. A reader who has never seen this function can understand what the call is doing without consulting the documentation.

---

### 5.4 Scope: Local vs. Global Variables

**Scope** refers to where a variable is visible and accessible in your code. Understanding scope prevents a common class of bugs where a function appears to work correctly but is silently reading or modifying data it should not be touching.

#### Local Scope

Variables created inside a function exist only within that function. They are **local variables** — invisible to code outside the function, and destroyed when the function returns.

```python
def compute_tax(amount, rate=0.15):
    tax = amount * rate      # 'tax' is a local variable
    return tax

result = compute_tax(5000)
print(result)    # 750.0
print(tax)       # NameError: name 'tax' is not defined
                 # 'tax' does not exist outside the function
```

This is a feature, not a limitation. Local variables keep your functions self-contained. You can use the same variable name in different functions without any conflict, because each function has its own local namespace.

#### Global Scope

Variables defined at the top level of a module or notebook — outside any function — are **global variables**. They are accessible from anywhere in the notebook, including inside functions.

```python
TAX_RATE = 0.15    # Global variable — conventionally UPPER_CASE for constants

def compute_tax(amount):
    return amount * TAX_RATE    # Reads the global TAX_RATE

print(compute_tax(5000))    # 750.0
```

Reading a global variable from inside a function is acceptable and common for configuration constants (like tax rates, thresholds, or file paths that apply across your entire analysis). The convention of using `UPPER_CASE` names for global constants signals that they are meant to be read, not modified.

#### The Danger of Modifying Globals

**Modifying** a global variable from inside a function is where scope becomes dangerous. Python requires the `global` keyword to do this — a signal that it is unusual and should be done with caution:

```python
total_revenue = 0   # Global variable

def add_sale(amount):
    global total_revenue        # Explicitly declare intent to modify global
    total_revenue += amount     # Modifies the global variable

add_sale(4800)
add_sale(3200)
print(total_revenue)    # 8000
```

While this works, it creates a function that depends on and modifies external state — a function with a **side effect** on a global variable. This makes the function hard to test, hard to reason about, and prone to subtle bugs when the notebook is run out of order.

The better approach is to make the function self-contained: accept state as input, return modified state as output.

```python
# Better: no global modification, pure function
def add_sale(current_total, amount):
    return current_total + amount

total_revenue = 0
total_revenue = add_sale(total_revenue, 4800)
total_revenue = add_sale(total_revenue, 3200)
print(total_revenue)    # 8000
```

This version is testable: you can call `add_sale(1000, 500)` and verify the result is `1500` without setting up any global state first.

#### Mutable Objects and Scope

There is one important nuance: when you pass a **mutable object** (like a list or dictionary) to a function, the function receives a reference to the same object in memory — not a copy. Modifying the object inside the function modifies the original.

```python
def append_record(records, new_record):
    records.append(new_record)    # Modifies the original list

my_records = [{"id": 1, "amount": 4800}]
append_record(my_records, {"id": 2, "amount": 3200})

print(len(my_records))    # 2 — the original list was modified
```

This is sometimes intentional and sometimes a surprise. The rule of thumb: if a function should not modify its input, make an explicit copy inside the function using `.copy()` (for lists and dicts) or the `copy` module for deeply nested structures.

```python
def clean_records(records):
    """Return a cleaned copy — do not modify the original."""
    cleaned = records.copy()
    for record in cleaned:
        record["name"] = record["name"].strip().title()
    return cleaned
```

#### Best Practice: Keep Functions Self-Contained

The guiding principle for scope in analytical code is simple: **a function should receive everything it needs as parameters and return everything it produces as return values**. Functions that depend on global state or produce undocumented side effects are functions that will cause confusing bugs.

---

### 5.5 Docstrings and Code Documentation

A **docstring** is a string literal placed immediately after the `def` line of a function (or a class, or a module). It documents what the function does, what it expects as input, and what it returns. It is the first thing anyone reads when they encounter a function they did not write.

#### Writing a Docstring

Docstrings are enclosed in triple quotes `"""..."""`. A minimal docstring is a single sentence describing what the function does:

```python
def percentage_change(old_value, new_value):
    """Compute the percentage change from old_value to new_value."""
    return (new_value - old_value) / old_value * 100
```

For functions that are part of a shared codebase or an analytical pipeline others will use, a more complete docstring is appropriate. The most widely used format in data science is the **NumPy/SciPy docstring style**, which is what you will see throughout this book and in the documentation for NumPy, Pandas, and scikit-learn:

```python
def weighted_average(values, weights):
    """
    Compute the weighted average of a list of values.

    Each value is multiplied by its corresponding weight. The result is
    divided by the sum of all weights. This is useful when observations
    contribute unequally to a summary statistic — for example, averaging
    scores across test components with different point totals.

    Parameters
    ----------
    values : list of float
        The values to be averaged.
    weights : list of float
        The weight associated with each value. Must be the same length
        as `values`. Weights do not need to sum to 1.

    Returns
    -------
    float
        The weighted average of `values`.

    Raises
    ------
    ValueError
        If `values` and `weights` have different lengths, or if the
        sum of `weights` is zero.

    Examples
    --------
    >>> weighted_average([80, 90, 70], [0.3, 0.5, 0.2])
    82.0
    >>> weighted_average([100, 85, 92], [1, 2, 1])
    90.5
    """
    if len(values) != len(weights):
        raise ValueError(
            f"values and weights must have the same length "
            f"(got {len(values)} and {len(weights)})"
        )

    total_weight = sum(weights)
    if total_weight == 0:
        raise ValueError("Sum of weights cannot be zero.")

    weighted_sum = sum(v * w for v, w in zip(values, weights))
    return weighted_sum / total_weight

print(weighted_average([80, 90, 70], [0.3, 0.5, 0.2]))    # 82.0
print(weighted_average([100, 85, 92], [1, 2, 1]))          # 90.5
```

The docstring introduced here also previews two new tools:

- **`raise ValueError`** — a way to explicitly signal that the function received invalid input. Functions that validate their inputs and raise meaningful errors are dramatically easier to debug than functions that silently produce wrong answers.
- **`zip(values, weights)`** — a built-in function that pairs elements from two lists, yielding `(value, weight)` tuples on each iteration. We use it here to pair each value with its corresponding weight. `zip()` is a pattern that appears frequently in data science code.

#### Accessing Docstrings

In Jupyter Notebook, you can read a function's docstring by calling `help()` or by typing the function name followed by `?`:

```python
help(weighted_average)
# Prints the full docstring

weighted_average?
# In Jupyter, opens the docstring in a pop-up panel
```

This works for your own functions and for every library function in NumPy, Pandas, and scikit-learn. Getting into the habit of reading docstrings rather than immediately searching the internet is one of the most efficient skills you can develop.

#### Why Documentation Matters in Analysis Work

In a solo, one-off analysis, you might argue that documentation is unnecessary overhead. But almost no analysis stays solo and one-off:

- You will return to your own notebooks weeks or months later and not remember what a function does
- Colleagues will be asked to validate, extend, or rerun your work
- Automated pipelines will call your functions without a human present to interpret errors

A well-documented function is a gift to your future self and to everyone who works with your code. The NumPy docstring format is worth learning precisely because it is the format used by every major data science library — reading their documentation and writing your own in the same style creates a consistent, professional workflow.

---

### 5.6 Lambda Functions

A **lambda function** is a small, anonymous function defined in a single expression using the `lambda` keyword. It is not a replacement for a properly defined function — it is a convenience for situations where a full `def` block would be disproportionately verbose.

#### Lambda Syntax

```python
# A named function
def square(x):
    return x ** 2

# The equivalent lambda
square = lambda x: x ** 2

print(square(5))    # 25
```

The syntax is `lambda parameters: expression`. The expression is evaluated and returned automatically — there is no `return` keyword.

Lambdas can accept multiple parameters:

```python
percentage_change = lambda old, new: (new - old) / old * 100

print(percentage_change(48000, 52300))    # 8.958333...
```

#### When to Use Lambdas

Lambdas are best suited to situations where:

1. The function is simple — a single expression
2. The function is used only once, inline
3. Writing a full `def` block would interrupt the flow of the code

The most common use case in data analysis is providing a **sort key** to `sorted()`:

```python
customers = [
    {"name": "Sandra Okonkwo",  "spend": 14320.75, "region": "East"},
    {"name": "James Thornton",  "spend":  9450.00, "region": "West"},
    {"name": "Priya Mehta",     "spend": 22100.50, "region": "East"},
    {"name": "Carlos Reyes",    "spend":  6875.25, "region": "North"},
]

# Sort by spend, descending
by_spend = sorted(customers, key=lambda c: c["spend"], reverse=True)
for c in by_spend:
    print(f"{c['name']:<20} ${c['spend']:,.2f}")

# Sort by region, then by spend descending within each region
by_region_spend = sorted(customers,
                          key=lambda c: (c["region"], -c["spend"]))
```

The `key` parameter of `sorted()` accepts a function that takes one element and returns the value to sort by. A lambda is perfect here because the sort key logic is simple and used only in this one call.

#### Lambdas in Pandas

Lambdas appear constantly in Pandas, particularly with `.apply()` for inline column transformations:

```python
# Pandas — covered fully in Section 3
# df["tier"] = df["spend"].apply(lambda x: "High" if x >= 10000 else "Standard")
```

This is the pattern to hold onto: lambda functions let you write a transformation rule inline, at the point where it is applied, without defining a named function elsewhere. For simple rules, this keeps code compact and readable. For complex rules — anything requiring more than one expression, or that needs to be reused — a named function with a docstring is always preferable.

#### When NOT to Use Lambdas

Lambdas have real limitations:

- They are restricted to a single expression — no loops, no multiple statements, no `if`/`elif`/`else` chains (only the ternary form `a if condition else b`)
- They cannot have docstrings
- When assigned to a variable (like `square = lambda x: x ** 2`), they offer no advantage over a named function and are actually considered worse style by PEP 8

If you find yourself writing a complex lambda, that is the signal to replace it with a proper named function.

---

### Putting It All Together: A Function Library for Data Analysis

The best way to consolidate this chapter is to build a small library of reusable functions that encapsulate the analytical patterns from the previous chapters. This is the form your analytical work will increasingly take: not a linear notebook of one-off code, but a collection of well-named, well-documented functions called in sequence.

```python
# ============================================================
# analytics_utils.py — A small library of reusable functions
# ============================================================


def clean_string(value, case="title"):
    """
    Strip whitespace and standardize the case of a string value.

    Parameters
    ----------
    value : str
        The string to clean.
    case : str, optional
        Target case: 'title', 'upper', or 'lower'. Default is 'title'.

    Returns
    -------
    str
        The cleaned string.
    """
    value = str(value).strip()
    if case == "title":
        return value.title()
    elif case == "upper":
        return value.upper()
    elif case == "lower":
        return value.lower()
    return value


def parse_currency(value):
    """
    Convert a currency string like '$14,320.75' to a float.

    Parameters
    ----------
    value : str or float
        The value to parse. If already a float or int, returned as-is.

    Returns
    -------
    float
        Numeric value.
    """
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = str(value).replace("$", "").replace(",", "").strip()
    return float(cleaned)


def classify_customer(annual_spend, is_active=True, months_since_purchase=0):
    """
    Assign a customer tier based on spend, activity, and recency.

    Parameters
    ----------
    annual_spend : float
        Total spend over the past 12 months.
    is_active : bool, optional
        Whether the customer account is active. Default is True.
    months_since_purchase : int, optional
        Months since last purchase. Default is 0.

    Returns
    -------
    str
        One of: 'Platinum', 'Gold', 'Silver', 'Bronze', 'At Risk', 'Churned'.
    """
    if not is_active:
        return "Churned"
    if months_since_purchase > 12:
        return "At Risk"
    if annual_spend >= 20000:
        return "Platinum"
    elif annual_spend >= 10000:
        return "Gold"
    elif annual_spend >= 5000:
        return "Silver"
    else:
        return "Bronze"


def percentage_change(old_value, new_value, decimals=2):
    """
    Compute percentage change from old_value to new_value.

    Parameters
    ----------
    old_value : float
        Starting value. Must not be zero.
    new_value : float
        Ending value.
    decimals : int, optional
        Rounding precision. Default is 2.

    Returns
    -------
    float
        Percentage change.

    Raises
    ------
    ValueError
        If old_value is zero.
    """
    if old_value == 0:
        raise ValueError("old_value cannot be zero.")
    return round((new_value - old_value) / old_value * 100, decimals)


def summarize_list(values, label="Values", currency=False):
    """
    Print a formatted summary (count, min, max, mean) for a numeric list.

    Parameters
    ----------
    values : list of float
        The values to summarize.
    label : str, optional
        A descriptive label for the summary header. Default is 'Values'.
    currency : bool, optional
        If True, format values as dollars. Default is False.
    """
    if not values:
        print(f"{label}: (empty)")
        return

    n    = len(values)
    mean = sum(values) / n
    fmt  = ",.2f" if currency else ",.2f"
    prefix = "$" if currency else ""

    print(f"\n{label} Summary (n={n})")
    print("-" * 35)
    print(f"  Min:  {prefix}{min(values):{fmt}}")
    print(f"  Max:  {prefix}{max(values):{fmt}}")
    print(f"  Mean: {prefix}{mean:{fmt}}")
    print(f"  Sum:  {prefix}{sum(values):{fmt}}")


# ---- Using the library ----

raw_customers = [
    {"name": "  SANDRA OKONKWO ",  "spend": "$14,320.75", "active": True,  "months_ago": 2},
    {"name": "james thornton",     "spend": "9450",        "active": True,  "months_ago": 4},
    {"name": "  Priya Mehta  ",    "spend": "$22,100.50",  "active": True,  "months_ago": 15},
    {"name": "CARLOS REYES",       "spend": "$6,875.25",   "active": False, "months_ago": 8},
    {"name": "aisha nakamura",     "spend": "31200",       "active": True,  "months_ago": 1},
]

# Clean, enrich, and classify
processed = []
for raw in raw_customers:
    customer = {
        "name":   clean_string(raw["name"]),
        "spend":  parse_currency(raw["spend"]),
        "active": raw["active"],
        "tier":   classify_customer(
                      annual_spend=parse_currency(raw["spend"]),
                      is_active=raw["active"],
                      months_since_purchase=raw["months_ago"]
                  )
    }
    processed.append(customer)

# Print the processed records
print(f"\n{'Name':<22} {'Spend':>12} {'Active':>8} {'Tier':<12}")
print("-" * 58)
for c in processed:
    active_str = "Yes" if c["active"] else "No"
    print(f"{c['name']:<22} ${c['spend']:>10,.2f} {active_str:>8} {c['tier']:<12}")

# Summary of spend values
spend_values = [c["spend"] for c in processed]
summarize_list(spend_values, label="Customer Spend", currency=True)
```

Output:
```
Name                        Spend   Active Tier
----------------------------------------------------------
Sandra Okonkwo          $14,320.75      Yes Gold
James Thornton           $9,450.00      Yes Silver
Priya Mehta             $22,100.50      Yes At Risk
Carlos Reyes             $6,875.25       No Churned
Aisha Nakamura          $31,200.00      Yes Platinum

Customer Spend Summary (n=5)
-----------------------------------
  Min:  $6,875.25
  Max:  $31,200.00
  Mean: $16,809.30
  Sum:  $84,046.50
```

This is how professional analytical code looks: a library of named, documented, single-purpose functions, composed into a pipeline that is clear, testable, and easy to modify.

---

### Chapter Summary

In this chapter, you have learned to write Python functions that are clean, reusable, and trustworthy:

- **Defining functions** with `def`, parameters, and `return` values is the foundation of reusable code. Functions that accept all their inputs as parameters and return all their outputs are self-contained and testable.
- **Default and keyword arguments** make functions flexible without requiring callers to supply every option every time. Keyword arguments make function calls self-documenting.
- **Scope** determines where variables are visible. Local variables exist only within a function. Reading global constants is acceptable; modifying global variables from inside functions is risky and should be avoided. Pass data in, return data out.
- **Docstrings** in the NumPy/SciPy format document a function's purpose, parameters, return value, and edge cases. They are the standard across the entire data science library ecosystem you are learning.
- **Lambda functions** are concise, anonymous functions suited to simple single-expression operations — especially sort keys and inline Pandas transformations. Use named functions whenever the logic is complex or reused.

The forward link from this chapter is direct and important: `df.apply()` in Pandas passes a function across every element or row of a DataFrame. Custom scikit-learn transformers are functions wrapped in a class interface. The function-writing discipline you have developed here is not background knowledge — it is the active tool you will use in every section that follows.

---

### Key Terms

**Function** — A named, reusable block of code that accepts input, performs an operation, and optionally returns a result.

**`def`** — The Python keyword used to define a function.

**Parameter** — A variable name in the function definition that acts as a placeholder for the input value.

**Argument** — The actual value passed to a function when it is called.

**Return value** — The value a function sends back to the caller using the `return` statement.

**Keyword argument** — An argument supplied by name rather than position, making the call self-documenting.

**Default parameter** — A parameter with a pre-assigned value that is used if the caller does not supply one.

**Scope** — The region of code in which a variable is accessible. Variables defined inside a function are local; variables defined at the top level are global.

**Local variable** — A variable defined inside a function, invisible to code outside the function.

**Global variable** — A variable defined at the top level of a module or notebook, accessible everywhere.

**Docstring** — A string literal placed immediately after the `def` line of a function, documenting its purpose, parameters, and return value.

**Lambda function** — A small anonymous function defined in a single expression using the `lambda` keyword.

**`zip()`** — A built-in function that pairs elements from two or more iterables, yielding tuples on each iteration.

**`map()`** — A built-in function that applies a function to every element of an iterable. The conceptual precursor to `df.apply()`.

---

### Review Questions

1. What is the difference between a parameter and an argument? Give an example of each using a function you define yourself.
2. A function is defined with `def calculate(a, b=10)`. What happens when you call it as `calculate(5)`? What about `calculate(5, 20)`? What about `calculate(b=20, a=5)`?
3. Explain what it means for a function to have a "side effect." Give one example of a useful side effect and one example of a dangerous one.
4. Why does the following code fail, and how would you fix it?
   ```python
   def add_tax(amount):
       total = amount * (1 + TAX_RATE)
       return total
   
   result = add_tax(5000)
   print(TAX_RATE)
   ```
5. You have a simple function `def double(x): return x * 2`. Write the equivalent lambda. Then explain when you would prefer the named function over the lambda.
6. A colleague's function produces incorrect results but raises no error. They have no docstring and no input validation. Describe two specific things they could add to make the function easier to debug.

---

### Exercises

**Exercise 5.1 — Building and Calling Functions**

Convert the following block of inline code into three separate, well-named functions. Each function should have a one-line docstring.

```python
# Current inline code — convert this to functions
sales = [42300, 38750, 51200, 49800, 53100]
target = 50000

total = sum(sales)
mean  = total / len(sales)

above_target = []
for s in sales:
    if s >= target:
        above_target.append(s)

pct_above = len(above_target) / len(sales) * 100
print(f"Mean: ${mean:,.2f}")
print(f"Months above target: {len(above_target)} ({pct_above:.0f}%)")
```

The three functions should be: one to compute summary statistics, one to filter values above a threshold, and one to print a formatted report. Call all three functions and verify you get the same output as the original code.

**Exercise 5.2 — Default and Keyword Arguments**

Write a function called `format_currency` that accepts:
- `amount` (required) — a numeric value
- `symbol` (default: `"$"`) — the currency symbol
- `decimals` (default: `2`) — number of decimal places
- `thousands_sep` (default: `True`) — whether to include a comma separator

Test it with at least five different combinations of keyword arguments, including:
- `format_currency(14320.75)` — default formatting
- `format_currency(14320.75, symbol="€", thousands_sep=False)` — European format
- `format_currency(14320.75, decimals=0)` — rounded, no cents

**Exercise 5.3 — Scope Investigation**

Predict the output of each of the following code blocks before running them. Then run them and explain any surprises.

```python
# Block A
x = 10
def add_five():
    x = x + 5
    return x
print(add_five())
```

```python
# Block B
x = 10
def add_five():
    return x + 5
print(add_five())
print(x)
```

```python
# Block C
records = [1, 2, 3]
def append_four(data):
    data.append(4)
append_four(records)
print(records)
```

**Exercise 5.4 — A Documented Function Library**

Write a module (a single Jupyter Notebook cell or Python file) containing at least four functions relevant to data analysis. Each function must:
- Have a complete NumPy-style docstring (description, Parameters, Returns, at least one Example)
- Validate its inputs and raise a `ValueError` with a descriptive message for at least one invalid case
- Be called with at least two different sets of arguments to demonstrate it works

Suggested functions: a normalizer (scale values to 0–1 range), a z-score calculator, a frequency counter (from the Chapter 3 challenge), and a string standardizer.

**Exercise 5.5 — Lambda Functions in Practice**

Given the following list of transaction records:

```python
transactions = [
    {"id": 1001, "rep": "Alice",  "region": "East",  "amount": 4800,  "month": "Jan"},
    {"id": 1002, "rep": "Bob",    "region": "West",  "amount": 9200,  "month": "Feb"},
    {"id": 1003, "rep": "Carol",  "region": "North", "amount": 3100,  "month": "Jan"},
    {"id": 1004, "rep": "Alice",  "region": "East",  "amount": 7700,  "month": "Feb"},
    {"id": 1005, "rep": "Bob",    "region": "West",  "amount": 5500,  "month": "Jan"},
    {"id": 1006, "rep": "Carol",  "region": "North", "amount": 12400, "month": "Feb"},
]
```

Using lambda functions with `sorted()`, produce three sorted versions:
1. Sorted by amount, ascending
2. Sorted by region alphabetically, then by amount descending within each region
3. Sorted by rep name alphabetically, then by month

Then add an `"amount_tier"` key to each record using a list comprehension with a lambda: `"High"` if amount ≥ $8,000, `"Low"` otherwise. Print the enriched records.

---

### Challenge Problem

**Exercise 5.6 — A Configurable Report Generator**

Write a function called `generate_sales_report` that accepts a list of sales records (in the format used throughout this chapter) and a configuration dictionary, and prints a formatted report based on the configuration.

The configuration dictionary should support the following options:

```python
config = {
    "title":          "Q1 Sales Report",
    "group_by":       "region",        # Field to group/aggregate by
    "metric":         "amount",        # Field to sum
    "sort_by":        "total",         # Sort output by: "total" or "name"
    "sort_ascending": False,           # Sort direction
    "show_average":   True,            # Include average in output
    "currency":       True,            # Format metric as currency
    "min_threshold":  None,            # Exclude groups below this total (or None)
}
```

The function should:
1. Group the records by the `group_by` field
2. Sum the `metric` field for each group
3. Optionally compute the average
4. Filter by `min_threshold` if set
5. Sort the output as configured
6. Print a formatted report with the title and all configured fields

Test it with at least two different configuration dictionaries on the same dataset. This function is a simplified preview of what Pandas `.groupby()` combined with `.agg()` will do in Section 3 — in one or two lines.

---

> **Looking Ahead:** In Chapter 6, we connect Python to the outside world — reading data from files and writing results back out. Until now, all your data has been defined directly in code. Real analytical work starts with files: CSV exports from databases, flat files from clients, text logs from systems. Chapter 6 gives you the tools to bring that data in, process it with the Python you have learned, and save your results for others to use.

---

*Chapter 5 of 7 — Section 1: Python for Data Analysts*
*Next: Chapter 6 — Working with Files: Reading and Writing Data*
