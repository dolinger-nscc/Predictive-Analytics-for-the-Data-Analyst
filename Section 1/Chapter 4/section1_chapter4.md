# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 1: Python for Data Analysts

## Chapter 4: Control Flow — Making Decisions with Data

### Learning Objectives

By the end of this chapter, you will be able to:

1. Write single-branch, two-branch, and multi-branch conditional statements using `if`, `elif`, and `else`
2. Apply nested conditionals to handle complex classification logic
3. Use `for` loops to iterate over lists, strings, ranges, and dictionaries
4. Use `range()` and `enumerate()` effectively within loops
5. Write `while` loops for condition-driven iteration
6. Control loop execution using `break` and `continue`
7. Combine conditionals and loops to filter, transform, and aggregate data
8. Recognize the patterns in this chapter that Pandas and NumPy replace — and understand why

---

### Introduction

Every piece of analytical work involves decisions: include this record or exclude it, classify this customer as high value or low value, keep looping until a condition is met, apply one transformation to some rows and a different one to others.

In Python, the structures that implement decisions and repetition are called **control flow** statements. They control the order in which your code executes — whether it branches left or right, whether it repeats ten times or ten thousand times, whether it stops early or runs to completion.

You have already used control flow in earlier chapters without a formal introduction. You used `for` loops in Chapter 3 to iterate over lists and dictionaries. You used `if` statements inside list comprehensions. This chapter makes those structures explicit, complete, and deeply connected to data analysis tasks.

There is also an important note of honesty built into this chapter: in professional data science work, explicit Python loops are used sparingly. Pandas and NumPy provide **vectorized operations** that apply computations to entire columns at once — far faster and far more concise than looping row by row. But you cannot appreciate what those tools do, or debug them when they fail, if you have never done the equivalent work manually. Learning control flow the "long way" first is not a detour — it is the foundation that makes everything faster and cleaner later.

---

### 4.1 Conditional Statements: `if`, `elif`, and `else`

A conditional statement evaluates a boolean expression and executes different blocks of code depending on whether the expression is `True` or `False`. It is Python's mechanism for making decisions.

#### Indentation: Python's Structural Rule

Before writing your first conditional, you need to understand Python's most distinctive syntactic rule: **indentation defines structure**.

In most programming languages, code blocks are wrapped in braces `{}` or keywords like `begin`/`end`. In Python, a block of code is defined purely by its indentation level. Code that belongs inside an `if` statement must be indented consistently — by convention, four spaces (or one tab, though spaces are preferred).

```python
# Correctly indented — the print statement belongs to the if block
sales = 52000
if sales > 50000:
    print("Above target")   # This line is indented — it runs only if condition is True

print("Analysis complete")  # This line is NOT indented — it always runs
```

Getting indentation wrong is one of the most common beginner errors and produces an `IndentationError`. The fix is always the same: make sure that every line belonging to a block is indented by the same amount, and that it is indented one level deeper than the block header.

#### Single-Branch Conditionals

The simplest conditional runs a block of code only when a condition is `True`, and does nothing otherwise:

```python
revenue = 14320.75
threshold = 10000

if revenue > threshold:
    print(f"High-value customer: ${revenue:,.2f}")
```

If `revenue` is less than or equal to `threshold`, the `print()` statement is skipped entirely.

#### Two-Branch Conditionals: `if` / `else`

An `else` clause provides an alternative block to execute when the condition is `False`:

```python
revenue = 7450.00
threshold = 10000

if revenue >= threshold:
    tier = "High"
    print(f"Tier: {tier} — ${revenue:,.2f}")
else:
    tier = "Standard"
    print(f"Tier: {tier} — ${revenue:,.2f}")

# Output: Tier: Standard — $7,450.00
```

The `if` and `else` branches are mutually exclusive — exactly one of them will always execute.

#### Multi-Branch Conditionals: `if` / `elif` / `else`

When there are more than two possible outcomes, use one or more `elif` (short for "else if") clauses. Python evaluates each condition in order and executes the first block whose condition is `True`. Once a match is found, the remaining conditions are skipped.

```python
revenue = 14320.75

if revenue >= 20000:
    tier = "Platinum"
elif revenue >= 10000:
    tier = "Gold"
elif revenue >= 5000:
    tier = "Silver"
else:
    tier = "Bronze"

print(f"Customer tier: {tier}")
# Customer tier: Gold
```

The order of conditions matters. Because Python stops at the first `True` condition, you should order your conditions from most restrictive to least restrictive (largest threshold to smallest, as above). If you reversed the order and checked `revenue >= 5000` first, every customer with revenue above $5,000 would be classified as Silver — including those who qualify for Gold or Platinum.

#### A Complete Classification Example

Here is a realistic multi-branch classification that an analyst might apply to a set of customer records. Note how the logic reads almost like a business rule document:

```python
def classify_customer(annual_spend, months_since_purchase, is_active):
    """
    Classify a customer into one of four segments based on spend,
    recency, and active status.
    """
    if not is_active:
        segment = "Churned"
    elif months_since_purchase > 12:
        segment = "At Risk"
    elif annual_spend >= 15000:
        segment = "High Value"
    elif annual_spend >= 5000:
        segment = "Mid Value"
    else:
        segment = "Low Value"

    return segment
```

We have not formally covered functions yet — that is Chapter 5. But this preview shows the natural relationship between conditionals and functions: conditions determine outcomes, and functions package that logic for reuse.

#### Nested Conditionals

A nested conditional places one `if` statement inside the block of another. This handles situations where a second condition only makes sense to evaluate after a first condition has already been satisfied.

```python
region = "East"
annual_spend = 18500
is_active = True

if is_active:
    if annual_spend >= 15000:
        print(f"Active High-Value customer in {region}")
    elif annual_spend >= 5000:
        print(f"Active Mid-Value customer in {region}")
    else:
        print(f"Active Low-Value customer in {region}")
else:
    print("Inactive customer — excluded from analysis")
```

Nesting works but can become hard to read when more than two levels deep. If you find yourself with three or four levels of nesting, it is usually a sign that the logic should be refactored into a function or reorganized using `and`/`or` operators in compound conditions.

```python
# Deeply nested — harder to read
if is_active:
    if region == "East":
        if annual_spend >= 15000:
            if months_since_purchase <= 6:
                tag = "Priority East High-Value"

# Flattened with 'and' — same logic, much cleaner
if (is_active and
    region == "East" and
    annual_spend >= 15000 and
    months_since_purchase <= 6):
    tag = "Priority East High-Value"
```

The flattened version is almost always preferable. Compound conditions with `and` and `or` express the same logic in a form that is far easier to read, test, and maintain.

---

### 4.2 `for` Loops

A `for` loop repeats a block of code once for each item in an iterable — a list, tuple, string, dictionary, range, or any other sequence. It is the workhorse of data iteration.

#### Basic `for` Loop Syntax

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

for sale in monthly_sales:
    print(f"${sale:,.0f}")
```

The loop variable (`sale`) takes on each value in the list in turn. The name is arbitrary — but it should be descriptive, using the singular form of whatever the list contains. A list of `customers` is iterated with `for customer in customers`, a list of `records` with `for record in records`.

#### Iterating Over Strings

A string is iterable — Python treats it as a sequence of individual characters:

```python
ticker = "AAPL"
for character in ticker:
    print(character)
# A
# A
# P
# L
```

This is less common in data work, but becomes relevant when parsing fixed-width data formats or validating string patterns.

#### The `range()` Function

When you need to loop a specific number of times, or iterate over a sequence of numbers, use `range()`. It generates a sequence of integers without actually storing them all in memory — an important efficiency consideration for large loops.

```python
# range(stop) — generates 0, 1, 2, ..., stop-1
for i in range(5):
    print(i)
# 0, 1, 2, 3, 4

# range(start, stop) — generates start, start+1, ..., stop-1
for i in range(1, 13):
    print(f"Month {i}")
# Month 1, Month 2, ..., Month 12

# range(start, stop, step) — every nth value
for i in range(0, 12, 3):
    print(f"Quarter starting at month {i + 1}")
# Quarter starting at month 1
# Quarter starting at month 4
# Quarter starting at month 7
# Quarter starting at month 10
```

`range()` is also commonly used when you need to access list elements by index position:

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

for i in range(len(monthly_sales)):
    print(f"Month {i + 1}: ${monthly_sales[i]:,.0f}")
```

Though as we saw in Chapter 3, `enumerate()` is cleaner for this use case.

#### `enumerate()` for Index-Value Pairs

`enumerate()` wraps any iterable and yields `(index, value)` pairs on each iteration. It is the preferred way to access both the position and the value of each element simultaneously:

```python
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

for i, sale in enumerate(monthly_sales):
    month_name = months[i]
    flag = " ← Best" if sale == max(monthly_sales) else ""
    print(f"{month_name}: ${sale:,.0f}{flag}")
```

Output:
```
Jan: $42,300
Feb: $38,750
Mar: $51,200
...
Dec: $71,500 ← Best
```

`enumerate()` also accepts a `start` parameter if you want the count to begin at something other than 0:

```python
for i, sale in enumerate(monthly_sales, start=1):
    print(f"Month {i}: ${sale:,.0f}")
# Month 1: $42,300
# Month 2: $38,750
# ...
```

#### Iterating Over Dictionaries

As covered in Chapter 3, the `.items()` method is the most useful way to iterate over a dictionary when you need both keys and values:

```python
revenue_by_region = {
    "East":  142800,
    "West":   98500,
    "North":  67300,
    "South":  54900
}

total = sum(revenue_by_region.values())

for region, revenue in revenue_by_region.items():
    share = revenue / total * 100
    print(f"{region:<8} ${revenue:>10,.0f}  ({share:.1f}%)")
```

Output:
```
East     $   142,800  (39.4%)
West     $    98,500  (27.2%)
North    $    67,300  (18.6%)
South    $    54,900  (15.2%)
```

#### Computing a Running Total

A **running total** (also called a cumulative sum) is a classic loop pattern in data analysis. You maintain a variable that accumulates a value across iterations:

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

running_total = 0

print(f"{'Month':<6} {'Sales':>10} {'Cumulative':>12}")
print("-" * 30)

for i, sale in enumerate(monthly_sales):
    running_total += sale    # += is shorthand for running_total = running_total + sale
    print(f"{months[i]:<6} ${sale:>9,.0f} ${running_total:>10,.0f}")
```

Output:
```
Month       Sales   Cumulative
------------------------------
Jan     $  42,300 $    42,300
Feb     $  38,750 $    81,050
Mar     $  51,200 $   132,250
...
Dec     $  71,500 $   636,050
```

The `+=` operator is shorthand for adding a value to a variable and storing the result back in the same variable. You will also see `-=`, `*=`, and `/=` used the same way.

---

### 4.3 `while` Loops

A `while` loop repeats a block of code as long as a condition remains `True`. Unlike a `for` loop — which iterates over a known sequence — a `while` loop continues until something changes.

#### Basic `while` Loop Syntax

```python
count = 1

while count <= 5:
    print(f"Iteration {count}")
    count += 1    # This line is essential — without it, the loop runs forever

# Output: Iteration 1 through Iteration 5
```

The structure is:
1. Evaluate the condition
2. If `True`, execute the block
3. Return to step 1

When the condition becomes `False`, the loop ends and execution continues with the next statement after the loop.

#### When to Use `while` vs. `for`

This is one of the most common questions new Python programmers ask, and the answer is straightforward:

- Use **`for`** when you know in advance what you are iterating over — a list, a range, a dictionary
- Use **`while`** when the number of iterations is unknown and depends on a condition being met

In data analysis, `while` loops appear less frequently than `for` loops, but they are the right tool in specific situations: reading data from a stream until it is exhausted, retrying a failed operation up to a maximum number of attempts, or processing records until a stop marker is encountered.

```python
# Simulating reading records until a sentinel value is found
data_stream = [4820, 3100, 7200, 5500, -1, 9800, 2300]
# The value -1 is a sentinel — it signals the end of valid data

index = 0
valid_records = []

while data_stream[index] != -1:
    valid_records.append(data_stream[index])
    index += 1

print(f"Valid records collected: {valid_records}")
# Valid records collected: [4820, 3100, 7200, 5500]
```

#### `break`: Exiting a Loop Early

The `break` statement immediately terminates the loop and jumps to the code after it, regardless of whether the loop condition is still `True`:

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
target_cumulative = 300000

running_total = 0

for i, sale in enumerate(monthly_sales):
    running_total += sale
    if running_total >= target_cumulative:
        print(f"Cumulative target of ${target_cumulative:,} reached in {months[i]}")
        print(f"Running total: ${running_total:,.0f}")
        break

# Output:
# Cumulative target of $300,000 reached in Jun
# Running total: $323,250
```

`break` works in both `for` and `while` loops. It is commonly used to exit a search loop as soon as a result is found, avoiding unnecessary processing of remaining elements.

#### `continue`: Skipping to the Next Iteration

The `continue` statement skips the rest of the current iteration and moves immediately to the next one. It is used to bypass specific records without terminating the loop:

```python
transactions = [4820, -150, 7200, -890, 5500, 3100, -420, 9800]
# Negative values are refunds — exclude them from the revenue total

revenue_total = 0
refund_count  = 0

for amount in transactions:
    if amount < 0:
        refund_count += 1
        continue    # Skip the rest of this iteration — don't add to revenue
    revenue_total += amount

print(f"Total revenue (excl. refunds): ${revenue_total:,.0f}")
print(f"Refunds skipped: {refund_count}")
# Total revenue (excl. refunds): $30,420
# Refunds skipped: 3
```

`continue` and `break` are both useful, but should be used judiciously. Overusing them can make loop logic harder to follow. In many cases, a well-structured `if`/`else` is cleaner than a `continue`.

#### Guarding Against Infinite Loops

A `while` loop that never reaches a `False` condition will run forever, consuming all available CPU resources and freezing your program. This is called an **infinite loop**, and it is easy to create by accident.

```python
# DANGEROUS — this loop runs forever
count = 1
while count > 0:
    print(count)
    count += 1    # count grows forever and will never be <= 0
```

If you accidentally run an infinite loop in Jupyter Notebook, press the **Stop** button (■) in the toolbar, or go to **Kernel → Interrupt**. The kernel will halt execution.

The safeguard against infinite loops is to ensure that the loop body always makes progress toward the termination condition. A common defensive pattern is to add a maximum iteration limit:

```python
max_iterations = 1000
iteration = 0

while some_condition and iteration < max_iterations:
    # ... do work ...
    iteration += 1

if iteration >= max_iterations:
    print("Warning: loop reached maximum iterations without converging")
```

This pattern is particularly common in iterative numerical algorithms — including some that appear inside scikit-learn's optimization routines, which we will encounter in Section 5.

---

### 4.4 Combining Conditions and Loops

The real power of control flow comes from combining conditionals and loops — using `if` statements inside `for` loops to selectively process, filter, and transform data. This section builds toward the kinds of data processing pipelines that Pandas will later handle in a single line.

#### Pattern 1: Filter During Iteration

Collect only the records that meet a condition:

```python
transactions = [
    {"id": 1001, "region": "East",  "amount": 4800,  "status": "Complete"},
    {"id": 1002, "region": "West",  "amount": 3200,  "status": "Complete"},
    {"id": 1003, "region": "East",  "amount": 7100,  "status": "Pending"},
    {"id": 1004, "region": "North", "amount": 1950,  "status": "Complete"},
    {"id": 1005, "region": "East",  "amount": 9200,  "status": "Complete"},
    {"id": 1006, "region": "South", "amount": 8800,  "status": "Cancelled"},
    {"id": 1007, "region": "West",  "amount": 5600,  "status": "Complete"},
]

# Filter: East region, Complete status, amount above $5,000
qualifying = []

for t in transactions:
    if (t["region"] == "East" and
        t["status"] == "Complete" and
        t["amount"] >= 5000):
        qualifying.append(t)

print(f"Qualifying transactions: {len(qualifying)}")
for t in qualifying:
    print(f"  ID {t['id']}: ${t['amount']:,.0f}")

# Qualifying transactions: 1
#   ID 1005: $9,200
```

In Pandas, this entire filter block becomes:
```python
qualifying = df[(df["region"] == "East") &
                (df["status"] == "Complete") &
                (df["amount"] >= 5000)]
```

The logic is identical — the syntax is just condensed.

#### Pattern 2: Transform During Iteration

Apply a transformation to each record and collect the results:

```python
transactions = [
    {"id": 1001, "amount": 4800,  "status": "Complete"},
    {"id": 1002, "amount": 3200,  "status": "Complete"},
    {"id": 1003, "amount": 7100,  "status": "Pending"},
    {"id": 1004, "amount": 1950,  "status": "Complete"},
    {"id": 1005, "amount": 9200,  "status": "Complete"},
]

TAX_RATE = 0.15

enriched = []
for t in transactions:
    # Create an enriched copy of each record with additional computed fields
    enriched_record = {
        "id":          t["id"],
        "amount":      t["amount"],
        "status":      t["status"],
        "tax":         round(t["amount"] * TAX_RATE, 2),
        "total":       round(t["amount"] * (1 + TAX_RATE), 2),
        "is_complete": t["status"] == "Complete"
    }
    enriched.append(enriched_record)

# Print the enriched records
for t in enriched:
    print(f"ID {t['id']:>4}: ${t['amount']:>8,.2f} + tax ${t['tax']:>7,.2f} "
          f"= ${t['total']:>9,.2f}  Complete: {t['is_complete']}")
```

Output:
```
ID 1001: $ 4,800.00 + tax $  720.00 = $ 5,520.00  Complete: True
ID 1002: $ 3,200.00 + tax $  480.00 = $ 3,680.00  Complete: True
ID 1003: $ 7,100.00 + tax $ 1,065.00 = $ 8,165.00  Complete: False
ID 1004: $ 1,950.00 + tax $  292.50 = $ 2,242.50  Complete: True
ID 1005: $ 9,200.00 + tax $ 1,380.00 = $ 10,580.00  Complete: True
```

In Pandas, adding computed columns is done with:
```python
df["tax"]         = df["amount"] * TAX_RATE
df["total"]       = df["amount"] * (1 + TAX_RATE)
df["is_complete"] = df["status"] == "Complete"
```

Again — same logic, vectorized across the entire column at once.

#### Pattern 3: Aggregate During Iteration

Compute grouped summaries by accumulating into a dictionary:

```python
transactions = [
    {"id": 1001, "region": "East",  "amount": 4800,  "status": "Complete"},
    {"id": 1002, "region": "West",  "amount": 3200,  "status": "Complete"},
    {"id": 1003, "region": "East",  "amount": 7100,  "status": "Pending"},
    {"id": 1004, "region": "North", "amount": 1950,  "status": "Complete"},
    {"id": 1005, "region": "East",  "amount": 9200,  "status": "Complete"},
    {"id": 1006, "region": "South", "amount": 8800,  "status": "Cancelled"},
    {"id": 1007, "region": "West",  "amount": 5600,  "status": "Complete"},
]

# Aggregate: count and total amount per region, complete transactions only
region_summary = {}

for t in transactions:
    if t["status"] != "Complete":
        continue    # Skip non-complete transactions

    region = t["region"]

    if region not in region_summary:
        # First time seeing this region — initialize its entry
        region_summary[region] = {"count": 0, "total": 0}

    region_summary[region]["count"] += 1
    region_summary[region]["total"] += t["amount"]

# Print the summary, sorted by total descending
print(f"\n{'Region':<10} {'Count':>6} {'Total':>12} {'Average':>12}")
print("-" * 44)

for region, stats in sorted(region_summary.items(),
                             key=lambda x: x[1]["total"],
                             reverse=True):
    avg = stats["total"] / stats["count"]
    print(f"{region:<10} {stats['count']:>6} "
          f"${stats['total']:>10,.0f} ${avg:>10,.0f}")
```

Output:
```
Region      Count        Total      Average
--------------------------------------------
East            2    $   14,000 $    7,000
West            2    $    8,800 $    4,400
North           1    $    1,950 $    1,950
```

In Pandas, this entire block is:
```python
summary = (df[df["status"] == "Complete"]
             .groupby("region")["amount"]
             .agg(count="count", total="sum")
             .assign(average=lambda x: x["total"] / x["count"])
             .sort_values("total", ascending=False))
```

By the time you write that Pandas line in Section 3, you will know exactly what it is doing because you have done it step by step here.

#### A Complete Data Processing Pipeline

Here is a realistic end-to-end example that uses every concept from this chapter:

```python
# Sales representatives and their monthly results
sales_data = [
    {"rep": "Alice",   "month": "Jan", "sales": 48200, "target": 45000, "region": "East"},
    {"rep": "Bob",     "month": "Jan", "sales":  9800, "target": 38000, "region": "West"},
    {"rep": "Carol",   "month": "Jan", "sales": 52100, "target": 50000, "region": "North"},
    {"rep": "Alice",   "month": "Feb", "sales": 61300, "target": 45000, "region": "East"},
    {"rep": "Bob",     "month": "Feb", "sales": 41200, "target": 38000, "region": "West"},
    {"rep": "Carol",   "month": "Feb", "sales": 38900, "target": 50000, "region": "North"},
    {"rep": "Alice",   "month": "Mar", "sales": 53700, "target": 45000, "region": "East"},
    {"rep": "Bob",     "month": "Mar", "sales": 44500, "target": 38000, "region": "West"},
    {"rep": "Carol",   "month": "Mar", "sales": 67200, "target": 50000, "region": "North"},
]

# Step 1: Enrich each record with performance metrics
for record in sales_data:
    record["variance"]    = record["sales"] - record["target"]
    record["pct_to_plan"] = record["sales"] / record["target"] * 100
    record["hit_target"]  = record["sales"] >= record["target"]

    # Classify performance
    if record["pct_to_plan"] >= 120:
        record["rating"] = "Exceptional"
    elif record["pct_to_plan"] >= 100:
        record["rating"] = "On Target"
    elif record["pct_to_plan"] >= 80:
        record["rating"] = "Near Miss"
    else:
        record["rating"] = "Underperformed"

# Step 2: Aggregate performance by rep
rep_summary = {}
for record in sales_data:
    rep = record["rep"]
    if rep not in rep_summary:
        rep_summary[rep] = {
            "total_sales":  0,
            "total_target": 0,
            "months_hit":   0,
            "months_total": 0
        }
    rep_summary[rep]["total_sales"]  += record["sales"]
    rep_summary[rep]["total_target"] += record["target"]
    rep_summary[rep]["months_hit"]   += 1 if record["hit_target"] else 0
    rep_summary[rep]["months_total"] += 1

# Step 3: Print a performance report
print("=" * 65)
print("          QUARTERLY SALES PERFORMANCE REPORT")
print("=" * 65)
print(f"{'Rep':<8} {'Sales':>10} {'Target':>10} {'% Plan':>8} {'Months Hit':>12}")
print("-" * 65)

for rep, stats in sorted(rep_summary.items(),
                          key=lambda x: x[1]["total_sales"],
                          reverse=True):
    pct = stats["total_sales"] / stats["total_target"] * 100
    hit = f"{stats['months_hit']}/{stats['months_total']}"
    print(f"{rep:<8} ${stats['total_sales']:>9,.0f} "
          f"${stats['total_target']:>9,.0f} {pct:>7.1f}% {hit:>12}")

print("=" * 65)

# Step 4: Flag any rep who missed target in ALL three months
print("\nAttention Required:")
for rep, stats in rep_summary.items():
    if stats["months_hit"] == 0:
        print(f"  {rep} did not hit target in any month this quarter")
```

Output:
```
=================================================================
          QUARTERLY SALES PERFORMANCE REPORT
=================================================================
Rep          Sales     Target   % Plan   Months Hit
-----------------------------------------------------------------
Alice    $ 163,200  $ 135,000   120.9%          3/3
Carol    $ 158,200  $ 150,000   105.5%          2/3
Bob      $  95,500  $ 114,000    83.8%          1/3
=================================================================

Attention Required:
(no output — Bob hit target once)
```

This pipeline — enrich, aggregate, report, flag — is the shape of a real quarterly business review analysis. In Pandas it would be dramatically more concise, but every operation maps directly to what you have written here.

---

### A Note on Loops and Performance

Before closing this chapter, it is worth being direct about something: **Python `for` loops are slow by the standards of data science**.

When you loop through a list of 100,000 sales records in pure Python, you are executing Python bytecode one element at a time. When you perform the same operation in Pandas or NumPy, the computation runs in compiled C code across the entire array simultaneously. The speedup can be factors of 10 to 100 times or more.

This is why you will rarely see explicit `for` loops in production data science code. Instead, you will see:

- `df["tax"] = df["amount"] * 0.15` instead of a loop computing tax for each row
- `df["amount"].sum()` instead of a loop accumulating a total
- `df.groupby("region")["amount"].sum()` instead of a loop building a dictionary

The explicit loops you have written in this chapter are not wrong — they are educational. They have shown you exactly what the Pandas equivalents are doing. When you write `df.groupby("region")["amount"].sum()` in Section 3 and it returns in milliseconds on 500,000 rows, you will know what work it is replacing — and why that matters.

---

### Chapter Summary

In this chapter, you have built a complete understanding of Python's control flow mechanisms:

- **Conditional statements** (`if`, `elif`, `else`) evaluate boolean expressions and execute different code blocks based on the result. Conditions should flow from most restrictive to least restrictive. Nested conditionals work but compound conditions with `and`/`or` are usually cleaner.
- **`for` loops** iterate over any sequence — lists, tuples, strings, dictionaries, and ranges. `enumerate()` provides index-value pairs. Running totals, filtering, and transformation are the three core loop patterns for data work.
- **`while` loops** repeat until a condition becomes `False`. They are the right tool when the number of iterations is unknown. `break` exits early; `continue` skips to the next iteration. Always ensure progress toward the termination condition.
- **Combined patterns** — filter during iteration, transform during iteration, aggregate during iteration — form the building blocks of data processing pipelines. Each one has a direct Pandas equivalent you will write in Section 3.

The forward link to Pandas is the central thread of this chapter. Every loop pattern you practiced here has a vectorized counterpart that is faster, more concise, and more readable at scale. The fluency you have built is what will make those Pandas patterns click immediately rather than feel like opaque magic.

---

### Key Terms

**Control flow** — The order in which statements in a program are executed. Conditionals and loops alter the default top-to-bottom flow.

**Conditional statement** — A statement that evaluates a boolean expression and executes different code depending on the result. Implemented with `if`, `elif`, and `else`.

**Indentation** — The leading whitespace that defines code block membership in Python. Inconsistent indentation produces an `IndentationError`.

**`for` loop** — A loop that iterates over each element in a sequence, executing a block of code for each one.

**`while` loop** — A loop that continues executing as long as a condition remains `True`.

**`range()`** — A built-in function that generates a sequence of integers, used for counting loops and index-based iteration.

**`enumerate()`** — A built-in function that wraps an iterable and yields `(index, value)` pairs on each iteration.

**`break`** — A statement that immediately terminates the enclosing loop.

**`continue`** — A statement that skips the rest of the current iteration and moves to the next one.

**Running total** — A variable that accumulates a sum across loop iterations, producing a cumulative result.

**Infinite loop** — A `while` loop whose condition never becomes `False`, causing the program to run indefinitely.

**Vectorized operation** — A computation applied to an entire array or column at once, as performed by NumPy and Pandas. Significantly faster than equivalent Python loops.

---

### Review Questions

1. What happens if you forget to indent the body of an `if` statement in Python? What error does Python produce?
2. Explain why the order of conditions in an `if`/`elif`/`else` chain matters. Give an example where reversing the order would produce incorrect results.
3. What is the difference between `break` and `continue`? Describe a data analysis scenario where each one would be the appropriate choice.
4. A `while` loop is checking whether a running total has reached a target value. The running total starts at 0 and is incremented inside the loop. What would happen if you forgot to increment it?
5. In the aggregation pattern (Pattern 3 in section 4.4), the code checks `if region not in region_summary` before accessing the dictionary. Why is this check necessary? What error would occur without it?
6. The closing section of this chapter argues that explicit Python loops are rarely used in professional data science. If that is true, why does this chapter teach them?

---

### Exercises

**Exercise 4.1 — Customer Classification**

Write a script that classifies each customer in the following list using `if`/`elif`/`else`. The classification rules are:

- **Platinum:** Active, annual spend ≥ $25,000, purchased within last 3 months
- **Gold:** Active, annual spend ≥ $10,000, purchased within last 6 months
- **Silver:** Active, annual spend ≥ $3,000
- **At Risk:** Active, but last purchase was more than 12 months ago
- **Churned:** Not active

```python
customers = [
    {"name": "Sandra Okonkwo",  "spend": 28400, "months_ago": 2,  "active": True},
    {"name": "James Thornton",  "spend": 12100, "months_ago": 4,  "active": True},
    {"name": "Priya Mehta",     "spend":  4500, "months_ago": 8,  "active": True},
    {"name": "Carlos Reyes",    "spend": 31200, "months_ago": 1,  "active": True},
    {"name": "Aisha Nakamura",  "spend":  1800, "months_ago": 14, "active": True},
    {"name": "Wei Zhang",       "spend": 15600, "months_ago": 18, "active": False},
    {"name": "Omar Hassan",     "spend":  9200, "months_ago": 5,  "active": True},
]
```

Print each customer's name and assigned tier. Then print a count of customers in each tier.

**Exercise 4.2 — Running Totals and Early Exit**

Using the monthly sales list from earlier chapters, write a loop that:
1. Computes and prints a running cumulative total for each month
2. Stops (using `break`) as soon as the cumulative total exceeds $400,000
3. Prints which month the target was crossed and the cumulative total at that point

Then modify the loop to also track and print which months were above the monthly average (computed before the loop).

**Exercise 4.3 — Skipping Records with `continue`**

You have a list of transactions that includes some with missing or invalid amounts (represented as `None` or negative values). Write a loop that:
1. Skips transactions with `None` amounts (using `continue`)
2. Skips transactions with negative amounts (using `continue`), but counts them separately as refunds
3. Accumulates the total for valid transactions
4. Prints: total valid transactions, total refunds skipped, and total revenue

```python
transactions = [
    {"id": 1001, "amount": 4800},
    {"id": 1002, "amount": None},
    {"id": 1003, "amount": 7100},
    {"id": 1004, "amount": -450},
    {"id": 1005, "amount": 5200},
    {"id": 1006, "amount": None},
    {"id": 1007, "amount": 9800},
    {"id": 1008, "amount": -120},
    {"id": 1009, "amount": 3300},
    {"id": 1010, "amount": 6150},
]
```

**Exercise 4.4 — Nested Loops and a Multiplication-Style Table**

Write a script that generates a formatted **sales projection table**. Given a list of base monthly revenues and a list of growth rate scenarios, print a table showing projected revenue for each combination:

```python
base_revenues  = [50000, 75000, 100000]
growth_rates   = [0.05, 0.10, 0.15, 0.20]
```

The table should show projected revenue after applying each growth rate to each base. Format it so the base revenues are rows and growth rates are columns, with dollar values formatted with commas.

**Exercise 4.5 — Full Pipeline: Enrichment, Aggregation, and Reporting**

You are given the following dataset of product sales:

```python
sales = [
    {"product": "Laptop",   "category": "Electronics", "qty": 12, "unit_price": 1299.99, "month": "Jan"},
    {"product": "Monitor",  "category": "Electronics", "qty": 25, "unit_price":  449.99, "month": "Jan"},
    {"product": "Desk",     "category": "Furniture",   "qty":  8, "unit_price":  599.99, "month": "Jan"},
    {"product": "Laptop",   "category": "Electronics", "qty": 18, "unit_price": 1299.99, "month": "Feb"},
    {"product": "Chair",    "category": "Furniture",   "qty": 30, "unit_price":  299.99, "month": "Feb"},
    {"product": "Monitor",  "category": "Electronics", "qty": 20, "unit_price":  449.99, "month": "Feb"},
    {"product": "Keyboard", "category": "Electronics", "qty": 45, "unit_price":   89.99, "month": "Jan"},
    {"product": "Desk",     "category": "Furniture",   "qty": 11, "unit_price":  599.99, "month": "Feb"},
    {"product": "Keyboard", "category": "Electronics", "qty": 38, "unit_price":   89.99, "month": "Feb"},
    {"product": "Chair",    "category": "Furniture",   "qty": 22, "unit_price":  299.99, "month": "Jan"},
]
```

Write a complete pipeline that:
1. Adds a `revenue` field to each record (`qty × unit_price`)
2. Computes total revenue by category
3. Computes total revenue by month
4. Identifies the single best-selling product by total revenue
5. Prints a formatted report for each of the above findings

---

### Challenge Problem

**Exercise 4.6 — The Loan Amortization Schedule**

An **amortization schedule** breaks a loan into individual payments, showing how much of each payment goes to interest and how much reduces the principal. It is a classic financial calculation that uses a `while` loop naturally — you keep making payments until the balance reaches zero.

The monthly payment formula for a fixed-rate loan is:

$$M = P \cdot \frac{r(1+r)^n}{(1+r)^n - 1}$$

Where:
- $M$ = monthly payment
- $P$ = principal (loan amount)
- $r$ = monthly interest rate (annual rate ÷ 12)
- $n$ = total number of payments (years × 12)

Write a script that:
1. Takes these loan parameters (hardcoded as variables):
   - Principal: $25,000
   - Annual interest rate: 6.5%
   - Term: 5 years
2. Computes the monthly payment using the formula above
3. Uses a `while` loop to generate the full amortization schedule, printing for each payment:
   - Payment number
   - Opening balance
   - Interest portion
   - Principal portion
   - Closing balance
4. Prints totals at the end: total paid, total interest paid, and total principal paid

Format all dollar values with two decimal places. The closing balance of the final payment should be $0.00 (or very close to it due to floating-point rounding — handle this gracefully).

*Hint: Each month, the interest portion is `balance × monthly_rate`. The principal portion is `monthly_payment − interest`. The new balance is `opening_balance − principal_portion`.*

---

> **Looking Ahead:** In Chapter 5, we take the patterns you have been building throughout this section and package them into **functions** — reusable, named blocks of code that accept inputs and return outputs. Every classification rule, every aggregation pipeline, every data cleaning step you have written in the last four chapters becomes more powerful when wrapped in a function. Functions are how you turn a script that runs once into a tool that runs on demand.

---

*Chapter 4 of 7 — Section 1: Python for Data Analysts*
*Next: Chapter 5 — Functions: Writing Reusable Analytical Code*
