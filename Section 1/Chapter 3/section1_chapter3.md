# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 1: Python for Data Analysts

## Chapter 3: Collections — Storing and Organizing Data

### Learning Objectives

By the end of this chapter, you will be able to:

1. Create, index, slice, and modify Python lists
2. Apply list methods and built-in functions to perform common data operations
3. Use list comprehensions to filter and transform data concisely
4. Explain the difference between lists and tuples and choose the appropriate type
5. Unpack tuple values into named variables
6. Create and work with dictionaries using key-value pairs
7. Iterate over dictionary keys, values, and items
8. Use sets to identify unique values and compare collections
9. Connect each collection type to structures you will encounter in Pandas and scikit-learn

---

### Introduction

In Chapter 2, you worked with individual values — a single revenue figure, a single customer name, a single boolean flag. But data analysis is never about one value. It is about hundreds, thousands, or millions of values organized into meaningful structures.

This chapter introduces Python's four core **collection types**: lists, tuples, dictionaries, and sets. Each one organizes values differently and is suited to different tasks. Together, they form the vocabulary you need to work with structured data before Pandas enters the picture.

More importantly, these types are not just stepping stones to Pandas — they are the underlying machinery *inside* Pandas. A Pandas Series is built on a NumPy array, which behaves much like a list. A Pandas DataFrame row, when iterated, behaves like a dictionary. A Pandas index has set-like properties. When you understand the collection types here, you will find Pandas far more intuitive, and you will debug its error messages far more quickly.

By the end of this chapter, you will be thinking about data not as individual values but as organized structures — which is exactly the mental shift that separates a data analyst from someone who can write Python.

---

### 3.1 Lists

A **list** is an ordered, mutable collection of values. It is the most widely used collection type in Python, and for data analysis, it is the natural starting point. Think of a list as a single column of data: ordered from top to bottom, indexable by position, and changeable.

#### Creating a List

A list is defined with square brackets `[]`, with values separated by commas:

```python
# A list of monthly sales figures
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

# A list of region names
regions = ["East", "West", "North", "South"]

# A list of mixed types — valid but uncommon in clean data
mixed = [10482, "Sandra Okonkwo", 14320.75, True]
```

Lists can contain any Python type, including other lists. In practice, a clean data column will contain values of a single consistent type — just as a spreadsheet column should.

A list can also be empty, which is useful as a starting point when you plan to add values:

```python
results = []   # An empty list — we will add to this later
```

#### Indexing: Accessing Individual Elements

Every element in a list has a **position**, called an **index**. Python indices start at `0`, not `1`. This is one of the most common sources of confusion for newcomers, and it is worth pausing on.

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

# Positive indexing — counting from the left, starting at 0
print(monthly_sales[0])    # 42300  — January (first element)
print(monthly_sales[1])    # 38750  — February (second element)
print(monthly_sales[11])   # 71500  — December (last element)
```

A helpful way to think about it: the index tells you how many steps from the beginning the element is. The first element is zero steps from the beginning, so its index is `0`.

**Negative indexing** counts from the right end of the list, starting at `-1`:

```python
print(monthly_sales[-1])   # 71500  — last element (December)
print(monthly_sales[-2])   # 63800  — second to last (November)
print(monthly_sales[-12])  # 42300  — first element, accessed from the right
```

Negative indexing is particularly useful when you want the last element of a list and do not know how long the list is.

Attempting to access an index that does not exist raises an `IndexError`:

```python
print(monthly_sales[12])   # IndexError: list index out of range
                           # Valid indices are 0 through 11 for a 12-element list
```

#### Slicing: Accessing a Range of Elements

A **slice** extracts a portion of a list and returns it as a new list. The syntax is `list[start:stop]`, where `start` is the first index to include and `stop` is the first index to *exclude*:

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

# First quarter: indices 0, 1, 2 (stop at 3, not including 3)
q1 = monthly_sales[0:3]
print(q1)    # [42300, 38750, 51200]

# Second half of the year: indices 6 through 11
second_half = monthly_sales[6:12]
print(second_half)    # [61200, 58900, 45300, 52400, 63800, 71500]
```

If you omit `start`, Python begins from the first element. If you omit `stop`, Python goes to the last element:

```python
first_three = monthly_sales[:3]    # [42300, 38750, 51200]
last_three  = monthly_sales[-3:]   # [52400, 63800, 71500]
all_of_them = monthly_sales[:]     # A copy of the entire list
```

A slice with a **step** value `list[start:stop:step]` takes every nth element:

```python
# Every other month starting from January (indices 0, 2, 4, 6, 8, 10)
every_other = monthly_sales[::2]
print(every_other)    # [42300, 51200, 53100, 61200, 45300, 63800]

# Reversed list
reversed_sales = monthly_sales[::-1]
print(reversed_sales)    # [71500, 63800, 52400, 45300, 58900, 61200, ...]
```

#### Modifying Lists

Lists are **mutable** — you can change their contents after creation. This sets them apart from tuples, which we cover in section 3.3.

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

# Change a single element by index
monthly_sales[1] = 39200    # Correct February figure
print(monthly_sales[1])     # 39200
```

#### Common List Methods

List methods modify the list in place (they change the original list, rather than returning a new one). This is different from string methods, which return new strings without modifying the original.

```python
sales_pipeline = [48200, 63000, 27500, 91000]

# .append(value) — add a single element to the end
sales_pipeline.append(55000)
print(sales_pipeline)    # [48200, 63000, 27500, 91000, 55000]

# .extend(iterable) — add all elements from another list to the end
new_deals = [38000, 72000]
sales_pipeline.extend(new_deals)
print(sales_pipeline)    # [48200, 63000, 27500, 91000, 55000, 38000, 72000]

# .insert(index, value) — insert at a specific position
sales_pipeline.insert(0, 15000)    # Insert at the beginning
print(sales_pipeline[0])           # 15000

# .remove(value) — remove the first occurrence of a value
sales_pipeline.remove(27500)
print(27500 in sales_pipeline)    # False

# .pop(index) — remove and return the element at the given index
                # defaults to the last element if no index given
last_deal = sales_pipeline.pop()
print(last_deal)    # 72000

# .sort() — sort the list in place (ascending by default)
scores = [88, 72, 95, 61, 83, 90]
scores.sort()
print(scores)    # [61, 72, 83, 88, 90, 95]

# .sort(reverse=True) — sort descending
scores.sort(reverse=True)
print(scores)    # [95, 90, 88, 83, 72, 61]

# .reverse() — reverse the order of the list in place
scores.reverse()
print(scores)    # [61, 72, 83, 88, 90, 95]

# .index(value) — return the index of the first occurrence of a value
print(scores.index(88))    # 3

# .count(value) — count how many times a value appears
data = [1, 2, 2, 3, 2, 4, 1]
print(data.count(2))    # 3
```

> **In-place vs. returning a new value:** A common mistake is writing `my_list = my_list.sort()`. The `.sort()` method modifies the list in place and returns `None` — so this line would replace your list with `None`. If you need a sorted copy without modifying the original, use the built-in `sorted()` function instead: `sorted_copy = sorted(my_list)`.

---

### 3.2 List Operations for Data Work

Beyond the methods attached to list objects, Python provides several built-in functions and patterns that make lists powerful tools for data analysis.

#### Built-In Functions for Lists

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

print(len(monthly_sales))   # 12  — number of elements
print(sum(monthly_sales))   # 636050 — total of all elements
print(min(monthly_sales))   # 38750  — smallest value
print(max(monthly_sales))   # 71500  — largest value

# Computing the mean manually
mean_sales = sum(monthly_sales) / len(monthly_sales)
print(f"Mean monthly sales: ${mean_sales:,.2f}")
# Mean monthly sales: $53,004.17
```

#### Membership Testing with `in`

The `in` operator checks whether a value exists anywhere in a list, returning `True` or `False`:

```python
active_regions = ["East", "West", "North"]
customer_region = "South"

if customer_region in active_regions:
    print("Region is active")
else:
    print("Region is not active")
# Region is not active

# The 'not in' operator is the inverse
print("South" not in active_regions)    # True
```

#### Iterating Over a List with `for`

A `for` loop steps through each element of a list one at a time, executing a block of code for each one. This is the most fundamental pattern for processing a collection of values:

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]
target = 50000

for sale in monthly_sales:
    if sale >= target:
        print(f"${sale:,.0f} — above target")
    else:
        print(f"${sale:,.0f} — below target")
```

Output:
```
$42,300 — below target
$38,750 — below target
$51,200 — above target
$49,800 — below target
$53,100 — above target
...
```

When you need both the index position and the value, use `enumerate()`:

```python
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

for i, sale in enumerate(monthly_sales):
    print(f"{months[i]}: ${sale:,.0f}")
```

Output:
```
Jan: $42,300
Feb: $38,750
Mar: $51,200
...
```

`enumerate()` returns pairs of `(index, value)` on each iteration. Assigning them to two variables (`i, sale`) in the loop header is called **unpacking** — the same concept applies to tuples, which we cover in section 3.3.

#### List Comprehensions

A **list comprehension** is a concise, readable way to build a new list by applying an expression to each element of an existing list, optionally filtering elements as well. It is one of the most distinctly Pythonic patterns you will encounter, and it appears constantly in data science code.

The basic syntax is:

```python
new_list = [expression for item in iterable]
```

And with an optional filter condition:

```python
new_list = [expression for item in iterable if condition]
```

Compare the loop approach with the comprehension approach for the same task:

```python
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

# Loop approach: collect sales above $50,000
high_months_loop = []
for sale in monthly_sales:
    if sale >= 50000:
        high_months_loop.append(sale)

# Comprehension approach: same result, one line
high_months_comp = [sale for sale in monthly_sales if sale >= 50000]

print(high_months_loop)   # [51200, 53100, 61200, 58900, 52400, 63800, 71500]
print(high_months_comp)   # [51200, 53100, 61200, 58900, 52400, 63800, 71500]
```

List comprehensions can also transform values during collection:

```python
# Convert all sales to thousands (divide by 1000)
sales_in_thousands = [sale / 1000 for sale in monthly_sales]
print(sales_in_thousands)
# [42.3, 38.75, 51.2, 49.8, 53.1, 47.6, 61.2, 58.9, 45.3, 52.4, 63.8, 71.5]

# Apply a 5% bonus to any month above target
target = 50000
adjusted_sales = [
    sale * 1.05 if sale >= target else sale
    for sale in monthly_sales
]
```

The last example uses an **inline conditional expression** (sometimes called a ternary expression): `value_if_true if condition else value_if_false`. It is the compact equivalent of an if/else inside a comprehension.

List comprehensions are an important pattern to master because Pandas uses a very similar syntax for column operations. The habit of thinking "apply this transformation to every element" is exactly the mindset you need for vectorized data operations.

---

### 3.3 Tuples

A **tuple** is an ordered, **immutable** collection of values. It looks like a list but uses parentheses instead of square brackets, and — crucially — it cannot be changed after it is created.

```python
# A tuple of coordinates
location = (44.6488, -63.5752)    # Halifax, Nova Scotia

# A tuple of column names
column_names = ("customer_id", "region", "revenue", "is_active")

# A single-element tuple requires a trailing comma
single = (42,)    # Without the comma, Python reads this as just (42) — an integer
```

#### Why Immutability Matters

The fact that tuples cannot be changed is not a limitation — it is a guarantee. When you pass a tuple to a function or store it as a dictionary key, you know it cannot be accidentally modified. This makes tuples appropriate for values that should be fixed: coordinate pairs, database primary keys, column name definitions, configuration settings.

```python
location = (44.6488, -63.5752)

# Attempting to change a tuple raises a TypeError
location[0] = 45.0    # TypeError: 'tuple' object does not support item assignment
```

#### Indexing and Slicing Tuples

Tuples support the same indexing and slicing syntax as lists:

```python
column_names = ("customer_id", "region", "revenue", "is_active")

print(column_names[0])     # "customer_id"
print(column_names[-1])    # "is_active"
print(column_names[1:3])   # ("region", "revenue")
```

#### Unpacking Tuples

**Tuple unpacking** assigns each element of a tuple to a separate variable in a single statement. It is clean, readable, and used throughout Python data science code:

```python
location = (44.6488, -63.5752)

# Unpack into named variables
latitude, longitude = location
print(f"Latitude:  {latitude}")
print(f"Longitude: {longitude}")
```

This is the same mechanism at work when you write `for i, value in enumerate(my_list)` — `enumerate()` returns tuples of `(index, value)`, and you unpack them directly in the loop header.

Unpacking also works with function return values. Functions often return multiple values as a tuple, and unpacking lets you capture each one cleanly:

```python
def sales_stats(data):
    """Return the min, max, and mean of a list of sales figures."""
    return min(data), max(data), sum(data) / len(data)

monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

low, high, mean = sales_stats(monthly_sales)
print(f"Low:  ${low:,.0f}")
print(f"High: ${high:,.0f}")
print(f"Mean: ${mean:,.2f}")
```

#### Where You Will See Tuples in Data Science

Tuples appear frequently in scikit-learn and Pandas in ways that initially surprise new users:

- `DataFrame.shape` returns a tuple: `(rows, columns)` — e.g., `(1000, 8)`
- `train_test_split()` in scikit-learn returns a tuple of four arrays
- Pandas `.groupby()` iteration yields `(group_name, dataframe)` tuples
- Feature importance arrays in scikit-learn are often paired with feature names as tuples

When you see a tuple in those contexts, you now know what to do with it.

---

### 3.4 Dictionaries

A **dictionary** is an unordered collection of **key-value pairs**. Where a list stores values by position (index 0, 1, 2...), a dictionary stores values by name (a key you define). This makes it ideal for representing structured records, lookup tables, and any situation where you want to retrieve a value by label rather than by position.

Think of a dictionary as a single row of a spreadsheet: the column headers are the keys, and the cell values are the values.

#### Creating a Dictionary

A dictionary is defined with curly braces `{}`, with key-value pairs separated by colons and pairs separated by commas:

```python
# A single customer record as a dictionary
customer = {
    "customer_id":   10482,
    "name":          "Sandra Okonkwo",
    "region":        "East",
    "annual_spend":  14320.75,
    "is_active":     True
}
```

Keys are almost always strings in data work (though any immutable type can be a key). Values can be any Python type.

#### Accessing Values

Access a value by its key using square bracket notation:

```python
print(customer["name"])          # "Sandra Okonkwo"
print(customer["annual_spend"])  # 14320.75
print(customer["is_active"])     # True
```

Accessing a key that does not exist raises a `KeyError`. To avoid this, use the `.get()` method, which returns `None` (or a default you specify) if the key is not found:

```python
print(customer.get("email"))              # None — key doesn't exist, no error
print(customer.get("email", "Unknown"))   # "Unknown" — custom default
```

Using `.get()` defensively is good practice when working with data from external sources where keys may be missing.

#### Adding, Updating, and Deleting Entries

```python
customer = {
    "customer_id":  10482,
    "name":         "Sandra Okonkwo",
    "region":       "East",
    "annual_spend": 14320.75,
    "is_active":    True
}

# Add a new key-value pair
customer["loyalty_tier"] = "Gold"

# Update an existing value
customer["annual_spend"] = 16800.00

# Delete a key-value pair
del customer["loyalty_tier"]

# Check if a key exists
print("email" in customer)      # False
print("region" in customer)     # True
```

#### Iterating Over Dictionaries

Dictionaries provide three iteration methods that are used constantly in data processing:

```python
customer = {
    "customer_id":  10482,
    "name":         "Sandra Okonkwo",
    "region":       "East",
    "annual_spend": 14320.75,
    "is_active":    True
}

# Iterate over keys (default behaviour)
for key in customer:
    print(key)
# customer_id, name, region, annual_spend, is_active

# .keys() — explicitly iterate over keys
for key in customer.keys():
    print(key)

# .values() — iterate over values only
for value in customer.values():
    print(value)

# .items() — iterate over (key, value) pairs — the most useful pattern
for key, value in customer.items():
    print(f"{key}: {value}")
# customer_id: 10482
# name: Sandra Okonkwo
# region: East
# annual_spend: 14320.75
# is_active: True
```

The `.items()` pattern — unpacking key-value pairs in a loop — is the one you will use most frequently when processing dictionary-structured data.

#### A List of Dictionaries: The Row-Based Data Model

A single dictionary represents one record. A **list of dictionaries** represents a table — the same structure used internally when building a Pandas DataFrame from scratch:

```python
customers = [
    {"customer_id": 10482, "name": "Sandra Okonkwo",  "region": "East",  "spend": 14320.75},
    {"customer_id": 10483, "name": "James Thornton",  "region": "West",  "spend":  9450.00},
    {"customer_id": 10484, "name": "Priya Mehta",     "region": "East",  "spend": 22100.50},
    {"customer_id": 10485, "name": "Carlos Reyes",    "region": "North", "spend":  6875.25},
]

# Total spend across all customers
total_spend = sum(c["spend"] for c in customers)
print(f"Total spend: ${total_spend:,.2f}")
# Total spend: $52,746.50

# Filter customers from the East region
east_customers = [c for c in customers if c["region"] == "East"]
for c in east_customers:
    print(f"{c['name']}: ${c['spend']:,.2f}")
# Sandra Okonkwo: $14,320.75
# Priya Mehta: $22,100.50
```

This pattern — a list of dictionaries, processed with list comprehensions — is essentially what Pandas does internally when you load a CSV file. When you call `pd.DataFrame(customers)` in Section 2, Python will take exactly this structure and convert it into a DataFrame. Understanding the raw structure first makes the Pandas API feel natural rather than magical.

#### Dictionaries as Lookup Tables

Another common dictionary pattern is using one as a mapping between codes and labels — the equivalent of a `VLOOKUP` in Excel:

```python
# Map region codes to full region names
region_lookup = {
    "E":  "East",
    "W":  "West",
    "N":  "North",
    "S":  "South",
    "CE": "Central East",
    "CW": "Central West"
}

# Data with abbreviated codes
transactions = [
    {"id": 1001, "region_code": "E",  "amount": 4800},
    {"id": 1002, "region_code": "CW", "amount": 3200},
    {"id": 1003, "region_code": "N",  "amount": 7100},
]

# Enrich each record with the full region name
for t in transactions:
    t["region"] = region_lookup.get(t["region_code"], "Unknown")
    print(f"Transaction {t['id']}: {t['region']} — ${t['amount']:,}")
# Transaction 1001: East — $4,800
# Transaction 1002: Central West — $3,200
# Transaction 1003: North — $7,100
```

In Section 4, you will do this kind of lookup at scale using Pandas `.map()` — which accepts a dictionary as input, using exactly this structure.

---

### 3.5 Sets

A **set** is an unordered collection of **unique** values. It has no index, no guaranteed order, and no duplicates — any value added to a set that already exists there is simply ignored. Sets are the least used of the four collection types in everyday analysis, but they solve a specific and common problem with elegance: finding unique values and comparing two collections.

#### Creating a Set

A set is defined with curly braces `{}`, but without key-value pairs (which would make it a dictionary):

```python
# A set of unique region names
regions = {"East", "West", "North", "South", "East", "West"}
print(regions)
# {'North', 'South', 'East', 'West'}  — duplicates removed automatically
```

Note that the output order may differ from the input order — sets are unordered. Do not rely on a set to maintain any particular sequence.

To create an empty set, use `set()` — not `{}`, which creates an empty dictionary:

```python
empty_set  = set()      # Correct
empty_dict = {}         # This is an empty dictionary, not a set
```

Converting a list to a set is one of the fastest ways to find unique values:

```python
regions_with_duplicates = ["East", "West", "East", "North", "West", "East", "South"]
unique_regions = set(regions_with_duplicates)
print(unique_regions)
# {'North', 'South', 'East', 'West'}

# If you need the result as a sorted list
unique_sorted = sorted(unique_regions)
print(unique_sorted)
# ['East', 'North', 'South', 'West']
```

#### Membership Testing

Sets are significantly faster than lists for membership testing, especially on large collections. Checking `value in my_set` is nearly instant regardless of the set size, while `value in my_list` has to scan the entire list:

```python
valid_regions = {"East", "West", "North", "South"}
customer_region = "Central"

if customer_region not in valid_regions:
    print(f"Warning: '{customer_region}' is not a recognized region")
# Warning: 'Central' is not a recognized region
```

#### Set Operations

Sets support mathematical set operations that are directly useful for data comparison tasks:

```python
# Customers who purchased in January
jan_customers = {10482, 10483, 10485, 10488, 10491}

# Customers who purchased in February
feb_customers = {10483, 10484, 10488, 10492, 10495}

# Union: customers who purchased in EITHER month
all_customers = jan_customers | feb_customers
print(all_customers)
# {10482, 10483, 10484, 10485, 10488, 10491, 10492, 10495}

# Intersection: customers who purchased in BOTH months
repeat_customers = jan_customers & feb_customers
print(repeat_customers)
# {10483, 10488}

# Difference: customers who purchased in January but NOT February
jan_only = jan_customers - feb_customers
print(jan_only)
# {10482, 10485, 10491}

# Symmetric difference: customers who purchased in ONE month but NOT BOTH
exclusive_customers = jan_customers ^ feb_customers
print(exclusive_customers)
# {10482, 10484, 10485, 10491, 10492, 10495}
```

These operations have direct analytical interpretations:

| Set operation | Analytical meaning |
|---|---|
| Union (`\|`) | All unique customers across both periods |
| Intersection (`&`) | Repeat customers — appeared in both periods |
| Difference (`-`) | Customers lost from one period to the next |
| Symmetric difference (`^`) | Customers unique to one period (not repeats) |

In Section 4, you will perform these kinds of comparisons at scale using Pandas merge operations and index comparisons. The set operations here are the conceptual foundation.

#### A Practical Set Example: Data Quality Checking

One of the most common uses of sets in data cleaning is checking whether the values in a column conform to an expected set of valid options:

```python
# Expected valid values for the status column
valid_statuses = {"Active", "Inactive", "Pending", "Suspended"}

# Status values found in the dataset
observed_statuses = {"Active", "inactive", "PENDING", "Cancelled", "Active", "Pending"}

# Which observed values are NOT in the valid set?
unexpected = observed_statuses - valid_statuses
print(f"Unexpected status values: {unexpected}")
# Unexpected status values: {'inactive', 'PENDING', 'Cancelled'}

# Which valid statuses are missing entirely from the data?
missing = valid_statuses - observed_statuses
print(f"Valid statuses not present in data: {missing}")
# Valid statuses not present in data: {'Suspended'}
```

This pattern — comparing observed values against an expected set — is a practical data quality check that you will use in every real-world cleaning project.

---

### Putting It All Together: A Mini Data Pipeline

To close the chapter, here is a short end-to-end example that uses all four collection types together, processing a small dataset in a way that previews the analytical pipeline you will build with Pandas in Sections 2 through 4.

```python
# Raw transaction data: a list of dictionaries
transactions = [
    {"id": 1001, "customer": "Sandra Okonkwo",  "region": "E",  "amount": 4800.00, "status": "Complete"},
    {"id": 1002, "customer": "James Thornton",   "region": "W",  "amount": 3200.00, "status": "Complete"},
    {"id": 1003, "customer": "Priya Mehta",      "region": "E",  "amount": 7100.00, "status": "Pending"},
    {"id": 1004, "customer": "Carlos Reyes",     "region": "N",  "amount": 1950.00, "status": "Complete"},
    {"id": 1005, "customer": "Sandra Okonkwo",   "region": "E",  "amount": 2300.00, "status": "Complete"},
    {"id": 1006, "customer": "Aisha Nakamura",   "region": "S",  "amount": 8800.00, "status": "Cancelled"},
    {"id": 1007, "customer": "James Thornton",   "region": "W",  "amount": 5600.00, "status": "Complete"},
]

# Lookup table: region codes to region names (dictionary)
region_lookup = {"E": "East", "W": "West", "N": "North", "S": "South"}

# Valid statuses for analysis (set)
billable_statuses = {"Complete"}

# Step 1: Enrich with full region name and filter to billable only
billable = [
    {**t, "region_name": region_lookup.get(t["region"], "Unknown")}
    for t in transactions
    if t["status"] in billable_statuses
]

# Step 2: Compute total and average amount for billable transactions
amounts = [t["amount"] for t in billable]
total   = sum(amounts)
average = total / len(amounts)

# Step 3: Find unique customers who made billable purchases (set)
unique_customers = set(t["customer"] for t in billable)

# Step 4: Revenue by region (dictionary as accumulator)
revenue_by_region = {}
for t in billable:
    region = t["region_name"]
    revenue_by_region[region] = revenue_by_region.get(region, 0) + t["amount"]

# Step 5: Report
print("=" * 40)
print("  TRANSACTION SUMMARY (Billable Only)")
print("=" * 40)
print(f"Transactions:      {len(billable)}")
print(f"Unique customers:  {len(unique_customers)}")
print(f"Total revenue:     ${total:,.2f}")
print(f"Average per txn:   ${average:,.2f}")
print()
print("Revenue by Region:")
for region, rev in sorted(revenue_by_region.items()):
    print(f"  {region:<8} ${rev:,.2f}")
print("=" * 40)
```

Output:
```
========================================
  TRANSACTION SUMMARY (Billable Only)
========================================
Transactions:      5
Unique customers:  3
Total revenue:     $17,850.00
Average per txn:   $3,570.00

Revenue by Region:
  East     $7,100.00
  North    $1,950.00
  West     $8,800.00
========================================
```

Notice what each collection type contributed:
- **List of dictionaries** — the raw data structure
- **Dictionary** — the region code lookup
- **Set** — filtering by valid status; counting unique customers
- **List comprehension** — building the filtered dataset and extracting amounts
- **Dictionary as accumulator** — grouping revenue by region

This is the shape of nearly every data pipeline: load, enrich, filter, aggregate, report. In Section 3, Pandas will handle all of this in a handful of lines. But you now understand what it is doing underneath.

---

### Chapter Summary

In this chapter, you have built a working understanding of Python's four core collection types:

- **Lists** are ordered and mutable. They are indexed by position, sliceable, and iterable. They are the primary structure for holding a sequence of data values, and list comprehensions provide a concise, powerful way to filter and transform them.
- **Tuples** are ordered and immutable. They represent fixed structures — coordinates, column name definitions, function return values. Tuple unpacking is a clean, readable pattern for assigning multiple values at once.
- **Dictionaries** store key-value pairs. They represent records (a row of data), lookup tables (a VLOOKUP), and accumulators (grouped totals). A list of dictionaries is the raw form of a tabular dataset.
- **Sets** store unique values without order. They excel at membership testing, deduplication, and comparing two collections with union, intersection, and difference operations.

Understanding how these types relate to Pandas is the central theme of this chapter. A Pandas Series is a list with labels. A Pandas DataFrame row is a dictionary. Pandas boolean indexing uses lists of booleans. Pandas categorical handling uses set-like unique value detection. The fluency you have built here will make the transition to Pandas in Section 2 feel like an upgrade rather than a completely new language.

---

### Key Terms

**List** — An ordered, mutable collection of values, indexed by position. Defined with square brackets `[]`.

**Index** — The position of an element in a list or tuple, starting at `0` for the first element.

**Slice** — A subset of a list or tuple, extracted using `[start:stop:step]` notation.

**Mutable** — A data structure that can be changed after creation. Lists and dictionaries are mutable.

**Immutable** — A data structure that cannot be changed after creation. Tuples and strings are immutable.

**Tuple** — An ordered, immutable collection of values. Defined with parentheses `()`.

**Tuple unpacking** — Assigning each element of a tuple to a separate variable in a single statement.

**Dictionary** — A collection of key-value pairs, accessed by key rather than by position. Defined with curly braces `{}` and colons.

**Key** — The label used to access a value in a dictionary. Usually a string in data work.

**Set** — An unordered collection of unique values. Supports mathematical set operations. Defined with curly braces `{}` or the `set()` function.

**List comprehension** — A concise syntax for creating a new list by applying an expression to each element of an iterable, with an optional filter condition.

**Membership testing** — Using the `in` or `not in` operator to check whether a value exists in a collection.

---

### Review Questions

1. What is the index of the last element in a list of 20 items? How would you access it using negative indexing?
2. Explain the difference between `.append()` and `.extend()`. What happens if you use `.append()` with a list as the argument instead of `.extend()`?
3. Why is a tuple more appropriate than a list for storing the column names of a DataFrame? What property of tuples makes this a better choice?
4. A colleague writes `my_list = my_list.sort()` and then finds that `my_list` is `None`. Explain what went wrong and how to fix it.
5. A dictionary is described as "the row-based data model" in this chapter. Explain what this means and how it connects to the structure of a Pandas DataFrame.
6. You have two sets: `set_a = {1, 2, 3, 4, 5}` and `set_b = {4, 5, 6, 7, 8}`. Without running the code, determine the result of `set_a & set_b`, `set_a | set_b`, and `set_a - set_b`.

---

### Exercises

**Exercise 3.1 — List Indexing and Slicing**

Given the following list of quarterly revenues:

```python
quarterly_revenue = [128400, 143200, 167800, 189600,
                     201400, 185300, 198700, 212000,
                     224500, 231800, 218900, 245600]
```

Without using loops, use indexing and slicing to:
1. Print the revenue for the third quarter of the second year (index 6)
2. Print the revenues for the entire first year (first 4 values)
3. Print the revenues for the entire second year (next 4 values)
4. Print the last three values
5. Print every other value starting from the first

**Exercise 3.2 — List Comprehensions**

Using the `quarterly_revenue` list from Exercise 3.1, write list comprehensions to create:
1. A list of revenues that exceed $200,000
2. A list of revenues converted to millions (divided by 1,000,000), rounded to 2 decimal places
3. A list of labels in the format `"Q1: $128,400"`, `"Q2: $143,200"`, etc. (you will need to generate the quarter labels — think about how to use `enumerate()`)

**Exercise 3.3 — Tuple Unpacking**

Write a function called `describe_list` that takes a list of numeric values and returns a tuple containing four values: the minimum, maximum, mean, and count. Then call the function on the `quarterly_revenue` list and unpack the result into four separate variables. Print each one with an appropriate label and formatting.

**Exercise 3.4 — Dictionary Operations**

Create a dictionary representing a product with at least six fields: product ID, name, category, unit price, units in stock, and whether it is currently active. Then:

1. Print each field and its value using `.items()`
2. Add a new field for the total inventory value (unit price × units in stock)
3. Update the unit price by applying a 10% increase
4. Write a boolean expression that checks whether the product is active AND has more than 50 units in stock AND is in the "Electronics" category (use your own values to make this evaluate to `True`)

**Exercise 3.5 — Set Operations for Data Quality**

You are auditing a dataset of customer records. The dataset contains a `country` field that should only contain values from the following approved list:

```python
approved_countries = {"Canada", "United States", "Mexico", "United Kingdom", "Australia"}
```

The following countries were found in the data:

```python
found_in_data = {"Canada", "canada", "United States", "UK", "Australia",
                 "New Zealand", "United Kingdom", "MEXICO"}
```

Using set operations:
1. Find which values in the data are NOT in the approved list (these need cleaning)
2. Find which approved countries are NOT represented in the data at all
3. Find which values appear in both the data and the approved list (already clean)
4. Print a short data quality report summarizing all three findings

**Exercise 3.6 — Building a Sales Report from a List of Dictionaries**

You are given the following sales data:

```python
sales_records = [
    {"rep": "Alice",   "region": "East",  "product": "Laptop",  "qty": 3,  "unit_price": 1299.99},
    {"rep": "Bob",     "region": "West",  "product": "Monitor", "qty": 5,  "unit_price":  449.99},
    {"rep": "Alice",   "region": "East",  "product": "Monitor", "qty": 2,  "unit_price":  449.99},
    {"rep": "Carol",   "region": "North", "product": "Laptop",  "qty": 1,  "unit_price": 1299.99},
    {"rep": "Bob",     "region": "West",  "product": "Laptop",  "qty": 4,  "unit_price": 1299.99},
    {"rep": "Carol",   "region": "North", "product": "Keyboard","qty": 10, "unit_price":   89.99},
    {"rep": "Alice",   "region": "East",  "product": "Keyboard","qty": 7,  "unit_price":   89.99},
]
```

Without using Pandas, write code to:
1. Add a `total_sale` field to each record (qty × unit_price)
2. Compute and print total revenue across all records
3. Find the unique set of sales reps and products
4. Compute total revenue per sales rep using a dictionary accumulator
5. Print a formatted report showing each rep's total revenue, sorted from highest to lowest

---

### Challenge Problem

**Exercise 3.7 — Frequency Distribution**

A frequency distribution counts how many times each unique value appears in a dataset. It is one of the most common first steps in exploratory data analysis — in Section 2, you will do this with `pandas.Series.value_counts()`. For now, build it from scratch.

Given the following list of survey responses:

```python
responses = [
    "Satisfied", "Very Satisfied", "Neutral", "Dissatisfied", "Satisfied",
    "Very Satisfied", "Satisfied", "Very Dissatisfied", "Neutral", "Satisfied",
    "Dissatisfied", "Very Satisfied", "Satisfied", "Neutral", "Very Satisfied",
    "Satisfied", "Dissatisfied", "Satisfied", "Very Satisfied", "Neutral"
]
```

Using only the collection types and operations from this chapter:

1. Compute the frequency of each unique response (how many times it appears)
2. Compute the relative frequency of each response (as a percentage of total responses)
3. Print a formatted frequency table sorted from most to least common, like this:

```
Response              Count    Percent
--------------------  -------  -------
Satisfied             7        35.0%
Very Satisfied        5        25.0%
Neutral               4        20.0%
Dissatisfied          3        15.0%
Very Dissatisfied     1         5.0%
```

*Hint: Use a dictionary to accumulate counts. Use `sorted()` with a key function to sort by count.*

---

> **Looking Ahead:** In Chapter 4, we cover control flow — the `if`, `for`, and `while` structures that let your code make decisions and repeat operations. You have already used `for` loops and `if` statements in this chapter. Chapter 4 gives you the full picture, including how to combine them, when to use `while` loops, and how to write control flow code that is clean and efficient. These are the last pure Python tools before we turn to the data science ecosystem in Section 2.

---

*Chapter 3 of 7 — Section 1: Python for Data Analysts*
*Next: Chapter 4 — Control Flow: Making Decisions with Data*
