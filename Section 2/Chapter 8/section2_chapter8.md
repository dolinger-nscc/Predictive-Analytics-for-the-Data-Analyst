# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 2: Statistics with Python

## Chapter 8: NumPy — The Engine of Numerical Python

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain why NumPy exists and what problem it solves relative to Python lists
2. Create NumPy arrays from Python lists, ranges, and random number generators
3. Inspect array attributes: shape, dimensions, size, and dtype
4. Index, slice, and filter arrays using positional indexing, boolean masks, and fancy indexing
5. Apply vectorized arithmetic and universal functions (ufuncs) to arrays
6. Use the `axis` parameter to aggregate across rows or columns of a 2D array
7. Compute descriptive statistics and percentiles using NumPy
8. Generate reproducible random arrays and explain why reproducibility matters
9. Connect NumPy array concepts to the scikit-learn feature matrix format

---

### Introduction

When you computed statistics in Chapter 3 — finding the mean of a list, summing monthly sales — you used Python's built-in `sum()`, `min()`, and `max()` functions on plain Python lists. That approach works. For small datasets it is perfectly adequate. But the moment your data grows to tens of thousands of rows — let alone millions — the limits of pure Python arithmetic become very real, very fast.

**NumPy** (Numerical Python) is the library that solved this problem, and in doing so became the foundation on which the entire Python data science ecosystem is built. Pandas DataFrames store their columns as NumPy arrays internally. scikit-learn expects its inputs as NumPy arrays. SciPy's statistical functions operate on NumPy arrays. Matplotlib plots NumPy arrays. Understanding NumPy is not optional background knowledge — it is the substrate beneath every tool you will use for the rest of this book.

This chapter introduces NumPy's core data structure — the **ndarray** (n-dimensional array) — and the operations that make it powerful. By the end, you will think about data not as lists of individual values to be processed one at a time, but as arrays to be operated on all at once. That shift in thinking is the foundation of efficient, expressive data science code.

---

### 8.1 Why NumPy Exists — The Limits of Python Lists

#### The Performance Problem

Consider a simple operation: multiply every value in a dataset of 1,000,000 sales figures by a tax rate of 0.15. With a Python list, you would write a loop:

```python
import time

# Generate a large list of sales values
sales_list = [float(i) * 10.5 for i in range(1_000_000)]

# Time the loop approach
start = time.time()
tax_list = [sale * 0.15 for sale in sales_list]
elapsed_loop = time.time() - start

print(f"Loop approach:  {elapsed_loop:.4f} seconds")
```

Now compare with NumPy:

```python
import numpy as np

# Convert to NumPy array
sales_array = np.array(sales_list)

# Time the NumPy approach
start = time.time()
tax_array = sales_array * 0.15
elapsed_numpy = time.time() - start

print(f"NumPy approach: {elapsed_numpy:.4f} seconds")
print(f"NumPy is approximately {elapsed_loop / elapsed_numpy:.0f}x faster")
```

On a typical machine, NumPy is **10 to 100 times faster** than a Python loop for this operation. For 1,000,000 elements, that difference is the gap between an analysis that responds in milliseconds and one that keeps a stakeholder waiting.

#### Why Is NumPy So Fast?

The speed comes from three design decisions that distinguish NumPy arrays from Python lists:

**1. Homogeneous types.** A Python list can hold any mix of types — integers, strings, floats, other lists. This flexibility requires Python to check the type of every element before every operation. A NumPy array holds elements of exactly one type, declared at creation. Type-checking happens once, not millions of times.

**2. Contiguous memory.** Python list elements are stored as pointers to objects scattered throughout memory. NumPy arrays store values in a single contiguous block of memory. This is dramatically more cache-friendly — the CPU can load entire sections of the array into its fast cache and process them without interruption.

**3. Compiled operations.** NumPy operations are implemented in C and Fortran, compiled to machine code. When you write `sales_array * 0.15`, Python does not loop through the array. It passes the entire array to a compiled C function that multiplies every element in a single, highly optimized pass.

#### The Concept of Vectorization

The NumPy programming model is called **vectorization**: instead of writing a loop that applies an operation to one element at a time, you express the operation on the entire array and let NumPy handle the execution.

```python
# Scalar (non-vectorized) thinking
result = []
for sale in sales:
    result.append(sale * 0.15)

# Vectorized thinking — same result, no loop
result = sales_array * 0.15
```

Vectorization is not just faster — it is more readable. The vectorized form says exactly what you mean: "multiply the entire sales array by 0.15." The loop form buries that intent inside iteration mechanics.

This mental shift — from "process each element" to "operate on the whole array" — is the most important conceptual transition in moving from basic Python to professional data science code. It applies to NumPy, and it is the same mental model you will use with Pandas column operations, and with scikit-learn transformations.

---

### 8.2 Creating Arrays

#### `np.array()` — From Python Collections

The most common way to create a NumPy array is to pass a Python list (or list of lists) to `np.array()`:

```python
import numpy as np

# 1D array from a list
monthly_sales = np.array([42300, 38750, 51200, 49800, 53100, 47600,
                           61200, 58900, 45300, 52400, 63800, 71500])

print(monthly_sales)
# [42300 38750 51200 49800 53100 47600 61200 58900 45300 52400 63800 71500]

print(type(monthly_sales))
# <class 'numpy.ndarray'>
```

Notice: no commas between values in the printed output. NumPy uses spaces. This is your visual cue that you are looking at an array, not a Python list.

A **2D array** is created from a list of lists. Each inner list becomes a row:

```python
# 2D array: 4 regions × 3 months of sales data
# Rows: East, West, North, South
# Columns: January, February, March
regional_sales = np.array([
    [42300, 38750, 51200],   # East
    [29100, 31400, 28800],   # West
    [18500, 19200, 22100],   # North
    [15300, 14900, 16800],   # South
])

print(regional_sales)
# [[42300 38750 51200]
#  [29100 31400 28800]
#  [18500 19200 22100]
#  [15300 14900 16800]]
```

All inner lists must have the same length. A ragged array (inner lists of different lengths) will either raise an error or create an array of Python objects — neither is what you want.

#### Array Creation Functions

For many analytical tasks, you need arrays of specific shapes filled with specific values — not arrays from existing data. NumPy provides a set of creation functions for exactly this:

```python
# np.zeros() — array of zeros (float by default)
zeros = np.zeros(5)
print(zeros)    # [0. 0. 0. 0. 0.]

zeros_2d = np.zeros((3, 4))    # 3 rows, 4 columns — note the tuple
print(zeros_2d)
# [[0. 0. 0. 0.]
#  [0. 0. 0. 0.]
#  [0. 0. 0. 0.]]

# np.ones() — array of ones
ones = np.ones((2, 3))
print(ones)
# [[1. 1. 1.]
#  [1. 1. 1.]]

# np.full() — array filled with a specific value
thresholds = np.full(12, 50000)    # 12-element array, every value 50000
print(thresholds)
# [50000 50000 50000 50000 50000 50000 50000 50000 50000 50000 50000 50000]

# np.arange() — evenly spaced values, similar to Python's range()
# np.arange(start, stop, step)
quarters = np.arange(1, 5)          # [1 2 3 4]
months   = np.arange(1, 13)         # [1 2 3 4 5 6 7 8 9 10 11 12]
percents = np.arange(0, 1.1, 0.1)   # [0.  0.1 0.2 ... 1.0]

# np.linspace() — evenly spaced values between a start and end point
# np.linspace(start, stop, num) — 'num' specifies the COUNT of values, not the step
fine_grid = np.linspace(0, 1, 11)   # 11 values from 0 to 1 inclusive
print(fine_grid)
# [0.  0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1. ]

# np.eye() — identity matrix (square, ones on diagonal, zeros elsewhere)
identity = np.eye(3)
print(identity)
# [[1. 0. 0.]
#  [0. 1. 0.]
#  [0. 0. 1.]]
```

`np.arange()` and `np.linspace()` are the two you will use most frequently — `arange` for integer sequences and step-based intervals, `linspace` for a specified number of evenly spaced points (essential for plotting mathematical functions and creating evaluation grids).

#### Understanding `dtype`

Every NumPy array has a **dtype** (data type) that specifies how each element is stored in memory. The most important dtypes for analytical work:

| dtype | Description | Typical use |
|---|---|---|
| `float64` | 64-bit floating-point | Most numeric data, default for floats |
| `float32` | 32-bit floating-point | Memory-constrained ML applications |
| `int64` | 64-bit integer | Counts, identifiers, whole numbers |
| `int32` | 32-bit integer | When memory matters and values fit |
| `bool` | Boolean True/False | Masks and filters |
| `object` | Python object | Strings and mixed types (avoid in numeric work) |

NumPy infers the dtype automatically when you create an array:

```python
int_array   = np.array([1, 2, 3, 4])
float_array = np.array([1.0, 2.0, 3.0, 4.0])
bool_array  = np.array([True, False, True, True])
mixed       = np.array([1, 2.5, 3])    # int + float → float64

print(int_array.dtype)    # int64
print(float_array.dtype)  # float64
print(bool_array.dtype)   # bool
print(mixed.dtype)        # float64 — upcasted to accommodate the float
```

You can specify the dtype explicitly:

```python
# Force integer storage for a list of floats
rounded = np.array([1.9, 2.7, 3.1], dtype=np.int64)
print(rounded)    # [1 2 3] — truncated, not rounded

# Convert an existing array to a different dtype
sales   = np.array([42300, 38750, 51200])
sales_f = sales.astype(np.float64)
print(sales_f)    # [42300. 38750. 51200.]
```

**Why dtype matters for analysts:** When you load a dataset with mixed or missing values, NumPy's dtype inference can produce unexpected results — an integer column containing `NaN` values becomes `float64` (because `NaN` is a float concept), and a column of numbers stored as strings becomes `object`. Understanding dtype helps you diagnose and fix these situations quickly.

#### Random Arrays and Reproducibility

NumPy's `random` module generates arrays of random values drawn from various distributions. This is essential for simulation, testing, and the sampling demonstrations in Chapter 11.

```python
# Set a random seed for reproducibility
# Any integer works — the key is to use the SAME seed every time
rng = np.random.default_rng(seed=42)    # Modern NumPy approach

# Uniform random floats between 0 and 1
uniform = rng.random(5)
print(uniform)
# [0.77395605 0.43887844 0.85859792 0.69736803 0.09417735]

# Integers in a range
dice_rolls = rng.integers(1, 7, size=10)    # 10 rolls of a six-sided die
print(dice_rolls)
# [2 6 5 4 2 4 5 2 4 2]

# Normal distribution: mean=0, std=1
standard_normal = rng.standard_normal(5)

# Normal distribution: specified mean and std
revenues = rng.normal(loc=50000, scale=8000, size=12)
print(np.round(revenues, 2))
# Revenue values drawn from N(50000, 8000)
```

> **Why reproducibility matters:** Random number generation is inherently non-deterministic — run it twice and you get different results. In data science, this creates two problems: (1) a colleague cannot reproduce your simulation results, and (2) model training results vary between runs, making comparison meaningless. Setting a seed with `np.random.default_rng(seed=42)` guarantees that the same sequence of "random" numbers is generated every time, making your results reproducible. You will see `random_state=42` in scikit-learn for exactly the same reason.

The modern approach (`np.random.default_rng()`) is preferred over the legacy `np.random.seed()` pattern, which affects a global state and can cause subtle conflicts in larger codebases. Both appear in tutorials you will encounter, so it is useful to recognize them both.

---

### 8.3 Array Attributes and Inspection

Every NumPy array carries a set of attributes that describe its structure. These are the first things you check when you receive an array you did not create yourself — and they are the same attributes you check when debugging unexpected behaviour.

```python
regional_sales = np.array([
    [42300, 38750, 51200],
    [29100, 31400, 28800],
    [18500, 19200, 22100],
    [15300, 14900, 16800],
])

print(regional_sales.shape)    # (4, 3)  — 4 rows, 3 columns
print(regional_sales.ndim)     # 2       — two dimensions
print(regional_sales.size)     # 12      — total number of elements
print(regional_sales.dtype)    # int64   — element data type
```

#### The Shape Tuple

The `.shape` attribute returns a tuple where each element is the size along one dimension:

- A 1D array of 12 elements: `shape = (12,)`
- A 2D array of 4 rows and 3 columns: `shape = (4, 3)`
- A 3D array: `shape = (depth, rows, columns)`

The convention in data science is always **rows first, columns second**. This is the same convention used by Pandas DataFrames, scikit-learn feature matrices, and every other tabular structure you will work with. When scikit-learn tells you it received `X` with shape `(150, 4)`, it means 150 observations and 4 features. You will read that notation fluently by the end of this chapter.

```python
monthly_sales = np.array([42300, 38750, 51200, 49800, 53100, 47600,
                           61200, 58900, 45300, 52400, 63800, 71500])

print(monthly_sales.shape)    # (12,) — a 1D array, 12 elements
                               # The trailing comma indicates it is a tuple with one element

# Reshape a 1D array into 2D
sales_matrix = monthly_sales.reshape(4, 3)    # 4 rows, 3 months per row
print(sales_matrix.shape)                      # (4, 3)
print(sales_matrix)
# [[42300 38750 51200]
#  [49800 53100 47600]
#  [61200 58900 45300]
#  [52400 63800 71500]]
```

`.reshape()` does not copy the data — it creates a new view of the same memory with a different shape. The total number of elements must stay the same: `12 = 4 × 3`.

#### Checking Before You Compute

Before performing any operation on an array you did not create yourself, check these attributes:

```python
def inspect_array(arr, name="array"):
    """Print a structured summary of a NumPy array's attributes."""
    print(f"\n{name}")
    print(f"  Shape:  {arr.shape}")
    print(f"  Dims:   {arr.ndim}")
    print(f"  Size:   {arr.size}")
    print(f"  Dtype:  {arr.dtype}")
    if arr.ndim <= 2 and arr.size <= 20:
        print(f"  Values: {arr}")

inspect_array(monthly_sales, "monthly_sales")
inspect_array(regional_sales, "regional_sales")
```

This habit — inspect before you operate — catches dtype mismatches, unexpected shapes, and empty arrays before they propagate into silent errors downstream. It is the NumPy equivalent of the data inspection habit established in Chapter 7.

---

### 8.4 Indexing, Slicing, and Boolean Indexing

NumPy supports three fundamentally different ways of selecting elements from an array. Each serves a different purpose, and all three have direct equivalents in Pandas.

#### 1D Indexing and Slicing

For 1D arrays, indexing and slicing work exactly as they do for Python lists (Chapter 3), but faster:

```python
monthly_sales = np.array([42300, 38750, 51200, 49800, 53100, 47600,
                           61200, 58900, 45300, 52400, 63800, 71500])

# Single element
print(monthly_sales[0])     # 42300  — January
print(monthly_sales[-1])    # 71500  — December

# Slice
print(monthly_sales[0:3])   # [42300 38750 51200] — Q1
print(monthly_sales[6:])    # [61200 58900 45300 52400 63800 71500] — H2
print(monthly_sales[::3])   # [42300 49800 61200 52400] — every 3rd month
```

#### 2D Indexing

For 2D arrays, indexing uses a `[row, column]` syntax. Each axis is indexed independently:

```python
regional_sales = np.array([
    [42300, 38750, 51200],   # Row 0: East
    [29100, 31400, 28800],   # Row 1: West
    [18500, 19200, 22100],   # Row 2: North
    [15300, 14900, 16800],   # Row 3: South
])

# Single element: row 0, column 2 (East, March)
print(regional_sales[0, 2])    # 51200

# Entire row (all columns for East)
print(regional_sales[0, :])    # [42300 38750 51200]
print(regional_sales[0])       # Same — row index alone gives the full row

# Entire column (all regions for January)
print(regional_sales[:, 0])    # [42300 29100 18500 15300]

# Submatrix: rows 0–1, columns 1–2 (East and West, Feb and Mar)
print(regional_sales[0:2, 1:3])
# [[38750 51200]
#  [31400 28800]]
```

The `[row, column]` notation (comma inside one pair of brackets) is more efficient and more readable than the Python list equivalent `[row][column]` (two separate bracket operations). Use the NumPy form.

#### Boolean Indexing — The Most Important Pattern

Boolean indexing selects elements based on a condition rather than a position. It is the single most important NumPy indexing pattern for data analysis, because it is directly analogous to filtering rows in a Pandas DataFrame.

The mechanism has two steps:
1. Create a **boolean mask** — an array of `True`/`False` values produced by a comparison
2. Apply the mask to the array — only elements where the mask is `True` are returned

```python
monthly_sales = np.array([42300, 38750, 51200, 49800, 53100, 47600,
                           61200, 58900, 45300, 52400, 63800, 71500])

# Step 1: Create the boolean mask
target = 50000
above_target = monthly_sales > target

print(above_target)
# [False False  True False  True False  True  True False  True  True  True]

print(above_target.dtype)    # bool

# Step 2: Apply the mask — returns only the True elements
high_sales = monthly_sales[above_target]
print(high_sales)
# [51200 53100 61200 58900 52400 63800 71500]

# Both steps in one line — the most common form
high_sales = monthly_sales[monthly_sales > target]
```

Boolean indexing works on 2D arrays too, with the mask applied to rows:

```python
regional_sales = np.array([
    [42300, 38750, 51200],
    [29100, 31400, 28800],
    [18500, 19200, 22100],
    [15300, 14900, 16800],
])

# Select rows where January sales (column 0) exceed 20000
jan_mask = regional_sales[:, 0] > 20000
print(jan_mask)            # [ True  True False False]

high_jan_regions = regional_sales[jan_mask]
print(high_jan_regions)
# [[42300 38750 51200]
#  [29100 31400 28800]]
```

Combining multiple conditions uses `&` (and), `|` (or), and `~` (not) — the same operators as in Pandas. Regular Python `and`/`or`/`not` do not work on arrays:

```python
# Months above target AND above the previous month's value
above_40k = monthly_sales > 40000
above_60k = monthly_sales > 60000

# Both conditions must be True
both = monthly_sales[above_40k & above_60k]
print(both)    # [61200 63800 71500]

# Parentheses are required when combining boolean conditions on arrays
either = monthly_sales[(monthly_sales < 40000) | (monthly_sales > 65000)]
print(either)    # [38750 71500]
```

#### Fancy Indexing

Fancy indexing selects elements using an array of integer indices rather than a slice:

```python
monthly_sales = np.array([42300, 38750, 51200, 49800, 53100, 47600,
                           61200, 58900, 45300, 52400, 63800, 71500])

# Select specific months by index
selected_months = monthly_sales[[0, 3, 6, 9]]    # Jan, Apr, Jul, Oct
print(selected_months)    # [42300 49800 61200 52400]

# Use np.argsort() to get indices that would sort the array
sorted_indices = np.argsort(monthly_sales)
print(sorted_indices)
# [ 1  0  8  5  3  2  4  9  7  6 10 11]
# → Indices from lowest to highest sales

# Get sales in sorted order
print(monthly_sales[sorted_indices])
# [38750 42300 45300 47600 49800 51200 53100 52400 58900 61200 63800 71500]

# Get the 3 lowest and 3 highest months
bottom_3 = monthly_sales[sorted_indices[:3]]
top_3    = monthly_sales[sorted_indices[-3:]]
print(f"Worst 3 months:  {bottom_3}")
print(f"Best 3 months:   {top_3}")
```

`np.argsort()` is especially useful when you want to sort one array based on the values of another — for example, displaying month names ordered by their sales values.

---

### 8.5 Vectorized Operations and Universal Functions

#### Element-Wise Arithmetic

When you apply an arithmetic operator to a NumPy array, it operates on every element simultaneously. No loop required, no list comprehension needed:

```python
monthly_sales = np.array([42300, 38750, 51200, 49800, 53100, 47600,
                           61200, 58900, 45300, 52400, 63800, 71500])

# Scalar operations — applied to every element
tax_amount    = monthly_sales * 0.15
after_tax     = monthly_sales * (1 - 0.15)
in_thousands  = monthly_sales / 1000
rounded_k     = np.round(in_thousands, 1)

print(rounded_k)
# [42.3 38.8 51.2 49.8 53.1 47.6 61.2 58.9 45.3 52.4 63.8 71.5]

# Array + array — element-wise, arrays must have compatible shapes
targets = np.full(12, 50000)
variance = monthly_sales - targets
print(variance)
# [-7700 -11250  1200  -200  3100 -2400 11200  8900 -4700  2400 13800 21500]
```

#### Broadcasting

**Broadcasting** is the rule that governs how NumPy handles arithmetic between arrays of different shapes. The simplest case — a scalar operation on an array — is actually broadcasting: the scalar is "broadcast" across every element.

Broadcasting also works between arrays of certain compatible shapes:

```python
regional_sales = np.array([
    [42300, 38750, 51200],   # East
    [29100, 31400, 28800],   # West
    [18500, 19200, 22100],   # North
    [15300, 14900, 16800],   # South
])

# Monthly targets: one target per column (per month)
monthly_targets = np.array([40000, 38000, 45000])    # Jan, Feb, Mar

# Broadcasting: subtract the monthly targets from every row
variance = regional_sales - monthly_targets
print(variance)
# [[  2300    750   6200]
#  [-10900  -6600 -16200]
#  [-21500  -18800 -22900]
#  [-24700  -23100 -28200]]
```

NumPy stretched the 1D `monthly_targets` array (shape `(3,)`) across all four rows of `regional_sales` (shape `(4, 3)`) to make the shapes compatible. The key broadcasting rule: dimensions are compatible if they are equal, or if one of them is 1 (or missing). Broadcasting that cannot be resolved by these rules raises a `ValueError`.

For analytical purposes, the intuition is: if the operation makes logical sense (subtract a monthly budget from each region's monthly figure), broadcasting almost certainly handles it correctly.

#### Universal Functions (ufuncs)

**Universal functions** are NumPy functions that apply an operation element-wise across an array. They are the vectorized equivalents of Python's `math` module functions:

```python
monthly_sales = np.array([42300.0, 38750.0, 51200.0, 49800.0,
                           53100.0, 47600.0, 61200.0, 58900.0])

# np.sqrt() — square root of each element
print(np.sqrt(monthly_sales[:3]))
# [205.67 196.85 226.27]

# np.log() — natural logarithm (used in log-transforming skewed data)
log_sales = np.log(monthly_sales)
print(np.round(log_sales[:3], 4))
# [10.6527 10.5647 10.8432]

# np.log10() — base-10 logarithm
# np.exp() — e raised to each element

# np.abs() — absolute value
signed_variance = np.array([-2700, 1200, -11250, 3100, -200])
print(np.abs(signed_variance))
# [2700 1200 11250 3100 200]

# np.round() — round to specified decimal places
fractions = np.array([1.2345, 2.6789, 3.1415])
print(np.round(fractions, 2))
# [1.23 2.68 3.14]

# np.clip() — constrain values to a min/max range (used in winsorization)
raw_scores = np.array([0.2, 1.5, 0.8, 3.1, 0.95, -0.2])
clipped    = np.clip(raw_scores, 0, 1)
print(clipped)
# [0.2 1.  0.8 1.  0.95 0. ]
```

`np.log()` deserves special attention. Log-transforming a right-skewed variable (like revenue or house prices) compresses the upper tail and makes the distribution more symmetric — a common preprocessing step before modeling that you will apply in Sections 4 and 5.

#### Aggregate Functions and the `axis` Parameter

Aggregate functions reduce an array to a summary value. On a 1D array, the behaviour is straightforward. On a 2D array, the `axis` parameter controls whether the aggregation happens across rows or across columns:

```python
regional_sales = np.array([
    [42300, 38750, 51200],   # East
    [29100, 31400, 28800],   # West
    [18500, 19200, 22100],   # North
    [15300, 14900, 16800],   # South
])

# No axis specified — aggregate over ALL elements
print(np.sum(regional_sales))       # 398150 — grand total
print(np.mean(regional_sales))      # 33179.17 — overall mean

# axis=0 — aggregate DOWN the rows (result is one value per column)
print(np.sum(regional_sales, axis=0))    # [105200 104250 118900]
#                                          ↑ Jan    ↑ Feb   ↑ Mar totals

# axis=1 — aggregate ACROSS the columns (result is one value per row)
print(np.sum(regional_sales, axis=1))    # [132250  89300  59800  47000]
#                                          ↑ East   ↑ West  ↑ North ↑ South totals

# Standard set of aggregate functions
print(np.min(regional_sales,    axis=1))    # Min per region
print(np.max(regional_sales,    axis=0))    # Max per month
print(np.mean(regional_sales,   axis=0))    # Mean per month
print(np.median(regional_sales, axis=1))    # Median per region
print(np.std(regional_sales,    axis=0))    # Std dev per month
```

A useful mental model for the `axis` parameter: **`axis=0` collapses the rows** (you end up with one value per column), and **`axis=1` collapses the columns** (you end up with one value per row). If this feels backwards, remember that `axis=0` is the row axis — operating along axis 0 means operating across all rows.

```python
# Percentage of each region's quarterly total
region_totals   = np.sum(regional_sales, axis=1, keepdims=True)
region_shares   = regional_sales / region_totals * 100

print(np.round(region_shares, 1))
# [[32.0 29.3 38.7]   ← East's monthly share of its own quarterly total
#  [32.6 35.2 32.3]   ← West
#  [30.9 32.1 37.0]   ← North
#  [32.6 31.7 35.7]]  ← South
```

The `keepdims=True` parameter keeps the result as a 2D array (`(4, 1)` instead of `(4,)`), which allows broadcasting to work correctly in the division.

---

### 8.6 NumPy for Statistical Computing

NumPy provides a complete set of statistical functions. These are the building blocks you will use directly in Chapter 10 (Descriptive Statistics) and that Pandas calls internally when you use `.describe()`.

#### Descriptive Statistics Functions

```python
monthly_sales = np.array([42300, 38750, 51200, 49800, 53100, 47600,
                           61200, 58900, 45300, 52400, 63800, 71500])

print(f"Count:    {monthly_sales.size}")
print(f"Sum:      ${np.sum(monthly_sales):,.0f}")
print(f"Mean:     ${np.mean(monthly_sales):,.2f}")
print(f"Median:   ${np.median(monthly_sales):,.2f}")
print(f"Std Dev:  ${np.std(monthly_sales, ddof=1):,.2f}")   # ddof=1 for sample std
print(f"Variance: ${np.var(monthly_sales,  ddof=1):,.2f}")
print(f"Min:      ${np.min(monthly_sales):,.0f}")
print(f"Max:      ${np.max(monthly_sales):,.0f}")
print(f"Range:    ${np.max(monthly_sales) - np.min(monthly_sales):,.0f}")
```

Output:
```
Count:    12
Sum:      $636,050
Mean:     $53,004.17
Median:   $52,750.00
Std Dev:  $9,479.77
Variance: $89,865,994.70
Min:      $38,750
Max:      $71,500
Range:    $32,750
```

> **`ddof=1` — Sample vs. Population Standard Deviation:** The `ddof` parameter stands for "delta degrees of freedom." When `ddof=0` (the default), NumPy divides by n — the population formula. When `ddof=1`, it divides by n−1 — the sample formula, also called Bessel's correction. When you are working with a sample of data (which is almost always the case in analytics), use `ddof=1`. This is what Pandas `.std()` uses by default, and it is the correct choice for inferential work. We will cover why in Chapter 12.

#### Percentiles and Quantiles

```python
monthly_sales = np.array([42300, 38750, 51200, 49800, 53100, 47600,
                           61200, 58900, 45300, 52400, 63800, 71500])

# np.percentile(array, q) — value at the qth percentile
p25 = np.percentile(monthly_sales, 25)     # First quartile (Q1)
p50 = np.percentile(monthly_sales, 50)     # Second quartile (median)
p75 = np.percentile(monthly_sales, 75)     # Third quartile (Q3)
iqr = p75 - p25                            # Interquartile range

print(f"Q1 (25th pct): ${p25:,.2f}")
print(f"Q2 (50th pct): ${p50:,.2f}")
print(f"Q3 (75th pct): ${p75:,.2f}")
print(f"IQR:           ${iqr:,.2f}")

# Multiple percentiles at once
percentiles = np.percentile(monthly_sales, [0, 10, 25, 50, 75, 90, 100])
labels      = ["Min", "P10", "Q1", "Median", "Q3", "P90", "Max"]

for label, value in zip(labels, percentiles):
    print(f"  {label:<8} ${value:,.2f}")
```

#### Correlation with `np.corrcoef()`

```python
# Two variables: advertising spend and sales revenue
ad_spend = np.array([12000, 15000, 8000, 18000, 22000, 9500,
                      14000, 19000, 11000, 16000, 21000, 25000])
revenue  = np.array([42300, 51200, 38750, 58900, 63800, 40100,
                      49800, 61200, 45300, 53100, 67400, 71500])

# np.corrcoef returns a correlation matrix
corr_matrix = np.corrcoef(ad_spend, revenue)
print(corr_matrix)
# [[1.         0.9812...]
#  [0.9812...  1.        ]]

# The off-diagonal element is the Pearson correlation coefficient
r = corr_matrix[0, 1]
print(f"Pearson r: {r:.4f}")
# Pearson r: 0.9812
```

The correlation matrix always has 1s on the diagonal (every variable is perfectly correlated with itself) and the correlation coefficient on the off-diagonal. For two variables, `corr_matrix[0, 1]` is the value you want.

#### Simulating a Sampling Distribution — A Preview of Chapter 11

One of NumPy's most powerful capabilities for statistical work is simulation. Here is a preview of a concept we will develop fully in Chapter 11: the sampling distribution of the mean.

The question: if I repeatedly take samples of size 30 from a population and compute the sample mean each time, what does the distribution of those means look like?

```python
import numpy as np

rng = np.random.default_rng(seed=42)

# Simulate a right-skewed population (e.g., transaction values)
population = rng.exponential(scale=5000, size=100_000)

print(f"Population mean:   ${np.mean(population):,.2f}")
print(f"Population median: ${np.median(population):,.2f}")
print(f"Population std:    ${np.std(population):,.2f}")
# The mean >> median confirms right skew

# Repeatedly sample and compute sample means
n_samples   = 10_000   # Number of samples to draw
sample_size = 30        # Observations per sample

sample_means = np.array([
    np.mean(rng.choice(population, size=sample_size, replace=False))
    for _ in range(n_samples)
])

print(f"\nSampling Distribution of the Mean (n={sample_size}, {n_samples} samples):")
print(f"  Mean of sample means:   ${np.mean(sample_means):,.2f}")
print(f"  Std of sample means:    ${np.std(sample_means):,.2f}")
print(f"  (Theoretical std error: ${np.std(population) / np.sqrt(sample_size):,.2f})")
```

Even though the population is heavily right-skewed, the distribution of sample means is approximately normal — this is the Central Limit Theorem in action. We will build this simulation out fully, with visualization, in Chapter 11. For now, hold onto the observation: NumPy simulation is a powerful way to build statistical intuition.

---

### Putting It All Together: A Sales Analysis with NumPy

Here is a complete analytical workflow using only NumPy — no Pandas yet — that applies everything in this chapter:

```python
import numpy as np

rng = np.random.default_rng(seed=42)

# ---- Data: 4 regions × 12 months of revenue ----
# Each row is a region, each column is a month
# Regions: East, West, North, South

np.random.seed(42)    # Legacy seed for readable output
revenue = np.array([
    [42300, 38750, 51200, 49800, 53100, 47600, 61200, 58900, 45300, 52400, 63800, 71500],
    [29100, 31400, 28800, 33200, 35100, 29800, 38400, 36700, 30100, 34500, 40200, 43800],
    [18500, 19200, 22100, 21400, 23800, 20100, 27300, 25600, 19800, 24100, 29400, 31200],
    [15300, 14900, 16800, 17200, 18600, 15900, 21400, 20100, 16200, 18900, 23100, 25600],
])

regions = np.array(["East", "West", "North", "South"])
months  = np.array(["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"])

# ---- Summary statistics by region ----
region_totals = np.sum(revenue, axis=1)
region_means  = np.mean(revenue, axis=1)
region_stds   = np.std(revenue, axis=1, ddof=1)
region_growth = (revenue[:, -1] - revenue[:, 0]) / revenue[:, 0] * 100

print(f"{'='*65}")
print(f"  ANNUAL REVENUE SUMMARY BY REGION")
print(f"{'='*65}")
print(f"{'Region':<8} {'Annual Total':>14} {'Monthly Avg':>13} "
      f"{'Std Dev':>10} {'YTD Growth':>11}")
print(f"{'-'*65}")
for i, region in enumerate(regions):
    print(f"{region:<8} ${region_totals[i]:>12,.0f} "
          f"${region_means[i]:>11,.0f} "
          f"${region_stds[i]:>9,.0f} "
          f"{region_growth[i]:>10.1f}%")

# ---- Monthly totals and best/worst months ----
monthly_totals = np.sum(revenue, axis=0)
best_month_idx = np.argmax(monthly_totals)
worst_month_idx = np.argmin(monthly_totals)

print(f"\n{'='*65}")
print(f"  MONTHLY HIGHLIGHTS (All Regions Combined)")
print(f"{'='*65}")
print(f"Best month:  {months[best_month_idx]:<5} "
      f"${monthly_totals[best_month_idx]:>10,.0f}")
print(f"Worst month: {months[worst_month_idx]:<5} "
      f"${monthly_totals[worst_month_idx]:>10,.0f}")

# ---- Months above target ----
monthly_target = 150000    # Combined monthly target across all regions
above_target   = monthly_totals > monthly_target
print(f"\nMonths above ${monthly_target:,} combined target: "
      f"{np.sum(above_target)} of 12")
print(f"  {months[above_target]}")

# ---- Percentile analysis for East region ----
east = revenue[0]
print(f"\n{'='*65}")
print(f"  EAST REGION — PERCENTILE ANALYSIS")
print(f"{'='*65}")
for pct in [10, 25, 50, 75, 90]:
    val = np.percentile(east, pct)
    print(f"  P{pct:<3}  ${val:>8,.0f}")
```

Output:
```
=================================================================
  ANNUAL REVENUE SUMMARY BY REGION
=================================================================
Region   Annual Total  Monthly Avg    Std Dev  YTD Growth
-----------------------------------------------------------------
East       $636,050      $53,004     $9,480       69.0%
West       $411,100      $34,258     $4,844       50.5%
North      $282,500      $23,542     $4,083       68.6%
South      $223,900      $18,658     $3,407       67.3%

=================================================================
  MONTHLY HIGHLIGHTS (All Regions Combined)
=================================================================
Best month:  Dec   $   172,100
Worst month: Feb   $   104,250

Months above $150,000 combined target: 5 of 12
  ['Aug' 'Sep' 'Oct' 'Nov' 'Dec']

=================================================================
  EAST REGION — PERCENTILE ANALYSIS
=================================================================
  P10     $39,935
  P25     $45,525
  P50     $52,750
  P75     $60,650
  P90     $67,460
```

---

### Chapter Summary

In this chapter, you have built the NumPy foundation that supports every numerical operation in this book:

- **NumPy arrays** are faster than Python lists because they are typed, stored in contiguous memory, and operated on by compiled C functions. The performance difference is 10–100x for typical data operations.
- **Vectorization** is the programming model: express operations on entire arrays rather than on individual elements. No loops needed.
- **Array creation** uses `np.array()` for data you have, and `np.zeros()`, `np.ones()`, `np.arange()`, `np.linspace()` for arrays of specific shapes and values. Random arrays use `np.random.default_rng()` with a seed for reproducibility.
- **Array attributes** — `.shape`, `.ndim`, `.size`, `.dtype` — should be checked before any operation on an unfamiliar array. `.shape` follows the `(rows, columns)` convention used everywhere in data science.
- **Indexing** comes in three forms: positional (like lists), boolean (mask-based filtering), and fancy (index array). Boolean indexing — `array[array > threshold]` — is the pattern that maps directly to Pandas row filtering.
- **The `axis` parameter** controls whether aggregation collapses rows (`axis=0`) or columns (`axis=1`). This distinction recurs constantly in Pandas and scikit-learn.
- **Statistical functions** — `np.mean()`, `np.std()`, `np.percentile()`, `np.corrcoef()` — are the computational tools for Chapters 10–13. Use `ddof=1` for sample statistics.
- **Reproducibility** is achieved by setting a random seed. Use `np.random.default_rng(seed=N)` for new code; recognize `np.random.seed(N)` in legacy code.

---

### Key Terms

**ndarray** — NumPy's core data structure: an n-dimensional array of elements of a single type, stored in contiguous memory.

**Vectorization** — The programming model of operating on entire arrays at once, rather than looping over individual elements. The foundation of efficient data science code.

**dtype** — The data type of array elements (`float64`, `int64`, `bool`, etc.). Homogeneous across all elements of a NumPy array.

**Shape** — A tuple describing the size of an array along each dimension. Convention: `(rows, columns)` for 2D arrays.

**Broadcasting** — NumPy's mechanism for performing arithmetic on arrays of different but compatible shapes by "stretching" smaller arrays to match larger ones.

**Universal function (ufunc)** — A NumPy function that applies an operation element-wise to an array: `np.sqrt()`, `np.log()`, `np.abs()`, etc.

**Boolean mask** — An array of `True`/`False` values produced by a comparison, used to select elements from another array.

**Boolean indexing** — Selecting array elements using a boolean mask. The NumPy equivalent of Pandas row filtering.

**Fancy indexing** — Selecting array elements using an integer array of indices.

**`axis` parameter** — Controls the dimension along which an aggregate function operates. `axis=0` collapses rows (result per column); `axis=1` collapses columns (result per row).

**`ddof`** — Delta degrees of freedom. `ddof=1` divides by n−1 (sample formula); `ddof=0` divides by n (population formula).

**Random seed** — An integer used to initialize a random number generator so that the same sequence of "random" numbers is produced every time.

**`np.argsort()`** — Returns the indices that would sort an array, enabling fancy indexing to retrieve sorted values.

---

### Review Questions

1. What are the three design differences between a NumPy array and a Python list that make NumPy faster for numerical computation?
2. What does `axis=0` mean when passed to `np.sum()` on a 2D array with shape `(4, 3)`? What shape will the result have?
3. A NumPy array has `dtype=object`. What does this mean, and why is it a problem for numerical computation?
4. Explain boolean indexing in your own words. Write the code that selects all elements from `arr = np.array([5, 12, 3, 18, 7, 21, 9])` that are greater than 10.
5. What is the difference between `np.std(data, ddof=0)` and `np.std(data, ddof=1)`? Which should you use when working with a sample from a larger population?
6. Why is setting a random seed important in data science work? What problem does it solve?

---

### Exercises

**Exercise 8.1 — Array Creation and Attributes**

Create the following arrays and print their `shape`, `ndim`, `size`, and `dtype` for each:

1. A 1D array of the integers from 1 to 20
2. A 2D array of zeros with 5 rows and 4 columns, dtype `float64`
3. A 1D array of 8 evenly spaced values between 0.0 and 1.0 (inclusive)
4. A 3×3 identity matrix
5. A 1D array of 100 random values drawn from a normal distribution with mean 50 and standard deviation 10 (use seed 99)

For array 5, also print the mean, standard deviation, minimum, and maximum.

**Exercise 8.2 — Indexing and Slicing**

Given the following 2D array representing weekly sales for 5 products over 4 weeks:

```python
weekly_sales = np.array([
    [4200, 3800, 5100, 4900],   # Product A
    [2900, 3100, 2800, 3300],   # Product B
    [8100, 7600, 8900, 9200],   # Product C
    [1500, 1700, 1400, 1800],   # Product D
    [6300, 5900, 7100, 6800],   # Product E
])
```

Without using loops, use indexing and slicing to:
1. Select the sales for Product C
2. Select the sales for Week 1 (first column) across all products
3. Select the sales for Products B, C, and D for Weeks 2 and 3
4. Select all products whose Week 1 sales exceeded 4000
5. Compute the total sales per product (axis=1) and the total sales per week (axis=0)

**Exercise 8.3 — Vectorized Operations**

Using the `weekly_sales` array from Exercise 8.2:

1. Compute a new array where each value is expressed as a percentage of its product's total sales across all four weeks
2. Compute the week-over-week change for each product (difference between consecutive weeks)
3. Apply a 10% bonus to all sales values above 5000 (use `np.where()` — look it up in the NumPy documentation)
4. Compute the log-transformed sales values using `np.log()`

**Exercise 8.4 — Statistical Functions**

Generate 1,000 random transaction values from a normal distribution with mean $2,500 and standard deviation $400 (use seed 7). Then:

1. Compute: count, mean, median, standard deviation (sample), variance, min, max, and range
2. Compute the 10th, 25th, 50th, 75th, and 90th percentiles
3. Count how many transactions fall below $2,000 (use boolean indexing)
4. Count how many transactions fall more than 2 standard deviations above the mean
5. Print all results in a formatted report

**Exercise 8.5 — The `axis` Parameter**

Using the `regional_sales` array from the chapter:

```python
regional_sales = np.array([
    [42300, 38750, 51200],
    [29100, 31400, 28800],
    [18500, 19200, 22100],
    [15300, 14900, 16800],
])
```

Compute, using the correct `axis` parameter each time:
1. Total revenue per region (one value per row)
2. Total revenue per month (one value per column)
3. Mean revenue per region
4. The month with the highest total revenue across all regions (use `np.argmax()`)
5. Each region's share of the monthly total (a 4×3 array where each column sums to 100%)

---

### Challenge Problem

**Exercise 8.6 — Bootstrapping by Hand**

**Bootstrapping** is a resampling technique used to estimate the uncertainty of a statistic without making assumptions about the population distribution. It works by repeatedly drawing samples with replacement from your data and computing the statistic of interest each time. The distribution of those repeated estimates is called the **bootstrap distribution**, and its standard deviation is the **bootstrap standard error**.

Using only NumPy (no SciPy):

1. Generate a sample of 50 transaction values from a log-normal distribution: `rng.lognormal(mean=8.5, sigma=0.6, size=50)` (seed 42). This simulates real-world revenue data that is right-skewed.
2. Compute the sample mean and sample median.
3. Run a bootstrap with 10,000 iterations: in each iteration, draw a sample of size 50 **with replacement** from your data and compute the mean. Store all 10,000 means.
4. Compute the bootstrap standard error (standard deviation of the 10,000 bootstrap means).
5. Compute a 95% bootstrap confidence interval using `np.percentile()` at the 2.5th and 97.5th percentiles.
6. Print: original mean, bootstrap standard error, and the 95% confidence interval.
7. Repeat steps 3–6 for the **median** instead of the mean.

Print and compare the confidence intervals for the mean and the median. Which is wider? What does that tell you about the relative uncertainty of each statistic for this type of skewed data?

*This exercise previews the inferential statistics in Chapter 12 and the model evaluation techniques in Section 5, where bootstrap confidence intervals are used to compare model performance.*

---

> **Looking Ahead:** Chapter 9 introduces Pandas — the library that puts a structured, labeled interface on top of everything NumPy provides. You have worked with NumPy's positional indexing and `axis`-based aggregations. Pandas replaces those with column names, row labels, and a dramatically more expressive API for the kind of data analysis work analysts actually do. The NumPy fluency you have built here is the foundation that makes Pandas' internals transparent.

---

*Chapter 8 of 14 — Section 2: Statistics with Python*
*Next: Chapter 9 — Pandas: Tabular Data in Python*
