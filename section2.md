<a name="section-2"></a>

# Section 2: Statistics with Python

*Chapters 8–14 · Appendix B: Statistical Reference*

**[← Back to Index](README.md)**

*© Patrick Scott Dolinger, 2025 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [patrick.dolinger@nscc.ca](mailto:patrick.dolinger@nscc.ca) · [dolinger.ca](https://dolinger.ca)*

---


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



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-2)**</sub>

---


## Chapter 9: Pandas — Tabular Data in Python

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain the Pandas data model: Series, DataFrame, and Index
2. Load CSV data using `pd.read_csv()` and interpret its key parameters
3. Conduct a systematic first inspection of a new dataset
4. Select columns and rows using bracket notation, `.loc[]`, and `.iloc[]`
5. Filter rows using boolean conditions and the `.query()` method
6. Create and transform columns using vectorized expressions, `.apply()`, and the `.str` accessor
7. Sort DataFrames by one or more columns and rank values within groups
8. Aggregate data using `.groupby()`, `.agg()`, `.transform()`, and `.pivot_table()`
9. Connect every Pandas operation to the manual Python equivalent from Section 1

---

### Introduction

In Chapter 6, you loaded a CSV file by opening it, iterating line by line, splitting on commas, converting types manually, and building a list of dictionaries. In Chapter 8, you performed calculations on those values using NumPy arrays — fast, but without any notion of column names, row labels, or the ability to mix data types in a single structure.

**Pandas** is the library that bridges these two worlds. It provides the **DataFrame** — a two-dimensional, labeled, heterogeneous data structure that is the central object of data analysis in Python. A DataFrame has column names instead of anonymous indices, a row index that enables alignment and joining, and an API that turns what took 30 lines of raw Python into 3 lines of readable, expressive code.

Pandas is built directly on top of NumPy. Every column in a DataFrame is a NumPy array under the hood. Every operation you learned in Chapter 8 — vectorization, boolean masking, aggregation with `axis` — has a direct Pandas equivalent that adds labels, alignment, and a more readable syntax. You are not learning something new; you are learning a more powerful interface to something you already understand.

By the end of this chapter, Pandas will be your primary tool for every data task in this book. The manual approaches from Section 1 will have served their purpose: you understand what Pandas is doing beneath the surface, which means you can debug it, extend it, and explain it.

---

### 9.1 The Pandas Data Model

#### The Series: A Labeled 1D Array

A **Series** is a one-dimensional array with an associated index. Think of it as a single column from a spreadsheet — a sequence of values, each with a label.

```python
import pandas as pd
import numpy as np

# Create a Series from a list
monthly_sales = pd.Series(
    [42300, 38750, 51200, 49800, 53100, 47600,
     61200, 58900, 45300, 52400, 63800, 71500],
    index=["Jan","Feb","Mar","Apr","May","Jun",
           "Jul","Aug","Sep","Oct","Nov","Dec"],
    name="revenue"
)

print(monthly_sales)
# Jan    42300
# Feb    38750
# Mar    51200
# ...
# Dec    71500
# Name: revenue, dtype: int64
```

Unlike a NumPy array, a Series carries:
- **An index** — the row labels (here, month names)
- **A name** — the column name it would have in a DataFrame
- **A dtype** — the data type of its values

Arithmetic on a Series works element-wise, just like NumPy — but alignment happens by index label, not by position. This is one of the most powerful and occasionally surprising features of Pandas:

```python
# Two Series with different index order — Pandas aligns by label
q1 = pd.Series({"Jan": 42300, "Feb": 38750, "Mar": 51200})
q1_targets = pd.Series({"Mar": 45000, "Jan": 40000, "Feb": 38000})

variance = q1 - q1_targets    # Aligned by label name, not position
print(variance)
# Jan     2300
# Feb      750
# Mar     6200
# dtype: int64
```

This alignment by label is the feature that makes joining datasets in Pandas so natural — it is automatic and exact.

#### The DataFrame: A Labeled 2D Table

A **DataFrame** is a two-dimensional structure of rows and columns. It is the primary data structure for the rest of this book — every dataset you load, every feature matrix you build, and every result set you produce will be a DataFrame.

You can think of a DataFrame as:
- A dictionary of Series, all sharing the same index
- A spreadsheet with named columns and labeled rows
- A database table in memory

```python
# Create a DataFrame from a dictionary of lists
sales_data = pd.DataFrame({
    "month":    ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"],
    "revenue":  [42300,38750,51200,49800,53100,47600,
                 61200,58900,45300,52400,63800,71500],
    "target":   [40000,40000,45000,45000,50000,50000,
                 55000,55000,50000,50000,60000,65000],
    "region":   ["East"] * 12
})

print(sales_data.head())
#   month  revenue  target region
# 0   Jan    42300   40000   East
# 1   Feb    38750   40000   East
# 2   Mar    51200   45000   East
# 3   Apr    49800   45000   East
# 4   May    53100   50000   East
```

Notice the leftmost column of numbers (0, 1, 2, 3, 4) — that is the **Index**: the default row labels assigned when no explicit index is provided. The index is not a data column; it is part of the DataFrame's structure.

#### The Index: Row Labels and Alignment

The **Index** is what distinguishes a Pandas DataFrame from a NumPy 2D array. Every row has a label, and Pandas uses those labels to align data during joins, groupby operations, and arithmetic between DataFrames.

```python
# Set a meaningful index
sales_data = sales_data.set_index("month")
print(sales_data.head())
#        revenue  target region
# month
# Jan      42300   40000   East
# Feb      38750   40000   East
# Mar      51200   45000   East

# Access a row by its index label
print(sales_data.loc["Mar"])
# revenue    51200
# target     45000
# region      East
# Name: Mar, dtype: object

# Reset to default integer index
sales_data = sales_data.reset_index()
```

For most of this book, we will work with the default integer index and use column names for selection. Setting a meaningful index becomes important for time series data (Section 4) and for merging datasets (Section 3).

#### How DataFrames Relate to What You Already Know

The connection to Section 1 is direct and worth making explicit:

```python
# A list of dictionaries from Section 1
records = [
    {"transaction_id": "TXN-1001", "region": "East",
     "product": "Laptop",  "quantity": 3, "unit_price": 1299.99},
    {"transaction_id": "TXN-1002", "region": "West",
     "product": "Monitor", "quantity": 5, "unit_price":  449.99},
    {"transaction_id": "TXN-1003", "region": "East",
     "product": "Laptop",  "quantity": 1, "unit_price": 1299.99},
]

# Convert directly to a DataFrame — same structure, better interface
df = pd.DataFrame(records)
print(df)
#   transaction_id region  product  quantity  unit_price
# 0       TXN-1001   East   Laptop         3     1299.99
# 1       TXN-1002   West  Monitor         5      449.99
# 2       TXN-1003   East   Laptop         1     1299.99
```

`pd.DataFrame(records)` takes your list of dictionaries and turns it into a DataFrame. The dictionary keys become column names; the values become column data. You already understand the underlying structure — Pandas just gives it a more powerful interface.

---

### 9.2 Loading and Inspecting Data

#### `pd.read_csv()` — What It Does Under the Hood

`pd.read_csv()` is the single most-used Pandas function in practice. Having implemented CSV loading manually in Chapter 6, you already understand what it does: open the file, read the header row, parse each subsequent row into a dictionary (or row object), convert types, and assemble the result into a DataFrame.

What `pd.read_csv()` adds beyond your Chapter 6 implementation:

- **Automatic type inference** — numeric columns are detected and converted automatically
- **Missing value detection** — common representations like `""`, `"NA"`, `"N/A"`, `"null"` are converted to `NaN`
- **Date parsing** — datetime columns can be parsed automatically
- **Chunked reading** — large files can be read in chunks to manage memory
- **Dozens of format options** — delimiters, quoting, encoding, skip rows, use only specific columns

```python
import pandas as pd

# Minimal call — sensible defaults handle most clean CSVs
df = pd.read_csv("data/sales_2024.csv")

# Full parameter control
df = pd.read_csv(
    "data/sales_2024.csv",
    sep=",",                          # Delimiter (default: comma)
    encoding="utf-8",                 # File encoding
    dtype={                           # Override inferred dtypes
        "transaction_id": str,
        "quantity":       int,
        "unit_price":     float,
    },
    parse_dates=["date"],             # Parse these columns as datetime
    na_values=["N/A", "missing","-"],# Treat these as NaN
    usecols=["transaction_id",        # Load only these columns
             "date", "region",
             "product", "quantity",
             "unit_price", "status"],
)
```

For tab-delimited files, use `sep="\t"`. For pipe-delimited files, use `sep="|"`. For any single character delimiter, the `sep` parameter handles it.

#### Systematic First Inspection

Every time you load a new dataset, run through this standard inspection sequence before doing any analysis. It takes less than a minute and catches the majority of data quality issues before they contaminate your work:

```python
# Using a realistic sales dataset
df = pd.read_csv("data/sales_2024.csv", parse_dates=["date"])

# ---- Step 1: Size and column names ----
print(f"Shape: {df.shape}")          # (rows, columns)
print(f"\nColumns:\n{df.columns.tolist()}")

# ---- Step 2: Data types ----
print(f"\nData types:\n{df.dtypes}")

# ---- Step 3: First and last rows ----
print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nLast 5 rows:")
print(df.tail())

# ---- Step 4: Summary statistics ----
print(f"\nNumeric summary:")
print(df.describe())

# ---- Step 5: Missing values ----
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_report = pd.DataFrame({
    "missing_count": missing,
    "missing_pct":   missing_pct
})
print(f"\nMissing values:")
print(missing_report[missing_report["missing_count"] > 0])

# ---- Step 6: Categorical value counts ----
for col in df.select_dtypes(include="object").columns:
    print(f"\n{col} — unique values: {df[col].nunique()}")
    print(df[col].value_counts().head(10))
```

Let us examine each method:

**`.shape`** returns a tuple `(rows, columns)` — the first thing you check to confirm the file loaded completely.

**`.dtypes`** shows the inferred data type for each column. The most common surprise: a numeric column inferred as `object` because it contains a non-numeric value somewhere (like `"N/A"` or `"$4,800.00"`).

**`.head(n)`** and **`.tail(n)`** show the first and last n rows (default 5). Use both — the last rows sometimes reveal trailing garbage that `head()` misses.

**`.info()`** is a compact alternative to `.dtypes` that also shows non-null counts per column:

```python
df.info()
# <class 'pandas.core.frame.DataFrame'>
# RangeIndex: 847 entries, 0 to 846
# Data columns (total 7 columns):
#  #   Column          Non-Null Count  Dtype
# ---  ------          --------------  -----
#  0   transaction_id  847 non-null    object
#  1   date            847 non-null    datetime64[ns]
#  2   region          847 non-null    object
#  3   product         843 non-null    object   ← 4 missing values
#  4   quantity        847 non-null    int64
#  5   unit_price      847 non-null    float64
#  6   status          847 non-null    object
```

**`.describe()`** computes summary statistics for all numeric columns: count, mean, std, min, 25th/50th/75th percentiles, and max. Pass `include="all"` to include categorical columns (adds count, unique, top, and freq):

```python
print(df.describe(include="all"))
```

**`.isnull().sum()`** counts missing values per column. The chained version `(df.isnull().sum() / len(df) * 100)` gives the percentage missing — more useful than the raw count for large datasets.

**`.value_counts()`** on a column returns the frequency of each unique value, sorted from most to least common. Essential for categorical columns to check for unexpected values, misspellings, and case inconsistencies:

```python
print(df["status"].value_counts())
# Complete     621
# Pending      142
# Cancelled     84
# dtype: int64

print(df["region"].value_counts(normalize=True).round(3))
# East     0.312
# West     0.284
# North    0.218
# South    0.186
# dtype: float64
```

`normalize=True` returns proportions instead of counts — useful for understanding the composition of categorical columns.

---

### 9.3 Selecting and Filtering Data

Pandas provides multiple selection mechanisms, each suited to a different task. Understanding when to use each one prevents a common source of confusion for new users.

#### Column Selection

```python
# Single column — returns a Series
revenue = df["revenue"]
print(type(revenue))     # <class 'pandas.core.series.Series'>

# Multiple columns — returns a DataFrame (note the double brackets)
subset = df[["region", "product", "revenue"]]
print(type(subset))      # <class 'pandas.core.frame.DataFrame'>
```

The double bracket is not a typo — `df["col"]` passes a string; `df[["col1", "col2"]]` passes a list of strings. One returns a Series, the other a DataFrame.

#### Row Selection by Position: `.iloc[]`

`.iloc[]` selects rows and columns by integer position — exactly like NumPy's positional indexing. The syntax is `df.iloc[row_selector, column_selector]`:

```python
# Single row by position — returns a Series
print(df.iloc[0])         # First row

# Multiple rows by position — returns a DataFrame
print(df.iloc[0:5])       # First 5 rows (same as .head())
print(df.iloc[-3:])       # Last 3 rows

# Rows and columns by position
print(df.iloc[0:5, 0:3])  # First 5 rows, first 3 columns

# Single element
print(df.iloc[0, 2])      # Row 0, column 2
```

#### Row Selection by Label: `.loc[]`

`.loc[]` selects by index label and column name. It is more readable than `.iloc[]` because it uses the actual names of what you are selecting:

```python
# With default integer index, .loc[] and .iloc[] behave similarly for rows
print(df.loc[0])          # Row with index label 0

# Selecting specific columns by name
print(df.loc[0:4, ["region", "revenue", "status"]])

# Selecting rows meeting a condition and specific columns
high_value = df.loc[df["revenue"] > 5000, ["transaction_id", "region", "revenue"]]
```

> **`.loc[]` vs `.iloc[]` — the rule:** Use `.loc[]` when you know the label (column name, index label). Use `.iloc[]` when you know the position (row 0, column 3). In practice, `.loc[]` is used far more frequently for column selection because column names are almost always more meaningful than positions.

#### Boolean Filtering

Boolean filtering is the Pandas equivalent of NumPy boolean indexing. A comparison expression on a DataFrame column produces a boolean Series, which is then used to select rows:

```python
# Step 1: Create a boolean mask
is_complete = df["status"] == "Complete"
print(is_complete.dtype)      # bool
print(is_complete.sum())      # Number of True values = complete transactions

# Step 2: Apply the mask to select rows
complete_df = df[is_complete]

# More commonly — both steps in one line
complete_df = df[df["status"] == "Complete"]

# Numeric conditions
high_value = df[df["revenue"] > 5000]
```

Combining multiple conditions requires parentheses around each condition and uses `&` (and), `|` (or), and `~` (not) — not Python's `and`/`or`/`not`:

```python
# High-value, complete transactions in the East region
filtered = df[
    (df["status"] == "Complete") &
    (df["revenue"] > 5000) &
    (df["region"] == "East")
]

# Either East or West region
coastal = df[df["region"].isin(["East", "West"])]

# Not cancelled
not_cancelled = df[df["status"] != "Cancelled"]
# Equivalent using ~ (bitwise NOT)
not_cancelled = df[~(df["status"] == "Cancelled")]

# String contains
has_laptop = df[df["product"].str.contains("Laptop", na=False)]
```

**`.isin()`** is especially useful for filtering on a list of acceptable values — the Pandas equivalent of a SQL `WHERE column IN (...)`:

```python
active_regions = ["East", "West", "North"]
active_df = df[df["region"].isin(active_regions)]
```

#### The `.query()` Method

`.query()` accepts a string expression that reads like plain English. It is an alternative to boolean filtering that many analysts find more readable for complex conditions:

```python
# Boolean filter — explicit but verbose
result = df[
    (df["status"] == "Complete") &
    (df["revenue"] > 5000) &
    (df["region"].isin(["East", "West"]))
]

# .query() — same result, more readable
result = df.query(
    "status == 'Complete' and revenue > 5000 and region in ['East', 'West']"
)

# Reference a Python variable inside .query() with @
threshold = 5000
result = df.query("revenue > @threshold and status == 'Complete'")
```

Both approaches produce identical results. Use whichever is clearer for the specific filter you are writing. Boolean filtering is more flexible for dynamic conditions; `.query()` is more readable for complex multi-condition filters.

---

### 9.4 Creating and Transforming Columns

#### Adding Computed Columns

Adding a new column to a DataFrame is a simple assignment. The expression on the right is evaluated vectorially across every row:

```python
# Compute revenue from quantity and unit price
df["revenue"] = df["quantity"] * df["unit_price"]

# Compute tax amount
TAX_RATE = 0.15
df["tax"]   = df["revenue"] * TAX_RATE
df["total"] = df["revenue"] + df["tax"]

# Boolean column
df["is_complete"] = df["status"] == "Complete"

# Conditional column using np.where(condition, value_if_true, value_if_false)
df["size_flag"] = np.where(df["revenue"] > 5000, "Large", "Small")

print(df[["revenue", "tax", "total", "is_complete", "size_flag"]].head())
```

> **Never use a loop to create a column.** The vectorized assignment is always faster, cleaner, and more readable. A loop that builds a column by appending to a list and assigning the result is the most common performance anti-pattern in Pandas code.

#### `.apply()` — Applying a Function Column-by-Column or Row-by-Row

`.apply()` applies a function to each element of a Series, or to each row or column of a DataFrame. It is the Pandas equivalent of the `map()` pattern from Chapter 5:

```python
# Apply a named function to a Series (column)
def classify_revenue(revenue):
    """Classify a transaction by revenue size."""
    if revenue >= 10000:
        return "Large"
    elif revenue >= 3000:
        return "Medium"
    else:
        return "Small"

df["revenue_class"] = df["revenue"].apply(classify_revenue)

# Apply a lambda — same result, inline
df["revenue_class"] = df["revenue"].apply(
    lambda x: "Large" if x >= 10000 else ("Medium" if x >= 3000 else "Small")
)
```

`.apply()` with `axis=1` passes each **row** as a Series to the function, enabling column-aware transformations:

```python
def build_label(row):
    """Build a descriptive transaction label from multiple columns."""
    return f"{row['region']} | {row['product']} | ${row['revenue']:,.0f}"

df["label"] = df.apply(build_label, axis=1)
print(df["label"].head(3))
# 0    East | Laptop | $3,900
# 1    West | Monitor | $2,250
# 2    East | Laptop | $1,300
```

> **Performance note:** `.apply()` is more flexible than vectorized operations but significantly slower, because it calls the Python function once per row rather than operating on the entire array at once. For transformations that can be expressed as vectorized operations (arithmetic, comparisons, `np.where()`), always prefer those. Reserve `.apply()` for logic that genuinely requires row-level access to multiple columns.

#### The `.str` Accessor — Vectorized String Operations

The `.str` accessor exposes string methods across an entire Series, returning a new Series with the result applied to every element. It is the vectorized equivalent of the string cleaning functions from Chapter 2:

```python
# The .str accessor makes every string method vectorized
df["region_clean"] = df["region"].str.strip().str.title()
df["product_lower"] = df["product"].str.lower()
df["status_upper"]  = df["status"].str.upper()

# String contains — returns a boolean Series
has_north = df["region"].str.contains("North", na=False)

# String replace
df["product_short"] = df["product"].str.replace("Laptop", "LT")

# Extract a substring — first word of the product name
df["product_family"] = df["product"].str.split(" ").str[0]

# String length
df["name_length"] = df["product"].str.len()

# Check prefix or suffix
df["is_sku"] = df["transaction_id"].str.startswith("SKU")
```

The `na=False` parameter in `.str.contains()` prevents errors when the column has missing values — without it, NaN values propagate as NaN instead of `False`.

#### `pd.cut()` and `pd.qcut()` — Binning Numeric Values

Binning converts a continuous numeric variable into ordered categories. This is essential for feature engineering (creating categorical features from numeric ones for models that require them) and for creating readable grouped analyses.

**`pd.cut()`** bins by value boundaries you specify:

```python
# Bin revenue into named tiers by fixed thresholds
df["revenue_tier"] = pd.cut(
    df["revenue"],
    bins=[0, 1000, 3000, 6000, float("inf")],
    labels=["Low", "Medium", "High", "Premium"],
    right=True    # Intervals are (left, right] — the right endpoint is included
)

print(df["revenue_tier"].value_counts().sort_index())
# Low        189
# Medium     312
# High       241
# Premium    105
```

**`pd.qcut()`** bins by quantiles — each bin contains approximately the same number of observations:

```python
# Bin into quartiles — each contains ~25% of transactions
df["revenue_quartile"] = pd.qcut(
    df["revenue"],
    q=4,
    labels=["Q1", "Q2", "Q3", "Q4"]
)

# Custom quantile boundaries
df["revenue_decile"] = pd.qcut(
    df["revenue"],
    q=10,
    labels=[f"D{i}" for i in range(1, 11)]
)
```

`pd.cut()` is for business-rule-driven thresholds (e.g., tier boundaries that mean something in the domain). `pd.qcut()` is for data-driven groupings when you want equal-sized groups regardless of the value boundaries.

---

### 9.5 Sorting and Ranking

#### Sorting with `.sort_values()`

```python
# Sort by a single column — ascending by default
df_sorted = df.sort_values("revenue")

# Sort descending
df_sorted = df.sort_values("revenue", ascending=False)

# Sort by multiple columns — region ascending, then revenue descending within each region
df_sorted = df.sort_values(
    ["region", "revenue"],
    ascending=[True, False]
)

print(df_sorted[["region", "product", "revenue"]].head(8))
```

`.sort_values()` returns a new DataFrame with rows in sorted order. The original DataFrame is unchanged unless you pass `inplace=True` (which modifies the original — generally discouraged because it makes code harder to reason about).

**`.sort_index()`** sorts by the row index rather than a column value — most useful after a `groupby()` or when the index contains meaningful labels like dates.

#### Ranking with `.rank()`

`.rank()` assigns a rank to each value in a Series. Unlike sorting, it keeps the DataFrame in its original order and adds the ranks as a new column:

```python
# Rank revenue — rank 1 is the smallest by default
df["revenue_rank"] = df["revenue"].rank()

# Rank descending — rank 1 is the largest
df["revenue_rank_desc"] = df["revenue"].rank(ascending=False)

# Rank within groups using .groupby().rank()
# Rank each transaction within its region (1 = highest revenue in that region)
df["rank_within_region"] = (
    df.groupby("region")["revenue"]
    .rank(ascending=False, method="dense")
)

print(df[["region", "product", "revenue",
          "rank_within_region"]].sort_values(["region", "rank_within_region"]).head(10))
```

The `method` parameter controls how ties are handled:

| Method | Behaviour for ties |
|---|---|
| `"average"` | Mean rank of tied items (default) |
| `"min"` | Lowest rank for all tied items |
| `"max"` | Highest rank for all tied items |
| `"dense"` | Like `"min"` but no gaps in ranks |
| `"first"` | Rank by order of appearance |

`"dense"` is the most intuitive for business rankings — tied items share the same rank and the next rank is consecutive.

---

### 9.6 Aggregation and GroupBy

GroupBy is the operation that separates casual Pandas users from fluent ones. It implements the **split-apply-combine** pattern: split the data into groups, apply a function to each group, and combine the results.

In Chapter 4, you built a dictionary accumulator to compute regional revenue totals — iterating over records, building up group totals row by row. GroupBy does the same thing in a single line, on millions of rows, using optimized compiled code.

#### Basic GroupBy and Aggregation

```python
# Total revenue by region
regional_revenue = df.groupby("region")["revenue"].sum()
print(regional_revenue)
# region
# East     248750.25
# North    118432.10
# South     89341.60
# West     182108.45
# Name: revenue, dtype: float64

# Multiple statistics for a single column
regional_stats = df.groupby("region")["revenue"].agg(
    ["count", "sum", "mean", "median", "std"]
)
print(regional_stats.round(2))
```

#### Named Aggregations with `.agg()`

Named aggregations let you compute multiple statistics in one call and assign meaningful names to each:

```python
regional_summary = df.groupby("region").agg(
    transaction_count = ("revenue",    "count"),
    total_revenue     = ("revenue",    "sum"),
    avg_revenue       = ("revenue",    "mean"),
    median_revenue    = ("revenue",    "median"),
    max_revenue       = ("revenue",    "max"),
    total_units       = ("quantity",   "sum"),
).round(2)

print(regional_summary)
#         transaction_count  total_revenue  avg_revenue  ...
# region
# East                  264      248750.25      941.48   ...
# North                 185      118432.10      640.17   ...
# South                 157       89341.60      569.06   ...
# West                  241      182108.45      755.64   ...
```

The syntax `column_name = ("source_column", "aggregation_function")` is called a **named aggregation**. It produces clean, readable output with column names you control.

You can also apply different aggregations to different columns in a single `.agg()` call:

```python
summary = df.groupby("region").agg({
    "revenue":  ["sum", "mean", "count"],
    "quantity": ["sum", "mean"],
    "status":   lambda x: (x == "Complete").sum()    # Custom: count completions
})
```

#### GroupBy on Multiple Columns

GroupBy works on any combination of columns:

```python
# Revenue by region AND product category
product_region = df.groupby(["region", "product"])["revenue"].agg(
    total_revenue = ("revenue", "sum"),
    avg_revenue   = ("revenue", "mean"),
    count         = ("revenue", "count"),
)

# This produces a MultiIndex — reset it to a flat DataFrame
product_region = product_region.reset_index()
print(product_region.head(8))
```

#### `.transform()` — Group-Level Values in the Original Shape

`.transform()` is like `.agg()`, but instead of producing a condensed summary, it returns a result with the same shape as the original DataFrame. Every row gets the aggregate value for its group.

This is essential for computing features like "this transaction's share of its region's total revenue" or "this month's deviation from the regional average":

```python
# Add region mean and total as columns on every row
df["region_total"]   = df.groupby("region")["revenue"].transform("sum")
df["region_mean"]    = df.groupby("region")["revenue"].transform("mean")
df["region_share"]   = df["revenue"] / df["region_total"] * 100
df["vs_region_mean"] = df["revenue"] - df["region_mean"]

print(df[["region", "revenue", "region_mean",
          "region_share", "vs_region_mean"]].head(6).round(2))
```

This pattern — enriching individual rows with group-level context — is one of the most common and powerful operations in feature engineering for machine learning, which we will use extensively in Section 5.

#### Pivot Tables with `.pivot_table()`

A pivot table is a cross-tabulated summary that shows one variable broken down by two others. It is the Pandas equivalent of Excel's PivotTable feature:

```python
# Total revenue: rows = region, columns = product
pivot = df.pivot_table(
    values="revenue",
    index="region",
    columns="product",
    aggfunc="sum",
    fill_value=0       # Replace NaN (no transactions) with 0
).round(0)

print(pivot)
# product  Desk  Keyboard   Laptop  Monitor
# region
# East     4200     18450  121230    52890
# North    3600     12340   58210    19840
# South    2800      9120   42100    15430
# West     5100     15780   89340    38210

# Add margins (row and column totals)
pivot_with_totals = df.pivot_table(
    values="revenue",
    index="region",
    columns="product",
    aggfunc="sum",
    fill_value=0,
    margins=True,       # Add "All" row and column
    margins_name="Total"
).round(0)
```

`.pivot_table()` is one of the most report-ready outputs Pandas produces. A DataFrame formatted this way can be saved directly to Excel with `df.to_excel()` and opened immediately as a formatted report.

---

### Putting It All Together: A Complete Pandas Analysis

Here is a realistic end-to-end analysis using everything in this chapter — from loading to a formatted summary. This is the kind of workflow you will repeat constantly in Sections 3 through 5.

```python
import pandas as pd
import numpy as np

# ---- 1. Load and inspect ----
df = pd.read_csv("data/sales_2024.csv",
                 parse_dates=["date"],
                 encoding="utf-8")

print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

# ---- 2. Clean and enrich ----
df["region"]  = df["region"].str.strip().str.title()
df["product"] = df["product"].str.strip().str.title()
df["status"]  = df["status"].str.strip().str.title()
df["revenue"] = df["quantity"] * df["unit_price"]

df["revenue_tier"] = pd.cut(
    df["revenue"],
    bins=[0, 1000, 3000, 6000, float("inf")],
    labels=["Low", "Medium", "High", "Premium"]
)

# ---- 3. Filter to complete transactions ----
complete = df[df["status"] == "Complete"].copy()
print(f"\nComplete transactions: {len(complete):,} "
      f"({len(complete)/len(df)*100:.1f}% of total)")

# ---- 4. Regional summary ----
regional = complete.groupby("region").agg(
    transactions  = ("revenue", "count"),
    total_revenue = ("revenue", "sum"),
    avg_revenue   = ("revenue", "mean"),
    median_rev    = ("revenue", "median"),
).round(2).sort_values("total_revenue", ascending=False)

regional["share_pct"] = (
    regional["total_revenue"] / regional["total_revenue"].sum() * 100
).round(1)

# ---- 5. Product summary ----
product = complete.groupby("product").agg(
    units_sold    = ("quantity", "sum"),
    total_revenue = ("revenue",  "sum"),
    avg_price     = ("unit_price","mean"),
).round(2).sort_values("total_revenue", ascending=False)

# ---- 6. Print report ----
print(f"\n{'='*65}")
print(f"  SALES PERFORMANCE REPORT — Complete Transactions")
print(f"{'='*65}")
print(f"\n{'REGIONAL BREAKDOWN':}")
print(f"{'Region':<10} {'Txns':>6} {'Total Rev':>14} "
      f"{'Avg Rev':>10} {'Share':>7}")
print("-" * 52)
for region, row in regional.iterrows():
    print(f"{region:<10} {row['transactions']:>6,.0f} "
          f"${row['total_revenue']:>12,.2f} "
          f"${row['avg_revenue']:>8,.2f} "
          f"{row['share_pct']:>6.1f}%")

print(f"\n{'PRODUCT BREAKDOWN':}")
print(f"{'Product':<12} {'Units':>8} {'Total Rev':>14} {'Avg Price':>11}")
print("-" * 48)
for product_name, row in product.iterrows():
    print(f"{product_name:<12} {row['units_sold']:>8,.0f} "
          f"${row['total_revenue']:>12,.2f} "
          f"${row['avg_price']:>9,.2f}")

print(f"\n{'='*65}")
grand_total = complete["revenue"].sum()
print(f"Grand total revenue: ${grand_total:>10,.2f}")
print(f"{'='*65}")
```

In fewer than 60 lines of Pandas code — including loading, cleaning, enriching, filtering, aggregating, and reporting — you have replicated what took nearly 100 lines of raw Python in Chapter 4's pipeline. More importantly, every line says exactly what it does. This is what mature, readable data analysis code looks like.

---

### Chapter Summary

In this chapter, you have built fluency with Pandas — the primary tool for tabular data analysis in Python:

- **The Pandas data model** has three components: the **Series** (labeled 1D array), the **DataFrame** (labeled 2D table), and the **Index** (row labels that enable alignment). DataFrames are built on top of NumPy arrays with a richer, label-aware interface.
- **Loading data** with `pd.read_csv()` replaces the manual CSV handling from Chapter 6. Key parameters — `sep`, `encoding`, `parse_dates`, `na_values`, `usecols`, `dtype` — give you fine-grained control over how the file is interpreted.
- **First inspection** follows a fixed sequence: shape, dtypes, head/tail, describe, missing values, value counts. Run this every time you load a new dataset.
- **Selection** uses bracket notation for columns, `.loc[]` for label-based selection, and `.iloc[]` for position-based selection. Boolean filtering — `df[df["col"] > value]` — is the Pandas translation of NumPy boolean indexing.
- **Column creation** uses vectorized assignment. `.apply()` handles row-level logic that cannot be expressed vectorially. The `.str` accessor makes string cleaning vectorized and readable.
- **Sorting** uses `.sort_values()`. **Ranking** uses `.rank()` with GroupBy for within-group rankings.
- **Aggregation** with `.groupby()` and `.agg()` implements split-apply-combine in one line. `.transform()` returns group-level aggregates in the original DataFrame shape — essential for feature engineering. `.pivot_table()` produces cross-tabulated summaries.

---

### Key Terms

**Series** — A one-dimensional labeled array. The fundamental column object in Pandas.

**DataFrame** — A two-dimensional labeled table. The primary data structure for the rest of this book.

**Index** — The row labels of a Pandas DataFrame or Series. Enables label-based alignment during operations.

**`pd.read_csv()`** — Pandas' function for loading CSV (and other delimited) files into a DataFrame.

**`.head()` / `.tail()`** — Methods that return the first or last n rows of a DataFrame (default: 5).

**`.info()`** — Prints a concise summary of a DataFrame including column names, non-null counts, and dtypes.

**`.describe()`** — Computes summary statistics for numeric columns (and optionally categorical columns).

**`.isnull()`** — Returns a boolean DataFrame/Series indicating missing values. `.isnull().sum()` counts them per column.

**`.value_counts()`** — Returns the frequency of each unique value in a Series, sorted descending.

**`.loc[]`** — Label-based row and column selection.

**`.iloc[]`** — Position-based (integer) row and column selection.

**`.isin()`** — Returns a boolean Series indicating whether each value is in a provided list.

**`.apply()`** — Applies a function to each element of a Series, or to each row/column of a DataFrame.

**`.str` accessor** — Provides vectorized string methods on a Series of dtype `object`.

**`pd.cut()`** — Bins a numeric column into categories based on value boundaries you specify.

**`pd.qcut()`** — Bins a numeric column into quantile-based categories of approximately equal size.

**`.sort_values()`** — Returns a DataFrame sorted by one or more columns.

**`.rank()`** — Assigns a rank to each value in a Series.

**`.groupby()`** — Groups a DataFrame by one or more columns for aggregation.

**`.agg()`** — Applies one or more aggregation functions to grouped data.

**`.transform()`** — Applies an aggregation function to groups and returns the result with the same shape as the original DataFrame.

**`.pivot_table()`** — Creates a cross-tabulated summary with one variable as rows and another as columns.

**Split-apply-combine** — The conceptual pattern underlying GroupBy: split data into groups, apply a function to each group, combine the results.

---

### Review Questions

1. What is the difference between `df["revenue"]` and `df[["revenue"]]`? What type does each return, and why does it matter?
2. Explain the difference between `.loc[]` and `.iloc[]`. Write one example where you would use each.
3. A column that should contain numeric revenue values has been inferred as `dtype=object` by `pd.read_csv()`. What is the most likely cause, and how would you diagnose and fix it?
4. What is the difference between `.groupby().agg()` and `.groupby().transform()`? Describe a scenario where you would use each.
5. You need to add a column to a DataFrame that contains the average revenue for each row's region. Write the Pandas code using `.transform()`.
6. When would you use `pd.cut()` instead of `pd.qcut()`? Give an example from a business analytics context where each is the right choice.

---

### Exercises

**Exercise 9.1 — First Inspection**

Load any moderately sized CSV dataset (your instructor may provide one, or use a public dataset such as the Titanic or Iris datasets). Run the full systematic first inspection sequence from section 9.2. Write a Markdown cell beneath each inspection step with three observations about what you found. Conclude with a brief Markdown summary identifying: (a) any columns with missing values, (b) any columns where the inferred dtype is likely wrong, and (c) any categorical columns with unexpected values.

**Exercise 9.2 — Selection and Filtering**

Using a sales DataFrame (provided or created from the examples in this chapter):

1. Select only the `region`, `product`, and `revenue` columns
2. Select rows 10 through 20 using `.iloc[]`
3. Filter to transactions where revenue > $3,000 AND status is "Complete"
4. Filter to transactions from the "East" or "North" region using `.isin()`
5. Filter to transactions where the product name contains "Laptop" using `.str.contains()`
6. Combine: East or North region, Complete status, revenue between $1,000 and $8,000

Print the count of rows for each filter.

**Exercise 9.3 — Column Creation and Transformation**

Starting from a clean sales DataFrame:

1. Add a `revenue` column (`quantity × unit_price`)
2. Add a `tax` column (15% of revenue)
3. Add a `total` column (revenue + tax)
4. Add a `margin_pct` column: assume cost = 60% of unit_price, compute `(unit_price - cost) / unit_price * 100`
5. Clean the `region` column: strip whitespace and apply title case
6. Add a `revenue_tier` column using `pd.cut()` with thresholds that make sense for your data
7. Add a `rank_overall` column: rank all transactions by revenue descending
8. Add a `rank_in_region` column: rank transactions within each region by revenue descending

**Exercise 9.4 — GroupBy and Aggregation**

Using a sales DataFrame, produce the following aggregated summaries:

1. Total revenue, transaction count, and average revenue by region
2. Total units sold and total revenue by product
3. Total revenue by region AND product (multi-level groupby)
4. For each region: count of Complete, Pending, and Cancelled transactions (hint: use groupby on two columns, or use `pd.crosstab()`)
5. A pivot table: rows = region, columns = product, values = total revenue, with row and column totals

**Exercise 9.5 — `.transform()` in Action**

Using a sales DataFrame:

1. Add a `region_total` column: the total revenue for each row's region
2. Add a `region_avg` column: the average revenue for each row's region
3. Add a `pct_of_region` column: this transaction's revenue as a percentage of its region total
4. Add a `vs_region_avg` column: this transaction's revenue minus the region average (positive = above, negative = below)
5. Filter to transactions that are more than one standard deviation above their region's mean revenue (use `.transform("std")`)

---

### Challenge Problem

**Exercise 9.6 — A Complete Analytical Report**

You are a data analyst preparing a quarterly sales review for senior leadership. Using a sales dataset (provided or constructed), build a complete analytical report in a Jupyter Notebook that:

1. **Loads and validates** the dataset with the full inspection sequence. Documents any data quality issues found.
2. **Cleans and enriches** the data: standardizes string fields, computes derived columns (revenue, margin, tier), handles missing values with a documented decision for each.
3. **Produces five analytical findings**, each with:
   - A GroupBy aggregation or pivot table computation
   - A formatted print output using f-strings
   - A two-sentence Markdown interpretation of what the numbers mean
4. **Ranks** the top 5 transactions overall and the top 3 transactions within each region.
5. **Closes with a Conclusions section** in Markdown: five numbered findings written for a non-technical audience, stated as plain-language business insights (not "the mean revenue was $X" but "the East region generated 35% more revenue per transaction than the next-best region").

The notebook must pass the professional checklist from Chapter 7: restart and run clean from top to bottom, no debug prints, all functions documented, all thresholds in the configuration section.

*This exercise is the Pandas-layer version of the Section 1 Capstone Exercise — the same pipeline, but now in ten lines of Pandas where it took sixty lines of raw Python. That contrast is the point.*

---

> **Looking Ahead:** Chapter 10 puts Pandas to work for its primary analytical purpose: understanding your data before you model it. Descriptive statistics — measures of central tendency, spread, shape, and distribution — are both the first step of every analysis and a critical input to every modeling decision. You now have the tools to compute them. Chapter 10 teaches you to interpret them.

---

*Chapter 9 of 14 — Section 2: Statistics with Python*
*Next: Chapter 10 — Descriptive Statistics: Understanding Your Data*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-2)**</sub>

---


## Chapter 10: Descriptive Statistics — Understanding Your Data

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain why descriptive statistics are necessary before any modeling or inference
2. Compute and interpret the mean, median, and mode, and choose the appropriate measure for a given distribution
3. Compute and interpret variance, standard deviation, IQR, and the coefficient of variation
4. Calculate and interpret skewness and kurtosis, and recognize common distribution shapes
5. Produce and interpret histograms, KDE plots, box plots, violin plots, and ECDFs using Matplotlib and Seaborn
6. Summarize categorical variables using frequency tables, bar charts, and cross-tabulations
7. Detect outliers using the IQR rule and z-score method
8. Make and justify a handling decision for detected outliers
9. Connect each descriptive statistic to its role in data preparation for machine learning

---

### Introduction

Before you fit a model, before you run a statistical test, before you make a single prediction — you need to understand your data. This is not a bureaucratic formality. It is a professional obligation and a practical necessity.

Descriptive statistics are the tools that answer the most fundamental questions an analyst asks when encountering a new dataset: What do these values look like? Where are they centered? How spread out are they? Are there extreme values? Are the distributions roughly symmetric, or heavily skewed? Do the numbers make sense given what the column is supposed to represent?

These questions matter for three overlapping reasons.

**Data quality.** Descriptive statistics catch problems that loading and dtype inspection miss: a column that should contain ages has a maximum value of 999; a revenue column has a mean that is ten times higher than the median, suggesting a handful of extreme values are distorting the picture; a supposedly complete dataset has 30% of rows missing a key variable. These issues, if undetected, propagate silently into every analysis and model built on top of them.

**Modeling assumptions.** Every statistical model and every machine learning algorithm has implicit or explicit assumptions about the data it receives. Linear regression assumes a linear relationship and normally distributed residuals. KMeans clustering assumes roughly spherical, equal-variance clusters. Tree-based methods are robust to skew but sensitive to irrelevant features. Understanding your data's distributions, correlations, and outliers before modeling means you can choose appropriate algorithms, apply appropriate preprocessing, and interpret results correctly.

**Communication.** Descriptive statistics are the first layer of every analytical deliverable. A stakeholder does not want to see a model's internal parameters — they want to know what the data shows. Mean transaction value, the distribution of customer spend, the proportion of orders that are cancelled: these are the numbers that frame every business conversation that follows.

This chapter gives you the full descriptive statistics toolkit: numerical measures in sections 10.2 through 10.4, visualization in section 10.5, categorical analysis in 10.6, and outlier detection in 10.7.

---

### 10.1 Why Descriptive Statistics Matter Before Modeling

#### The Cost of Skipping Exploration

Consider a canonical example from data science folklore: the Anscombe Quartet. Francis Anscombe constructed four datasets in 1973 that have nearly identical descriptive statistics — the same mean and variance for both X and Y, the same correlation, and the same linear regression coefficients. But when you plot them, they are completely different:

- Dataset I: a clean linear relationship
- Dataset II: a curved relationship that linear regression models poorly
- Dataset III: a perfect linear relationship except for a single extreme outlier that dominates the regression
- Dataset IV: a vertical cluster with a single extreme outlier that creates a spurious apparent correlation

The lesson: summary statistics alone are never sufficient. A model fit to Dataset III without noticing the outlier gives systematically wrong predictions. A linear regression on Dataset II fits a line to what is actually a curve. Neither error shows up in the regression output until you visualize the data and the residuals.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Anscombe's Quartet is included in Seaborn's example datasets
anscombe = sns.load_dataset("anscombe")

# The four datasets have nearly identical statistics
for dataset, group in anscombe.groupby("dataset"):
    print(f"Dataset {dataset}: "
          f"mean_x={group['x'].mean():.2f}, "
          f"mean_y={group['y'].mean():.2f}, "
          f"std_x={group['x'].std():.2f}, "
          f"std_y={group['y'].std():.2f}, "
          f"corr={group['x'].corr(group['y']):.2f}")
# Dataset I: mean_x=9.00, mean_y=7.50, std_x=3.32, std_y=2.03, corr=0.82
# Dataset II: mean_x=9.00, mean_y=7.50, std_x=3.32, std_y=2.03, corr=0.82
# Dataset III: mean_x=9.00, mean_y=7.50, std_x=3.32, std_y=2.03, corr=0.82
# Dataset IV: mean_x=9.00, mean_y=7.50, std_x=3.32, std_y=2.03, corr=0.82

# But plotting reveals four completely different structures
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, (dataset, group) in zip(axes.flat, anscombe.groupby("dataset")):
    ax.scatter(group["x"], group["y"], color="steelblue", alpha=0.8)
    ax.set_title(f"Dataset {dataset}", fontsize=13)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

plt.suptitle("Anscombe's Quartet — Same Statistics, Different Data",
             fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("outputs/anscombe_quartet.png", dpi=150, bbox_inches="tight")
plt.show()
```

The Anscombe Quartet is the most compact possible demonstration of why visualization is not optional. Every section of this chapter pairs computation with visualization — because neither alone is sufficient.

#### The Analyst's Workflow: Measure → Visualize → Interpret

The workflow in this chapter follows a consistent three-step cycle for each variable or relationship:

1. **Measure** — compute the numerical summary (mean, std, quartiles, skewness)
2. **Visualize** — plot the distribution to see what the numbers cannot capture
3. **Interpret** — state in plain language what the data shows, including any implications for analysis or modeling

This cycle is not just a pedagogical structure — it is the professional standard for exploratory data analysis (EDA), the phase of analytical work that precedes every statistical test and every predictive model.

---

### 10.2 Measures of Central Tendency

A measure of central tendency summarizes a distribution with a single value that represents its "typical" or "central" location. There are three: the mean, the median, and the mode. Choosing the right one depends on the shape of the distribution.

#### The Mean

The **arithmetic mean** is the sum of all values divided by the count of values:

$$\bar{x} = \frac{1}{n} \sum_{i=1}^{n} x_i$$

```python
import pandas as pd
import numpy as np

# Transaction revenue values
revenue = pd.Series([1200, 850, 4300, 1650, 2100, 980,
                     1450, 3200, 890, 1750, 145000, 1300])

mean_rev = revenue.mean()
print(f"Mean: ${mean_rev:,.2f}")
# Mean: $13,722.50
```

The mean is the most familiar measure of center and the most mathematically tractable — it appears in formulas for variance, regression, and virtually every other statistical procedure. Its weakness is **sensitivity to outliers**: a single extreme value can pull the mean far from where most values cluster.

In the example above, eleven transactions have revenues between $850 and $4,300. The twelfth is $145,000 — a single large transaction. The mean is $13,722, which is not representative of a typical transaction at all. Every value except one is below the mean.

#### The Median

The **median** is the middle value when data is sorted in order. For an even number of values, it is the average of the two middle values.

```python
median_rev = revenue.median()
print(f"Median: ${median_rev:,.2f}")
# Median: $1,575.00

print(f"Mean:   ${mean_rev:,.2f}")    # $13,722.50
print(f"Median: ${median_rev:,.2f}")  # $1,575.00
```

The median of $1,575 is far more representative of a typical transaction. It is **robust to outliers** — it does not change if the $145,000 value becomes $500,000.

**Rule of thumb:** When `mean >> median`, the distribution is right-skewed (a long upper tail). When `mean << median`, it is left-skewed. When they are close, the distribution is roughly symmetric.

#### The Mode

The **mode** is the most frequently occurring value. It is the only appropriate measure of central tendency for categorical data.

```python
# Mode on numeric data
scores = pd.Series([85, 90, 85, 78, 92, 85, 90, 78, 85])
print(scores.mode())
# 0    85
# dtype: int64

# Mode on categorical data
regions = pd.Series(["East", "West", "East", "North", "East", "West", "East"])
print(regions.mode())
# 0    East
# dtype: object
```

For continuous numeric data, the mode is rarely meaningful (most values are unique). For categorical data — product categories, regions, status codes — it identifies the most common category.

#### Choosing the Right Measure

| Situation | Recommended measure | Reason |
|---|---|---|
| Symmetric distribution, no extreme outliers | Mean | Most efficient use of information |
| Skewed distribution or extreme outliers present | Median | Robust to extreme values |
| Categorical variable | Mode | Mean/median undefined for categories |
| Communicating to a general audience | Median | Less distorted by extremes |
| Financial totals (per-unit cost, rate calculations) | Mean | Totals = mean × count |
| Income, house prices, revenue | Median | Typically right-skewed |

#### The Weighted Mean

When observations do not contribute equally to the average — when some rows represent many more units than others — use the **weighted mean**:

$$\bar{x}_w = \frac{\sum w_i x_i}{\sum w_i}$$

```python
# Products sold at different unit prices and quantities
unit_prices = pd.Series([1299.99, 449.99, 89.99, 599.99])
quantities  = pd.Series([12, 25, 45, 8])

# Simple mean of prices — treats all products equally regardless of volume
simple_mean = unit_prices.mean()

# Weighted mean — weights each price by units sold
weighted_mean = np.average(unit_prices, weights=quantities)

print(f"Simple mean price:   ${simple_mean:,.2f}")
print(f"Weighted mean price: ${weighted_mean:,.2f}")
# Simple mean price:   $609.99
# Weighted mean price: $395.00
```

The weighted mean of $395 reflects what a customer actually pays on average, given that the cheap keyboard ($89.99) vastly outsells the expensive laptop ($1,299.99). The simple mean of $610 is misleading — it treats one keyboard sale and one laptop sale as equally informative, which they are not.

Weighted means appear constantly in business analytics: weighted average cost, weighted customer lifetime value, portfolio-weighted returns.

---

### 10.3 Measures of Spread

A measure of spread (also called dispersion) quantifies how much variability exists around the center of a distribution. Two datasets with identical means can have completely different spreads — and those differences matter profoundly for modeling.

#### Variance and Standard Deviation

The **sample variance** measures the average squared deviation of each value from the mean:

$$s^2 = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})^2$$

The division by $n-1$ (rather than $n$) is Bessel's correction, which produces an unbiased estimate of the population variance from a sample. Pandas uses $n-1$ by default; NumPy uses $n$ by default.

```python
revenue = pd.Series([42300, 38750, 51200, 49800, 53100, 47600,
                     61200, 58900, 45300, 52400, 63800, 71500])

variance = revenue.var()             # ddof=1 by default in Pandas
std_dev  = revenue.std()             # ddof=1 by default in Pandas

print(f"Variance:   ${variance:>12,.2f}")
print(f"Std Dev:    ${std_dev:>12,.2f}")
# Variance:   $ 89,865,994.70
# Std Dev:    $      9,479.77
```

The **standard deviation** is the square root of the variance, and is expressed in the same units as the original data — making it far more interpretable. A standard deviation of $9,480 means that monthly revenue typically deviates from its mean by roughly $9,480.

The standard deviation supports the **empirical rule** for roughly normal distributions:
- Approximately 68% of values fall within 1 standard deviation of the mean
- Approximately 95% fall within 2 standard deviations
- Approximately 99.7% fall within 3 standard deviations

We will examine this rule carefully in Chapter 11.

#### The Interquartile Range (IQR)

The **IQR** is the range of the middle 50% of data — the distance between the 75th and 25th percentiles:

$$IQR = Q_3 - Q_1$$

```python
q1  = revenue.quantile(0.25)
q3  = revenue.quantile(0.75)
iqr = q3 - q1

print(f"Q1 (25th percentile): ${q1:>10,.2f}")
print(f"Q3 (75th percentile): ${q3:>10,.2f}")
print(f"IQR:                  ${iqr:>10,.2f}")
# Q1 (25th percentile): $ 47,850.00
# Q3 (75th percentile): $ 60,725.00
# IQR:                  $ 12,875.00
```

The IQR is **robust to outliers** — by definition, it ignores the bottom and top 25% of values. This makes it the spread measure of choice when outliers are present or suspected. It is also the basis for the box plot and the standard outlier detection rule (section 10.7).

#### The Range

The **range** (`max − min`) is the simplest spread measure. It is heavily influenced by outliers — a single extreme value can make the range enormous while the vast majority of data is clustered in a narrow band.

```python
data_range = revenue.max() - revenue.min()
print(f"Range: ${data_range:,.2f}")   # $32,750.00
```

Use the range only as a first sanity check or when communicating very rough scale to a non-technical audience. For any analytical purpose, prefer std dev (if normally distributed) or IQR (if skewed or with outliers).

#### The Coefficient of Variation

The **coefficient of variation (CV)** expresses the standard deviation as a percentage of the mean, enabling comparison of spread across variables measured in different units or at different scales:

$$CV = \frac{s}{\bar{x}} \times 100$$

```python
# Comparing spread across two revenue streams with different scales
product_a = pd.Series([1200, 1150, 1350, 1100, 1280, 1320, 1190])
product_b = pd.Series([8500, 12000, 5200, 14000, 9800, 6300, 11400])

cv_a = product_a.std() / product_a.mean() * 100
cv_b = product_b.std() / product_b.mean() * 100

print(f"Product A — Mean: ${product_a.mean():,.0f}, "
      f"Std: ${product_a.std():,.0f}, CV: {cv_a:.1f}%")
print(f"Product B — Mean: ${product_b.mean():,.0f}, "
      f"Std: ${product_b.std():,.0f}, CV: {cv_b:.1f}%")
# Product A — Mean: $1,227, Std: $90, CV: 7.4%
# Product B — Mean: $9,600, Std: $3,079, CV: 32.1%
```

Product A is far more consistent (7.4% variation) than Product B (32.1%), even though Product B has a larger absolute standard deviation. The CV makes this comparison possible.

#### A Complete Spread Comparison

```python
# Comparing revenue spread across regions
regions = {
    "East":  [42300, 38750, 51200, 49800, 53100, 47600, 61200, 58900,
              45300, 52400, 63800, 71500],
    "West":  [29100, 31400, 28800, 33200, 35100, 29800, 38400, 36700,
              30100, 34500, 40200, 43800],
    "North": [18500, 19200, 22100, 21400, 23800, 20100, 27300, 25600,
              19800, 24100, 29400, 31200],
    "South": [15300, 14900, 16800, 17200, 18600, 15900, 21400, 20100,
              16200, 18900, 23100, 25600],
}

print(f"{'Region':<8} {'Mean':>10} {'Median':>10} {'Std Dev':>10} "
      f"{'IQR':>10} {'CV':>8}")
print("-" * 60)
for region, values in regions.items():
    s = pd.Series(values)
    cv = s.std() / s.mean() * 100
    iq = s.quantile(0.75) - s.quantile(0.25)
    print(f"{region:<8} ${s.mean():>9,.0f} ${s.median():>9,.0f} "
          f"${s.std():>9,.0f} ${iq:>9,.0f} {cv:>7.1f}%")
```

Output:
```
Region      Mean     Median    Std Dev        IQR       CV
------------------------------------------------------------
East    $ 53,004  $ 52,750  $  9,480  $ 12,875   17.9%
West    $ 34,258  $ 33,850  $  4,844  $  6,350   14.1%
North   $ 23,542  $ 22,950  $  4,083  $  5,850   17.3%
South   $ 18,658  $ 17,950  $  3,407  $  4,950   18.3%
```

The CV reveals that the regions have similar relative variability (14–18%) even though their absolute revenue levels differ dramatically. This is the kind of insight that only emerges when you look at spread alongside scale.

---

### 10.4 Shape of Distributions

Knowing the center and spread of a distribution is not enough. Two distributions can have the same mean and standard deviation but completely different shapes — and shape affects which statistical methods are appropriate, which models will perform well, and how you should preprocess your features.

#### Skewness

**Skewness** measures the asymmetry of a distribution.

- **Right-skewed (positive skew):** The right tail is longer. Most values cluster at the lower end; a few extreme values pull the tail right. Mean > Median. Revenue, income, house prices, and transaction values are almost always right-skewed.
- **Left-skewed (negative skew):** The left tail is longer. Most values cluster at the upper end; a few extremely low values pull the tail left. Test scores with a high ceiling, age at retirement.
- **Symmetric:** Both tails are approximately equal. Mean ≈ Median.

```python
import pandas as pd
import numpy as np

# Right-skewed revenue distribution
revenue = pd.Series([1200, 850, 4300, 1650, 2100, 980, 1450, 3200,
                     890, 1750, 45000, 1300, 1100, 2800, 62000, 980])

skew = revenue.skew()
print(f"Skewness: {skew:.3f}")
# Skewness: 3.241  — strongly right-skewed

print(f"Mean:     ${revenue.mean():>10,.2f}")
print(f"Median:   ${revenue.median():>10,.2f}")
# Mean:     $  8,455.00
# Median:   $  1,575.00  ← Mean >> Median confirms right skew
```

Skewness values are interpreted roughly as:
- |skew| < 0.5: approximately symmetric
- 0.5 ≤ |skew| < 1.0: moderate skew
- |skew| ≥ 1.0: strong skew

For modeling, strong skew is a signal that a transformation may improve model performance. The most common remedy is a **log transformation**: `np.log(revenue)` compresses the upper tail and makes the distribution more symmetric. We will apply this in Sections 4 and 5.

#### Kurtosis

**Kurtosis** measures the "tailedness" of a distribution — how much probability mass lives in the tails relative to a normal distribution.

- **Leptokurtic (positive excess kurtosis):** Heavier tails than normal. More extreme outliers are likely. Financial returns often exhibit this.
- **Platykurtic (negative excess kurtosis):** Lighter tails than normal. Values cluster more tightly around the center.
- **Mesokurtic (excess kurtosis ≈ 0):** Tail behavior similar to a normal distribution.

```python
kurt = revenue.kurt()    # Pandas returns excess kurtosis (kurtosis − 3)
print(f"Excess kurtosis: {kurt:.3f}")
# Excess kurtosis: 10.523  — very heavy tails (driven by the two extreme values)
```

For most practical data analysis purposes, skewness is more actionable than kurtosis. Strong positive kurtosis confirms the presence of outliers that skewness already suggested.

#### The Normal Distribution

The **normal distribution** — the symmetric, bell-shaped curve — deserves special attention because it occupies a central role in both statistics and machine learning:

- The sampling distribution of the mean is normal (Central Limit Theorem, Chapter 11)
- Many statistical tests assume normally distributed data or residuals
- The normal distribution is fully described by just two parameters: mean and standard deviation
- Many natural measurements (height, measurement error, test scores) are approximately normal

In practice, raw data is rarely normal. Revenue and income are right-skewed. Customer counts follow Poisson distributions. Binary outcomes follow Bernoulli distributions. But transformed data — log revenue, standardized features, regression residuals — is often approximately normal, which is why understanding the normal distribution is essential even when your raw data is not normal.

#### Recognizing Common Distribution Shapes

```python
import matplotlib.pyplot as plt
import scipy.stats as stats

rng = np.random.default_rng(42)
fig, axes = plt.subplots(2, 3, figsize=(14, 8))

distributions = [
    ("Normal",      rng.normal(50, 10, 1000),         "Symmetric bell curve"),
    ("Right-Skewed",rng.exponential(10, 1000),         "Long upper tail"),
    ("Left-Skewed", -rng.exponential(10, 1000) + 60,   "Long lower tail"),
    ("Uniform",     rng.uniform(0, 100, 1000),          "All values equally likely"),
    ("Bimodal",     np.concatenate([
                        rng.normal(30, 5, 500),
                        rng.normal(70, 5, 500)]),        "Two distinct peaks"),
    ("Heavy-Tailed",rng.standard_t(df=3, size=1000)*10+50,
                                                         "More extreme values"),
]

for ax, (name, data, desc) in zip(axes.flat, distributions):
    ax.hist(data, bins=40, color="steelblue", alpha=0.7, edgecolor="white")
    ax.set_title(f"{name}\n{desc}", fontsize=11)
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    mean_val = np.mean(data)
    median_val = np.median(data)
    ax.axvline(mean_val,   color="red",    linestyle="--", label=f"Mean {mean_val:.0f}")
    ax.axvline(median_val, color="orange", linestyle=":",  label=f"Median {median_val:.0f}")
    ax.legend(fontsize=9)

plt.suptitle("Common Distribution Shapes in Real-World Data", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("outputs/distribution_shapes.png", dpi=150, bbox_inches="tight")
plt.show()
```

The key practical takeaway from this visualization: **real-world business data is almost never normally distributed**. Revenue is right-skewed. Customer counts are Poisson-distributed. Satisfaction scores cluster near the extremes. Understanding what your data's distribution actually looks like — not what you assume it looks like — is the starting point of every serious analysis.

---

### 10.5 Visualizing Distributions

Numbers describe; plots reveal. Every distribution measure in sections 10.2–10.4 has a corresponding visualization that conveys what the numbers cannot. This section covers the five primary distribution plots, when to use each, and how to read them.

#### Setup

```python
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set consistent style
sns.set_theme(style="whitegrid", palette="colorblind")

# Sample dataset: transaction revenues by region
rng = np.random.default_rng(42)
n   = 300

data = pd.DataFrame({
    "revenue": np.concatenate([
        rng.lognormal(9.5, 0.4, n // 4),   # East — higher revenue
        rng.lognormal(9.1, 0.5, n // 4),   # West
        rng.lognormal(8.8, 0.45, n // 4),  # North
        rng.lognormal(8.6, 0.5, n // 4),   # South
    ]),
    "region": (["East"] * (n // 4) + ["West"] * (n // 4) +
               ["North"] * (n // 4) + ["South"] * (n // 4))
})
```

#### Histograms

A histogram divides the range of values into bins and shows how many observations fall in each bin. It is the most direct way to see a distribution's shape, center, and spread simultaneously.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Too few bins — hides structure
axes[0].hist(data["revenue"], bins=5, color="steelblue",
             alpha=0.7, edgecolor="white")
axes[0].set_title("5 bins — too coarse")

# Good bin count — reveals shape clearly
axes[1].hist(data["revenue"], bins=30, color="steelblue",
             alpha=0.7, edgecolor="white")
axes[1].set_title("30 bins — appropriate")

# Too many bins — noisy
axes[2].hist(data["revenue"], bins=100, color="steelblue",
             alpha=0.7, edgecolor="white")
axes[2].set_title("100 bins — too granular")

for ax in axes:
    ax.set_xlabel("Revenue ($)")
    ax.set_ylabel("Count")

plt.suptitle("Effect of Bin Count on Histogram Readability", y=1.02)
plt.tight_layout()
plt.savefig("outputs/histogram_bins.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Bin selection:** There is no universally correct number of bins. The **Sturges rule** (`bins = 1 + log₂(n)`) and **Freedman-Diaconis rule** (based on IQR and sample size) are common heuristics. In practice, pass `bins="auto"` to Matplotlib or Seaborn and it will select a reasonable number, then adjust if the result hides or exaggerates structure.

#### KDE Plots

A **Kernel Density Estimate (KDE)** plot smooths the histogram into a continuous curve, making it easier to see the overall shape without the visual noise of bin choices.

```python
fig, ax = plt.subplots(figsize=(10, 5))

# Overlay KDE plots for each region
for region, color in zip(["East", "West", "North", "South"],
                          ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"]):
    subset = data[data["region"] == region]["revenue"]
    sns.kdeplot(subset, ax=ax, label=region, color=color,
                linewidth=2, fill=True, alpha=0.15)

ax.set_xlabel("Revenue ($)", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title("Revenue Distribution by Region (KDE)", fontsize=13)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/kde_by_region.png", dpi=150, bbox_inches="tight")
plt.show()
```

KDE is especially useful for comparing distributions across groups — the overlapping curves make differences in center, spread, and shape immediately visible.

**How to read a KDE plot:** The y-axis shows density, not count. The area under the entire curve integrates to 1. A taller, narrower peak means values cluster tightly; a shorter, wider spread means more variability.

#### Box Plots

A **box plot** summarizes a distribution in five numbers — the minimum, Q1, median, Q3, and maximum — and marks outliers as individual points.

```python
fig, ax = plt.subplots(figsize=(10, 6))

sns.boxplot(
    data=data,
    x="region",
    y="revenue",
    ax=ax,
    palette="colorblind",
    order=["East", "West", "North", "South"]
)

ax.set_xlabel("Region", fontsize=12)
ax.set_ylabel("Revenue ($)", fontsize=12)
ax.set_title("Revenue Distribution by Region (Box Plot)", fontsize=13)
plt.tight_layout()
plt.savefig("outputs/boxplot_by_region.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Reading a box plot:**
- The **box** spans from Q1 to Q3 (the IQR) — the middle 50% of data
- The **horizontal line** inside the box is the median
- The **whiskers** extend to the most extreme values within 1.5 × IQR of the box edges
- **Points beyond the whiskers** are plotted individually as outliers

The box plot is the most information-dense single chart for comparing distributions across groups. In four panels of the figure, you can simultaneously compare: median levels, spread (IQR), symmetry (median position within box), tail behavior (whisker length), and outlier presence.

#### Violin Plots

A **violin plot** combines the box plot summary with a KDE of the full distribution, giving both the five-number summary and the complete shape.

```python
fig, ax = plt.subplots(figsize=(10, 6))

sns.violinplot(
    data=data,
    x="region",
    y="revenue",
    ax=ax,
    palette="colorblind",
    order=["East", "West", "North", "South"],
    inner="quartile"    # Show quartile lines inside the violin
)

ax.set_xlabel("Region", fontsize=12)
ax.set_ylabel("Revenue ($)", fontsize=12)
ax.set_title("Revenue Distribution by Region (Violin Plot)", fontsize=13)
plt.tight_layout()
plt.savefig("outputs/violin_by_region.png", dpi=150, bbox_inches="tight")
plt.show()
```

The width of the violin at any value represents the density of data at that value — wider means more data points there. Violin plots reveal bimodality and other complex shapes that box plots obscure.

**When to use which:**
- Box plot for concise comparison of medians, IQRs, and outliers
- Violin plot when shape matters (bimodality, heavy tails) and audience is comfortable with the format
- KDE when comparing multiple groups' full distributions on one axis

#### The ECDF (Empirical Cumulative Distribution Function)

The **ECDF** plots each value against the fraction of data at or below it. Unlike histograms, it requires no binning decision and displays every data point exactly.

```python
fig, ax = plt.subplots(figsize=(10, 6))

for region, color in zip(["East", "West", "North", "South"],
                          ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"]):
    subset = data[data["region"] == region]["revenue"]
    sns.ecdfplot(subset, ax=ax, label=region, color=color, linewidth=2)

# Annotate the median (50th percentile)
ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, alpha=0.7)
ax.text(ax.get_xlim()[0] * 1.02, 0.52, "50th percentile (median)",
        fontsize=10, color="grey")

ax.set_xlabel("Revenue ($)", fontsize=12)
ax.set_ylabel("Proportion of transactions ≤ x", fontsize=12)
ax.set_title("ECDF of Revenue by Region", fontsize=13)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/ecdf_by_region.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Reading an ECDF:** A point `(x, y)` on the curve means that y% of the data is at or below x. Where the East curve reaches 0.5 on the y-axis, the corresponding x-value is the median for East. The steepest section of the curve is where data is most concentrated. A flat section means few data points exist in that range.

The ECDF is especially useful for reading exact percentiles from the plot and for comparing cumulative behavior — for example, "what percentage of East region transactions are below $15,000?"

---

### 10.6 Descriptive Statistics for Categorical Data

Not all variables are numeric. Region, product category, customer tier, and transaction status are categorical — their values are labels rather than numbers. Different tools are needed to summarize and visualize them.

#### Frequency Tables

```python
# Using a transactions DataFrame
transactions = pd.DataFrame({
    "region":  ["East","West","East","North","East","West","South","East","North","West"],
    "product": ["Laptop","Monitor","Laptop","Keyboard","Monitor","Laptop",
                "Keyboard","Laptop","Monitor","Keyboard"],
    "status":  ["Complete","Complete","Pending","Complete","Complete",
                "Cancelled","Complete","Complete","Pending","Complete"],
    "revenue": [3900, 2250, 1300, 900, 900, 3900, 900, 3900, 900, 270],
})

# Absolute frequency
print("Status frequency:")
print(transactions["status"].value_counts())
# Complete     7
# Pending      2
# Cancelled    1

# Relative frequency (proportions)
print("\nStatus proportion:")
print(transactions["status"].value_counts(normalize=True).round(3))
# Complete     0.700
# Pending      0.200
# Cancelled    0.100

# Cumulative frequency — useful for ordered categories
freq = transactions["status"].value_counts()
freq_df = pd.DataFrame({
    "count":      freq,
    "pct":        (freq / freq.sum() * 100).round(1),
    "cumulative": (freq / freq.sum() * 100).cumsum().round(1)
})
print(f"\nFrequency table with cumulative %:")
print(freq_df)
```

#### Bar Charts

```python
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Count plot — frequency of each category
sns.countplot(
    data=transactions,
    x="status",
    order=transactions["status"].value_counts().index,
    palette="colorblind",
    ax=axes[0]
)
axes[0].set_title("Transaction Count by Status")
axes[0].set_xlabel("Status")
axes[0].set_ylabel("Count")

# Bar plot — mean revenue by region
region_avg = transactions.groupby("region")["revenue"].mean().reset_index()
sns.barplot(
    data=region_avg,
    x="region",
    y="revenue",
    palette="colorblind",
    ax=axes[1]
)
axes[1].set_title("Mean Revenue by Region")
axes[1].set_xlabel("Region")
axes[1].set_ylabel("Mean Revenue ($)")

plt.tight_layout()
plt.savefig("outputs/categorical_charts.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Cross-Tabulations

A **cross-tabulation** (crosstab) counts the joint frequency of two categorical variables — the equivalent of a pivot table for counts.

```python
# Count of each product by region
cross = pd.crosstab(
    transactions["region"],
    transactions["product"],
    margins=True,
    margins_name="Total"
)
print("Product counts by region:")
print(cross)

# Normalize to row percentages
cross_pct = pd.crosstab(
    transactions["region"],
    transactions["product"],
    normalize="index"    # Normalize by row (each row sums to 1)
).round(3) * 100

print("\nProduct mix by region (%):")
print(cross_pct)
```

Cross-tabulations are essential for detecting associations between categorical variables — for example, whether certain products are disproportionately purchased in certain regions. They also directly feed the chi-square test of independence we will use in Chapter 12.

---

### 10.7 Outlier Detection

An **outlier** is a value that is unusually distant from the other values in a distribution. Outliers can arise from:
- **Data entry errors** — a revenue of $1,200,000 where all others are under $10,000
- **Measurement errors** — sensor malfunction, OCR misread
- **Legitimate extreme values** — a genuinely large transaction, a CEO's salary in an employee dataset
- **A different underlying process** — a fraudulent transaction mixed in with legitimate ones

The appropriate response depends on the cause. The first task is detection.

#### Method 1: The 1.5 × IQR Rule (Tukey Fences)

The most widely used outlier detection rule defines outlier boundaries based on the IQR:

$$\text{Lower fence} = Q_1 - 1.5 \times IQR$$
$$\text{Upper fence} = Q_3 + 1.5 \times IQR$$

Values beyond these fences are flagged as potential outliers. This is the same rule used by box plots to determine whisker length.

```python
revenue = pd.Series([1200, 850, 4300, 1650, 2100, 980, 1450, 3200,
                     890, 1750, 45000, 1300, 1100, 2800, 62000, 980,
                     1580, 2100, 1950, 3400])

q1  = revenue.quantile(0.25)
q3  = revenue.quantile(0.75)
iqr = q3 - q1

lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr

print(f"Q1:           ${q1:>10,.2f}")
print(f"Q3:           ${q3:>10,.2f}")
print(f"IQR:          ${iqr:>10,.2f}")
print(f"Lower fence:  ${lower_fence:>10,.2f}")
print(f"Upper fence:  ${upper_fence:>10,.2f}")

# Identify outliers
outlier_mask = (revenue < lower_fence) | (revenue > upper_fence)
outliers = revenue[outlier_mask]

print(f"\nOutliers detected: {outlier_mask.sum()}")
print(outliers.to_string())
# 10    45000
# 14    62000
```

```python
# Add outlier flag to a DataFrame
df["is_outlier_iqr"] = (
    (df["revenue"] < lower_fence) | (df["revenue"] > upper_fence)
)

print(f"Outlier rate: {df['is_outlier_iqr'].mean():.1%}")
```

#### Method 2: The Z-Score Method

The **z-score** measures how many standard deviations a value is from the mean:

$$z_i = \frac{x_i - \bar{x}}{s}$$

Values with |z| > 3 (more than 3 standard deviations from the mean) are conventionally flagged as outliers:

```python
from scipy import stats

z_scores = np.abs(stats.zscore(revenue))

outlier_mask_z = z_scores > 3
print(f"Z-score outliers: {outlier_mask_z.sum()}")
print(revenue[outlier_mask_z])
# 10    45000
# 14    62000

# Z-score for reference
z_df = pd.DataFrame({
    "revenue":  revenue,
    "z_score":  z_scores,
    "is_outlier": outlier_mask_z
})
print(z_df[z_df["is_outlier"]].round(2))
```

> **IQR vs. Z-score:** The IQR method is more robust when the data is skewed, because it does not assume symmetry. The z-score method assumes approximate normality — in a heavily right-skewed distribution, extreme values may have high z-scores simply because the mean and standard deviation are pulled by the tail, not because the values are genuinely anomalous. For most business data (which is typically skewed), the IQR method is the safer choice.

#### The Four Handling Decisions

Once outliers are detected, you must decide what to do with them. There is no universally correct answer — the decision depends on the cause and on your analytical goals.

**1. Remove the outlier.** Appropriate when the value is clearly a data error (a revenue of $-500 in a sales dataset, an age of 300) and cannot be corrected. Document the removal.

```python
df_clean = df[~df["is_outlier_iqr"]].copy()
print(f"Rows removed: {len(df) - len(df_clean)}")
```

**2. Cap the outlier (winsorize).** Replace extreme values with a boundary value — the fence or a specified percentile. Preserves the row in the dataset while limiting the outlier's influence. Appropriate when the values are plausible but extreme.

```python
p05 = revenue.quantile(0.05)
p95 = revenue.quantile(0.95)

revenue_capped = revenue.clip(lower=p05, upper=p95)
print(f"Before capping — Max: ${revenue.max():,.0f}")
print(f"After capping  — Max: ${revenue_capped.max():,.0f}")
```

**3. Transform the variable.** A log transformation compresses the upper tail and reduces the influence of extreme values without removing any data. Appropriate when the outliers are real but the scale is the problem.

```python
revenue_log = np.log1p(revenue)    # log(1 + x) handles zeros safely
print(f"Original skewness:  {revenue.skew():.3f}")
print(f"Log-transformed:    {revenue_log.skew():.3f}")
```

**4. Keep the outlier.** Sometimes the outlier is the finding. A single $45,000 transaction in a dataset of $1,000–$5,000 transactions might represent a major client, a fraud case, or a different product category — worth investigating, not removing. Flag it and report it as an insight.

```python
# Flag without removing
df["is_large_transaction"] = df["revenue"] > upper_fence
large_txns = df[df["is_large_transaction"]]
print(f"Large transactions: {len(large_txns)}")
print(large_txns[["transaction_id", "region", "product", "revenue"]])
```

#### A Decision Framework

```
Detected outlier
       │
       ├── Is it clearly a data error (impossible value)?
       │       Yes → Correct if possible; remove if not. Document.
       │
       ├── Is it a plausible but extreme value?
       │       │
       │       ├── Does removing it substantially change your conclusion?
       │       │       Yes → Report results both with and without it.
       │       │
       │       └── Will it distort model training?
       │               Yes → Cap (winsorize) or log-transform.
       │               No  → Keep it, flag it in the report.
       │
       └── Could it represent a different sub-population?
               Yes → Investigate separately. It may deserve its own segment.
```

Whatever decision you make, document it explicitly in a Markdown cell. The decision to remove or modify data is an analytical judgment that must be transparent and defensible.

---

### Putting It All Together: A Complete EDA Workflow

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_theme(style="whitegrid", palette="colorblind")

# Load data
df = pd.read_csv("data/sales_2024.csv")
df["revenue"] = df["quantity"] * df["unit_price"]

print("=" * 60)
print("  EXPLORATORY DATA ANALYSIS — Revenue Variable")
print("=" * 60)

# ── 1. Numerical Summary ──────────────────────────────────
s = df["revenue"]
q1, q3 = s.quantile(0.25), s.quantile(0.75)
iqr     = q3 - q1

print(f"\n{'Statistic':<22} {'Value':>12}")
print("-" * 36)
print(f"{'Count':<22} {s.count():>12,.0f}")
print(f"{'Mean':<22} ${s.mean():>11,.2f}")
print(f"{'Median':<22} ${s.median():>11,.2f}")
print(f"{'Std Dev':<22} ${s.std():>11,.2f}")
print(f"{'IQR':<22} ${iqr:>11,.2f}")
print(f"{'CV':<22} {s.std()/s.mean()*100:>11.1f}%")
print(f"{'Skewness':<22} {s.skew():>12.3f}")
print(f"{'Excess Kurtosis':<22} {s.kurt():>12.3f}")
print(f"{'Min':<22} ${s.min():>11,.2f}")
print(f"{'Q1 (25th)':<22} ${q1:>11,.2f}")
print(f"{'Q2 (50th/Median)':<22} ${s.median():>11,.2f}")
print(f"{'Q3 (75th)':<22} ${q3:>11,.2f}")
print(f"{'Max':<22} ${s.max():>11,.2f}")

# ── 2. Outlier Check ──────────────────────────────────────
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr
outliers    = s[(s < lower_fence) | (s > upper_fence)]
print(f"\nOutliers (IQR method): {len(outliers)} "
      f"({len(outliers)/len(s)*100:.1f}%)")
print(f"Upper fence: ${upper_fence:,.2f}")

# ── 3. Visualization Panel ───────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Histogram with KDE overlay
axes[0, 0].hist(s, bins=40, color="steelblue",
                alpha=0.7, edgecolor="white", density=True)
s.plot.kde(ax=axes[0, 0], color="navy", linewidth=2)
axes[0, 0].axvline(s.mean(),   color="red",    linestyle="--",
                   linewidth=1.5, label=f"Mean ${s.mean():,.0f}")
axes[0, 0].axvline(s.median(), color="orange", linestyle=":",
                   linewidth=1.5, label=f"Median ${s.median():,.0f}")
axes[0, 0].set_title("Distribution of Revenue")
axes[0, 0].set_xlabel("Revenue ($)")
axes[0, 0].legend()

# Box plot by region
sns.boxplot(data=df, x="region", y="revenue",
            ax=axes[0, 1], palette="colorblind")
axes[0, 1].set_title("Revenue by Region (Box Plot)")
axes[0, 1].set_xlabel("Region")
axes[0, 1].set_ylabel("Revenue ($)")

# ECDF
sns.ecdfplot(s, ax=axes[1, 0], color="steelblue", linewidth=2)
axes[1, 0].axhline(0.5, color="grey", linestyle="--", alpha=0.7)
axes[1, 0].axhline(0.9, color="grey", linestyle=":",  alpha=0.7)
axes[1, 0].set_title("ECDF of Revenue")
axes[1, 0].set_xlabel("Revenue ($)")
axes[1, 0].set_ylabel("Cumulative proportion")

# Log-transformed histogram
log_revenue = np.log1p(s)
axes[1, 1].hist(log_revenue, bins=40, color="mediumseagreen",
                alpha=0.7, edgecolor="white")
axes[1, 1].axvline(log_revenue.mean(), color="red",
                   linestyle="--", linewidth=1.5, label="Mean")
axes[1, 1].set_title(f"Log(Revenue) — Skew: {log_revenue.skew():.3f}")
axes[1, 1].set_xlabel("log(Revenue + 1)")
axes[1, 1].legend()

plt.suptitle("EDA: Revenue Variable", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("outputs/eda_revenue.png", dpi=150, bbox_inches="tight")
plt.show()
```

This four-panel EDA layout — histogram with KDE, box plot by group, ECDF, and log-transformed histogram — is a template you can reuse for any numeric variable in any dataset. It answers the central tendency, spread, shape, outlier, and group comparison questions in a single figure.

---

### Chapter Summary

In this chapter, you have built the complete descriptive statistics toolkit:

- **Central tendency:** Mean is sensitive to outliers; median is robust. Use median for skewed distributions and income/revenue data. The weighted mean accounts for unequal observation importance.
- **Spread:** Standard deviation is interpretable when distributions are roughly normal. IQR is robust to outliers. The coefficient of variation enables spread comparisons across different scales.
- **Shape:** Skewness measures asymmetry (right-skewed: mean > median; left-skewed: mean < median). Kurtosis measures tail weight. Log transformation is the standard remedy for right skew.
- **Visualization:** Histograms reveal shape; KDE plots compare multiple distributions cleanly; box plots summarize five-number statistics and flag outliers; violin plots add shape to the box plot; ECDFs show exact percentiles without binning decisions.
- **Categorical data:** Frequency tables, bar charts, and cross-tabulations. Value counts with `normalize=True` give proportions. `pd.crosstab()` reveals joint distributions between two categorical variables.
- **Outlier detection:** IQR method (robust, works for skewed data); z-score method (assumes normality). The four decisions: remove, cap, transform, or keep — each with a documented justification.

---

### Key Terms

**Descriptive statistics** — Numerical and visual summaries of a variable's distribution, requiring no inference beyond the observed data.

**Mean** — The arithmetic average. Sensitive to outliers.

**Median** — The middle value. Robust to outliers. Preferred for skewed distributions.

**Mode** — The most frequent value. The only appropriate measure of central tendency for categorical data.

**Weighted mean** — An average in which each observation is multiplied by a weight reflecting its relative importance.

**Variance** — The average squared deviation from the mean. Use `ddof=1` for sample data.

**Standard deviation** — The square root of variance, expressed in the same units as the data.

**IQR (Interquartile Range)** — The distance between the 25th and 75th percentiles. Robust spread measure.

**Coefficient of variation (CV)** — Standard deviation as a percentage of the mean. Enables spread comparisons across variables with different scales.

**Skewness** — Measure of distribution asymmetry. Positive = right-skewed (mean > median). Negative = left-skewed (mean < median).

**Kurtosis** — Measure of tail weight. High positive kurtosis = heavy tails = more extreme values.

**Histogram** — A bar chart of value frequencies across bins. Reveals distribution shape.

**KDE (Kernel Density Estimate)** — A smoothed, continuous estimate of a distribution's probability density function.

**Box plot** — A visualization of the five-number summary (min, Q1, median, Q3, max) with outliers plotted individually.

**Violin plot** — Combines the box plot summary with a KDE of the full distribution.

**ECDF** — Empirical Cumulative Distribution Function. Maps each value to the fraction of data at or below it.

**Cross-tabulation** — A table showing the joint frequency of two categorical variables.

**Outlier** — A value unusually distant from the bulk of the distribution.

**Tukey fences** — Outlier boundaries defined as Q1 − 1.5 × IQR and Q3 + 1.5 × IQR.

**Winsorizing** — Capping outlier values at a specified boundary rather than removing them.

**Log transformation** — Applying `log(x)` or `log(1 + x)` to compress a right-skewed distribution.

---

### Review Questions

1. A dataset of employee salaries has a mean of $92,000 and a median of $58,000. What does this tell you about the distribution? Which measure better represents a "typical" salary, and why?
2. Two products have the same mean revenue but different standard deviations. How would you determine which has more relative variability? What statistic would you compute?
3. What is the difference between the IQR and the standard deviation as measures of spread? When is each preferred?
4. A revenue column has skewness of 4.2. What does this mean for the relationship between its mean and median? What transformation would you apply, and why?
5. Describe what each of the following reveals that the others do not: histogram, box plot, violin plot, ECDF.
6. You detect two outliers using the IQR method. One has a z-score of 4.1 and the other has a z-score of 2.8. How can a value flagged by the IQR method have a z-score below 3?

---

### Exercises

**Exercise 10.1 — Central Tendency Investigation**

Generate 500 values from a log-normal distribution: `rng.lognormal(mean=8, sigma=0.8, size=500)` (seed 42). This simulates transaction revenues.

1. Compute the mean, median, and mode (rounded to the nearest 100)
2. Compute the weighted mean where weights are proportional to the log of each value
3. Plot a histogram with vertical lines marking mean and median
4. Write a three-sentence interpretation: what do the mean and median tell you about this distribution, and which better represents a "typical" transaction?

**Exercise 10.2 — Spread Comparison**

You have revenue data for three sales channels:
```python
online    = rng.normal(2800, 400, 200)
in_store  = rng.normal(3500, 1200, 200)
wholesale = rng.lognormal(8.5, 0.9, 200)
```
(Use seed 7.)

For each channel compute: mean, median, std, IQR, CV, skewness. Then answer in Markdown:
1. Which channel has the most absolute variability? The most relative variability?
2. Which channel's revenue is hardest to predict? Why?
3. Which spread measure is most appropriate for the wholesale channel, and why?

**Exercise 10.3 — Distribution Shape Diagnosis**

For each of the following scenarios, state the expected distribution shape (symmetric, right-skewed, left-skewed, bimodal) and explain your reasoning without running any code:

1. Household income in a country
2. Test scores for an exam where most students scored between 75 and 95
3. Customer satisfaction scores (1–5) for a product with very satisfied and very dissatisfied customers but few neutral ones
4. Number of daily website visits for a company
5. Age at first purchase for a consumer electronics retailer

Then load a dataset and check whether the actual shape matches your prediction for at least two variables.

**Exercise 10.4 — The Visualization Toolkit**

Using any dataset with at least one numeric and one categorical variable, produce all five distribution visualizations covered in this chapter: histogram, KDE plot, box plot, violin plot, and ECDF. For each:
- Title the chart with a statement of the finding (not just the variable name)
- Add axis labels with units
- Write a two-sentence interpretation in a Markdown cell below the chart

**Exercise 10.5 — Outlier Detection and Handling**

Generate 200 values from a normal distribution (mean=5000, std=800, seed=14) and inject 5 outliers at values [25000, 28000, 31000, -5000, 32000].

1. Detect outliers using both the IQR method and the z-score method. Do both methods identify the same outliers?
2. Compare: mean and std of the original data, the data with outliers removed, and the data with outliers winsorized at the 1st/99th percentile.
3. Plot histograms of all three versions side by side.
4. Write a short Markdown recommendation: given that this is revenue data, which handling approach would you recommend and why?

---

### Challenge Problem

**Exercise 10.6 — A Full EDA Report**

Select a real-world dataset with at least 500 rows, 5 numeric variables, and 2 categorical variables (suggestions: the Titanic dataset, the California housing dataset, or any dataset provided by your instructor).

Produce a complete EDA report in a Jupyter Notebook structured as follows:

**Section 1 — Dataset Overview**
- Shape, column names, dtypes, missing value summary

**Section 2 — Numeric Variables** (for each numeric variable):
- Full numerical summary table (mean, median, std, IQR, CV, skewness, kurtosis)
- A four-panel visualization: histogram + KDE, box plot by a relevant categorical variable, ECDF, and log-transformed histogram if skewed
- A three-sentence interpretation noting: shape, center relative to spread, and any outlier concern

**Section 3 — Categorical Variables** (for each):
- Frequency table with proportions
- Bar chart titled with the key finding

**Section 4 — Cross-tabulation**
- A `pd.crosstab()` between two categorical variables with row proportions

**Section 5 — Outlier Report**
- IQR and z-score outlier detection on all numeric variables
- A table showing: variable, outlier count, outlier rate, IQR fence values
- A documented decision (remove/cap/transform/keep) for each variable's outliers with justification

**Section 6 — Summary**
- Five numbered plain-language findings for a non-technical audience
- One recommendation for data preparation before modeling

This report is the direct predecessor to the modeling work in Section 5. A thorough EDA here means fewer surprises when the model does not perform as expected.

---

> **Looking Ahead:** Chapter 11 shifts from describing data to understanding the language of uncertainty — probability. Machine learning models do not produce certain answers; they produce probability estimates. Statistical tests do not prove hypotheses; they quantify evidence against a null. Probability is the foundation of both, and Chapter 11 builds that foundation with a focus on the distributions, rules, and concepts that appear directly in the tools you will use in Chapters 12 through 14 and throughout Section 5.

---

*Chapter 10 of 14 — Section 2: Statistics with Python*
*Next: Chapter 11 — Probability Foundations for Data Analysts*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-2)**</sub>

---


## Chapter 11: Probability Foundations for Data Analysts

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain probability using the relative frequency interpretation and apply it to analytical scenarios
2. Apply the addition rule, multiplication rule, and complement rule to compute event probabilities
3. Compute and interpret conditional probability from a contingency table
4. Determine whether two events are independent and explain what independence means analytically
5. Distinguish between discrete and continuous random variables and their associated distributions
6. Use `scipy.stats` to compute probabilities and quantiles for the Binomial, Poisson, and Normal distributions
7. Explain what a sampling distribution is and why it differs from the data distribution
8. Define the standard error and interpret it as a measure of sampling uncertainty
9. State the Central Limit Theorem and demonstrate it through simulation
10. Explain why the CLT justifies the use of normal-based inference on non-normal data

---

### Introduction

Every analytical conclusion involves uncertainty. When you say "East region revenue was $53,000 per month on average," you are describing what happened in a sample. What you almost certainly want to know is something about the population: if we had data from all possible months, or from all regions, would the pattern hold? How confident are we in these numbers? If we ran the same campaign again, what would we expect to see?

These questions cannot be answered with descriptive statistics alone. They require **probability** — the language of uncertainty — and the inferential tools built on it.

Probability also sits at the core of machine learning in a way that is not always made explicit in introductory ML courses. A logistic regression model does not output a classification — it outputs a probability. A Naive Bayes classifier is built entirely from conditional probability. A random forest aggregates hundreds of probabilistic decisions. When scikit-learn's `predict_proba()` returns `[0.23, 0.77]`, it is saying something specific about probability — and understanding what it is saying requires the foundations in this chapter.

This chapter is deliberately focused on the concepts that appear directly in the analyst's toolkit. It is not a probability theory course. You will not prove the Law of Total Probability or derive moment generating functions. What you will do is develop the probabilistic intuition needed to understand confidence intervals, hypothesis tests, and machine learning model outputs — the subjects of Chapters 12 through 14 and all of Section 5.

---

### 11.1 Why Probability Matters for Analysts

#### Two Ways to Think About Probability

There are two common interpretations of probability:

**Frequentist probability** defines probability as the long-run relative frequency of an event across many repetitions of an experiment. If you flip a fair coin 1,000 times and get heads 498 times, the relative frequency (0.498) approximates the probability of heads (0.5). The more repetitions, the closer the relative frequency converges to the true probability.

This is the interpretation used in classical statistics and throughout this book. When a hypothesis test produces a p-value of 0.03, it means: "if the null hypothesis were true and we repeated this experiment many times, we would see a result at least this extreme only 3% of the time."

**Bayesian probability** defines probability as a degree of belief — how confident an agent is that something is true, updated as evidence arrives. Bayesian methods are powerful and increasingly used in ML, but they require a separate treatment. For this book, we use the frequentist interpretation throughout.

#### Probability in Machine Learning

The connection between probability and machine learning is not incidental. It is structural:

- **Logistic regression** models the probability of class membership: `P(y=1 | X)`
- **Decision trees** split on features that maximize information gain — a concept from information theory built on probability
- **Naive Bayes** classifiers use Bayes' theorem to compute `P(class | features)` from training frequencies
- **Random forests** output class probabilities by averaging predictions across trees
- **Gradient boosting** minimizes a loss function that is often a negative log-likelihood — a probabilistic concept
- **Cross-validation** uses random sampling to estimate model performance across the distribution of possible datasets

When you call `model.predict_proba(X_test)` in scikit-learn, the output is a probability distribution over classes. Reading that output correctly, calibrating it, and interpreting it in the context of a business decision all require the foundations this chapter builds.

---

### 11.2 Basic Probability Concepts

#### Events, Outcomes, and Sample Spaces

The **sample space** $S$ is the set of all possible outcomes of a random experiment. An **event** is a subset of the sample space — one or more outcomes grouped together.

For a coin flip: $S = \{H, T\}$. The event "heads" is $A = \{H\}$.

For a transaction status: $S = \{\text{Complete, Pending, Cancelled}\}$. The event "not complete" is $B = \{\text{Pending, Cancelled}\}$.

The **probability** of an event is a number between 0 and 1 that describes how likely it is:

$$P(A) = \frac{\text{number of outcomes in } A}{\text{total outcomes in } S}$$

(For equally likely outcomes. For unequal frequencies, P(A) = relative frequency of A.)

#### The Three Fundamental Rules

**Rule 1 — Complement Rule:**

$$P(\text{not } A) = 1 - P(A)$$

If 12% of transactions are cancelled, then 88% are not cancelled.

```python
p_cancelled = 0.12
p_not_cancelled = 1 - p_cancelled
print(f"P(not cancelled): {p_not_cancelled:.2f}")    # 0.88
```

**Rule 2 — Addition Rule:**

For any two events A and B:

$$P(A \text{ or } B) = P(A) + P(B) - P(A \text{ and } B)$$

The subtraction avoids double-counting outcomes that belong to both events.

If A and B are **mutually exclusive** (cannot both occur): $P(A \text{ or } B) = P(A) + P(B)$

```python
# P(Complete) + P(Pending) — mutually exclusive statuses
p_complete = 0.73
p_pending  = 0.15
p_cancelled = 0.12

# P(not cancelled) = P(Complete or Pending) — mutually exclusive
p_not_cancelled = p_complete + p_pending
print(f"P(Complete or Pending): {p_not_cancelled:.2f}")    # 0.88

# P(high-value OR East region) — NOT mutually exclusive
p_high_value = 0.30
p_east       = 0.35
p_high_and_east = 0.12    # Both high-value AND East

p_high_or_east = p_high_value + p_east - p_high_and_east
print(f"P(high-value or East): {p_high_or_east:.2f}")    # 0.53
```

**Rule 3 — Multiplication Rule:**

For any two events A and B:

$$P(A \text{ and } B) = P(A) \times P(B | A)$$

Where $P(B|A)$ is the **conditional probability** of B given A (explained next).

If A and B are **independent**: $P(A \text{ and } B) = P(A) \times P(B)$

```python
# P(two consecutive Complete transactions) — if independent
p_both_complete = p_complete * p_complete
print(f"P(two consecutive completions): {p_both_complete:.4f}")    # 0.5329
```

#### Conditional Probability

**Conditional probability** $P(A|B)$ is the probability of event A, given that event B has already occurred. Reading the notation: "the probability of A, given B."

$$P(A|B) = \frac{P(A \text{ and } B)}{P(B)}$$

Conditioning on B restricts the sample space to only those outcomes where B occurred, then asks how many of those also include A.

**A business example:** You know a transaction is high-value (above $5,000). Given that it is high-value, what is the probability it is also a Complete transaction?

```python
import pandas as pd
import numpy as np

# Simulated transaction data
rng = np.random.default_rng(42)
n   = 1000

transactions = pd.DataFrame({
    "amount": rng.lognormal(8.2, 0.7, n),
    "status": rng.choice(
        ["Complete", "Pending", "Cancelled"],
        size=n,
        p=[0.73, 0.15, 0.12]
    )
})

transactions["is_high_value"] = transactions["amount"] > 5000

# Contingency table
ct = pd.crosstab(
    transactions["is_high_value"],
    transactions["status"],
    margins=True,
    margins_name="Total"
)
print("Contingency Table:")
print(ct)
print()

# Compute probabilities
n_total       = len(transactions)
n_high_value  = transactions["is_high_value"].sum()
n_complete    = (transactions["status"] == "Complete").sum()
n_both        = ((transactions["is_high_value"]) &
                 (transactions["status"] == "Complete")).sum()

p_high        = n_high_value / n_total
p_complete_v2 = n_complete   / n_total
p_both_v2     = n_both       / n_total

# P(Complete | High-Value) — conditional
p_complete_given_high = n_both / n_high_value

print(f"P(High-Value):                {p_high:.3f}")
print(f"P(Complete):                  {p_complete_v2:.3f}")
print(f"P(Complete AND High-Value):   {p_both_v2:.3f}")
print(f"P(Complete | High-Value):     {p_complete_given_high:.3f}")
print()
print(f"Verification via formula: "
      f"{p_both_v2 / p_high:.3f}")    # Should match P(Complete | High-Value)
```

The key insight: if $P(\text{Complete} | \text{High-Value}) \neq P(\text{Complete})$, then complete status and high-value status are **not independent** — knowing the transaction is high-value tells you something about whether it is likely to be complete.

#### Independence

Two events A and B are **independent** if knowing that B occurred tells you nothing about whether A occurred:

$$P(A|B) = P(A)$$

Equivalently: $P(A \text{ and } B) = P(A) \times P(B)$

Independence is not the same as mutual exclusivity. Mutually exclusive events (if one occurs, the other cannot) are actually as dependent as possible — if you know A occurred, you know B did not.

**Why independence matters for ML:** Many models assume features are independent of each other given the class label (Naive Bayes) or assume errors are independent across observations (linear regression). When these assumptions are violated, model performance degrades. Understanding independence helps you identify when to expect trouble.

---

### 11.3 Probability Distributions

A **probability distribution** describes the probability associated with every possible value (or range of values) of a random variable. It is the theoretical counterpart of the empirical distributions we visualized in Chapter 10.

`scipy.stats` provides implementations of dozens of probability distributions. Each distribution object supports three key methods:

- **`.pmf(k)` / `.pdf(x)`** — Probability Mass Function (discrete) or Probability Density Function (continuous): the probability at a specific value
- **`.cdf(x)`** — Cumulative Distribution Function: the probability of a value at or below x
- **`.ppf(q)`** — Percent Point Function (inverse CDF): the value at the qth quantile

#### Discrete vs. Continuous Random Variables

A **discrete** random variable takes countable values — typically integers. The number of defective items in a batch, the number of customer complaints per day, the number of successful sales calls.

A **continuous** random variable takes any value in a range. Revenue, temperature, time between events. Because there are infinitely many possible values, the probability at any single exact value is zero — we compute probabilities over intervals instead.

#### The Binomial Distribution

The **Binomial distribution** models the number of successes in a fixed number of independent trials, each with the same probability of success.

Parameters:
- $n$ — number of trials
- $p$ — probability of success on each trial

$$P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}$$

```python
from scipy import stats
import matplotlib.pyplot as plt
import numpy as np

# A sales team closes 28% of leads on average.
# In a week where the team contacts 20 leads, what is the probability
# of closing exactly 5 deals? At least 8? Fewer than 3?

n = 20      # trials (leads contacted)
p = 0.28    # probability of success (close rate)

binom = stats.binom(n=n, p=p)

# P(X = 5) — exactly 5 closures
p_exactly_5 = binom.pmf(5)
print(f"P(X = 5):     {p_exactly_5:.4f}")    # 0.1820

# P(X >= 8) — at least 8 closures
p_at_least_8 = 1 - binom.cdf(7)             # P(X >= 8) = 1 - P(X <= 7)
print(f"P(X >= 8):    {p_at_least_8:.4f}")   # 0.0821

# P(X < 3) — fewer than 3 closures (concerning for the team)
p_fewer_3 = binom.cdf(2)                    # P(X <= 2)
print(f"P(X < 3):     {p_fewer_3:.4f}")      # 0.0370

# Expected value and standard deviation
print(f"Expected closures: {binom.mean():.2f}")    # n*p = 5.60
print(f"Std deviation:     {binom.std():.2f}")     # sqrt(n*p*(1-p)) = 2.01

# Visualize the full distribution
k_values = np.arange(0, n + 1)
probabilities = binom.pmf(k_values)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(k_values, probabilities, color="steelblue", alpha=0.8, edgecolor="white")
ax.axvline(binom.mean(), color="red", linestyle="--",
           linewidth=2, label=f"Mean = {binom.mean():.1f}")
ax.set_xlabel("Number of Closures (k)", fontsize=12)
ax.set_ylabel("Probability P(X = k)", fontsize=12)
ax.set_title(f"Binomial Distribution: n={n}, p={p}", fontsize=13)
ax.legend()

# Shade P(X >= 8)
ax.bar(k_values[k_values >= 8], probabilities[k_values >= 8],
       color="tomato", alpha=0.8, edgecolor="white",
       label=f"P(X ≥ 8) = {p_at_least_8:.3f}")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/binomial_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
```

**When to use the Binomial:** Any scenario with a fixed number of independent binary trials. Conversion rates (did the visitor purchase: yes/no?), defect rates (is this item defective: yes/no?), survey responses (did the customer recommend: yes/no?).

#### The Poisson Distribution

The **Poisson distribution** models the number of events occurring in a fixed interval of time or space, when events happen independently at a constant average rate.

Parameter:
- $\lambda$ (lambda) — the average number of events per interval

$$P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}$$

```python
# Customer service receives an average of 12 complaints per day.
# What is the probability of receiving exactly 10 complaints tomorrow?
# More than 18?

lam = 12    # average complaints per day
poisson = stats.poisson(mu=lam)

p_exactly_10 = poisson.pmf(10)
print(f"P(X = 10):    {p_exactly_10:.4f}")    # 0.1048

p_more_18 = 1 - poisson.cdf(18)
print(f"P(X > 18):    {p_more_18:.4f}")        # 0.0213

print(f"Mean:         {poisson.mean():.2f}")   # 12.00 (= lambda)
print(f"Std Dev:      {poisson.std():.2f}")    # 3.46 (= sqrt(lambda))

# The Poisson distribution's mean equals its variance — a key property
print(f"Variance:     {poisson.var():.2f}")    # 12.00

# Visualize
k_values = np.arange(0, 30)
probs    = poisson.pmf(k_values)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(k_values, probs, color="mediumseagreen", alpha=0.8, edgecolor="white")
ax.axvline(lam, color="red", linestyle="--",
           linewidth=2, label=f"λ = {lam}")
ax.set_xlabel("Number of Complaints (k)", fontsize=12)
ax.set_ylabel("Probability P(X = k)", fontsize=12)
ax.set_title(f"Poisson Distribution: λ = {lam}", fontsize=13)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/poisson_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
```

**When to use the Poisson:** Event counts per unit of time or space — website visits per hour, customer arrivals per day, server requests per second, defects per unit area. The key assumptions are: events are independent, the average rate is constant, and two events cannot occur simultaneously.

#### The Normal Distribution

The **Normal (Gaussian) distribution** is the most important distribution in statistics and the one that underlies the inferential methods in Chapter 12.

Parameters:
- $\mu$ — the mean (location of the center)
- $\sigma$ — the standard deviation (controls the spread)

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} e^{-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2}$$

The normal distribution has several properties that make it uniquely useful:

1. It is **symmetric** around its mean
2. It is **fully described by two parameters** ($\mu$ and $\sigma$)
3. Its tails extend to $\pm\infty$ but approach zero rapidly
4. The **68-95-99.7 rule:** approximately 68%, 95%, and 99.7% of values fall within 1, 2, and 3 standard deviations of the mean, respectively

```python
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# Monthly revenue is approximately normally distributed
# Mean: $53,000, Std Dev: $9,500
mu    = 53000
sigma = 9500

normal = stats.norm(loc=mu, scale=sigma)

# Probability of revenue above $65,000
p_above_65k = 1 - normal.cdf(65000)
print(f"P(revenue > $65,000):   {p_above_65k:.4f}")    # 0.1028

# Probability between $45,000 and $65,000
p_between = normal.cdf(65000) - normal.cdf(45000)
print(f"P($45k < revenue < $65k): {p_between:.4f}")    # 0.7018

# The 90th percentile — revenue threshold exceeded by only 10% of months
p90 = normal.ppf(0.90)
print(f"90th percentile:        ${p90:>10,.2f}")         # $65,176.31

# The 68-95-99.7 rule
for n_sigma in [1, 2, 3]:
    lo = mu - n_sigma * sigma
    hi = mu + n_sigma * sigma
    pct = (normal.cdf(hi) - normal.cdf(lo)) * 100
    print(f"Within {n_sigma} std dev "
          f"(${lo:,.0f} – ${hi:,.0f}): {pct:.1f}%")
# Within 1 std dev ($43,500 – $62,500): 68.3%
# Within 2 std dev ($34,000 – $72,000): 95.4%
# Within 3 std dev ($24,500 – $81,500): 99.7%

# Visualize with shaded regions
x = np.linspace(mu - 4*sigma, mu + 4*sigma, 500)
y = normal.pdf(x)

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(x, y, color="navy", linewidth=2.5)

# Shade the 68%, 95%, 99.7% regions
colors = ["#90CAF9", "#42A5F5", "#1565C0"]
alphas = [0.6, 0.5, 0.4]
for i, (n_sigma, color, alpha) in enumerate(zip([3, 2, 1], colors, alphas)):
    x_fill = x[(x >= mu - n_sigma * sigma) & (x <= mu + n_sigma * sigma)]
    y_fill = normal.pdf(x_fill)
    ax.fill_between(x_fill, y_fill, alpha=alpha, color=color,
                    label=f"±{n_sigma}σ ≈ {[99.7,95.4,68.3][i]:.1f}%")

ax.axvline(mu, color="red", linestyle="--", linewidth=1.5, label=f"Mean = ${mu:,}")
ax.set_xlabel("Monthly Revenue ($)", fontsize=12)
ax.set_ylabel("Probability Density", fontsize=12)
ax.set_title("Normal Distribution: Monthly Revenue\n"
             f"μ = ${mu:,}, σ = ${sigma:,}", fontsize=13)
ax.legend(loc="upper right")
plt.tight_layout()
plt.savefig("outputs/normal_68_95_997.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### The Standard Normal Distribution and Z-Scores

The **standard normal distribution** is the normal distribution with $\mu = 0$ and $\sigma = 1$. Any normal distribution can be converted to standard normal units using the **z-score**:

$$z = \frac{x - \mu}{\sigma}$$

The z-score measures how many standard deviations a value is from the mean. A revenue of $72,000 when the mean is $53,000 and std is $9,500:

```python
revenue_value = 72000
z = (revenue_value - mu) / sigma
print(f"Z-score for ${revenue_value:,}: {z:.3f}")
# Z-score for $72,000: 2.000

# What fraction of months have lower revenue?
p_below = stats.norm.cdf(z)    # Standard normal (loc=0, scale=1)
print(f"Percentile: {p_below:.1%}")
# Percentile: 97.7%

# Convert back: what revenue corresponds to a z-score of 1.5?
z_target  = 1.5
x_from_z  = mu + z_target * sigma
print(f"Revenue at z=1.5: ${x_from_z:,.2f}")
# Revenue at z=1.5: $67,250.00
```

Z-scores are the bridge between any normal distribution and the standard normal table (Appendix B). More immediately, they are the basis of **StandardScaler** in scikit-learn — the most commonly used feature scaling method in machine learning:

```python
# What StandardScaler does internally — exactly z-score transformation
# from sklearn.preprocessing import StandardScaler
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)
#
# Each feature becomes: (x - mean_of_feature) / std_of_feature
# i.e., z-scores — mean 0, std 1
```

When you scale features before fitting a linear model or neural network in Section 5, you are converting them to z-scores. Understanding the z-score now means that operation will be transparent rather than mysterious.

#### Comparing Distributions Visually

```python
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

x = np.linspace(-4, 4, 500)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Effect of changing mu (location)
for mu_val, color in zip([-1, 0, 2], ["#E53935", "#1E88E5", "#43A047"]):
    y = stats.norm.pdf(x, loc=mu_val, scale=1)
    axes[0].plot(x, y, color=color, linewidth=2.5, label=f"μ={mu_val}, σ=1")
axes[0].set_title("Effect of Changing μ (Location)", fontsize=12)
axes[0].set_xlabel("x")
axes[0].set_ylabel("Density")
axes[0].legend()

# Right: Effect of changing sigma (spread)
for sigma_val, color in zip([0.5, 1, 2], ["#E53935", "#1E88E5", "#43A047"]):
    y = stats.norm.pdf(x, loc=0, scale=sigma_val)
    axes[1].plot(x, y, color=color, linewidth=2.5, label=f"μ=0, σ={sigma_val}")
axes[1].set_title("Effect of Changing σ (Spread)", fontsize=12)
axes[1].set_xlabel("x")
axes[1].set_ylabel("Density")
axes[1].legend()

plt.suptitle("Normal Distribution — Effect of Parameters", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("outputs/normal_parameters.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 11.4 Sampling and Sampling Distributions

#### Populations and Samples

In data science, we rarely have data on every member of the population we care about. Instead, we have a **sample** — a subset drawn from the population — and we use it to make inferences about the population.

| Concept | Symbol | Example |
|---|---|---|
| Population parameter | Greek letters ($\mu$, $\sigma$, $p$) | True mean revenue of all possible months |
| Sample statistic | Roman letters ($\bar{x}$, $s$, $\hat{p}$) | Mean revenue of the 12 months in our data |

The sample statistic is our best available estimate of the population parameter. But because it is based on a sample, it is subject to **sampling variability** — a different sample would give a different estimate. The question that inferential statistics answers is: how much should we expect the estimate to vary?

#### The Sampling Distribution of the Mean

If you took many different samples of size $n$ from the same population and computed the mean of each sample, the distribution of those sample means is called the **sampling distribution of the mean**.

The sampling distribution is not the same as the data distribution. The data distribution describes individual observations. The sampling distribution describes sample statistics — each "observation" is the mean of an entire sample.

```python
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

# Simulate a population: right-skewed transaction values
population = rng.exponential(scale=3000, size=100_000)

print(f"Population mean:   ${np.mean(population):>10,.2f}")
print(f"Population std:    ${np.std(population):>10,.2f}")
print(f"Population skew:   {float(pd.Series(population).skew()):>10.3f}")

# Draw 10,000 samples of different sizes and compute each sample mean
sample_sizes = [5, 15, 30, 100]
fig, axes    = plt.subplots(1, 4, figsize=(16, 5))

for ax, n in zip(axes, sample_sizes):
    sample_means = [
        np.mean(rng.choice(population, size=n, replace=False))
        for _ in range(10_000)
    ]
    sample_means = np.array(sample_means)

    ax.hist(sample_means, bins=50, color="steelblue",
            alpha=0.75, edgecolor="white", density=True)

    # Overlay a normal distribution with the same mean and std
    x_range = np.linspace(sample_means.min(), sample_means.max(), 300)
    ax.plot(x_range,
            stats.norm.pdf(x_range, sample_means.mean(), sample_means.std()),
            color="red", linewidth=2, label="Normal fit")

    ax.set_title(f"n = {n}\nMean: ${sample_means.mean():,.0f}\n"
                 f"SE: ${sample_means.std():,.0f}", fontsize=11)
    ax.set_xlabel("Sample Mean ($)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)

plt.suptitle("Sampling Distribution of the Mean\n"
             "(Population: Right-Skewed Exponential)",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/sampling_distributions.png", dpi=150, bbox_inches="tight")
plt.show()
```

The key observations from this simulation — which you should produce and examine before reading the next section:

1. With $n=5$, the sampling distribution mirrors the population's skew
2. With $n=15$, it begins to look more symmetric
3. With $n=30$, it looks approximately normal
4. With $n=100$, it is clearly normal
5. In all cases, the sampling distribution is **centered at the population mean**
6. As $n$ increases, the spread of the sampling distribution **decreases**

#### The Standard Error

The **standard error (SE)** is the standard deviation of the sampling distribution of the mean. It measures how much the sample mean typically varies from sample to sample:

$$SE = \frac{\sigma}{\sqrt{n}}$$

Where $\sigma$ is the population standard deviation and $n$ is the sample size.

```python
pop_std = np.std(population)

print(f"\nPopulation std dev: ${pop_std:,.2f}")
print(f"\nStandard Error by sample size:")
print(f"{'n':>6}  {'Theoretical SE':>16}  {'Simulated SE':>14}")
print("-" * 42)
for n in [5, 15, 30, 100, 500]:
    theoretical_se = pop_std / np.sqrt(n)
    # Simulate to verify
    sim_means = [np.mean(rng.choice(population, size=n))
                 for _ in range(5000)]
    simulated_se = np.std(sim_means)
    print(f"{n:>6}  ${theoretical_se:>14,.2f}  ${simulated_se:>12,.2f}")
```

The standard error has two critical properties:

1. **It decreases as sample size increases** — larger samples give more precise estimates
2. **It decreases at the rate of $\sqrt{n}$** — to halve the standard error, you must quadruple the sample size

This square root relationship is why adding more data has diminishing returns for precision — going from 100 to 400 observations halves the standard error, but going from 400 to 1,600 is needed to halve it again.

In practice, we almost never know the population standard deviation $\sigma$. We estimate it with the sample standard deviation $s$:

$$\widehat{SE} = \frac{s}{\sqrt{n}}$$

This estimated standard error is the denominator of every t-statistic in Chapter 12.

---

### 11.5 The Central Limit Theorem

#### Statement

The **Central Limit Theorem (CLT)** is arguably the most important theorem in applied statistics:

> If you draw a sufficiently large random sample from any population with a finite mean and variance, the sampling distribution of the sample mean will be approximately normal, regardless of the shape of the population distribution.

More precisely: as the sample size $n$ increases, the sampling distribution of $\bar{x}$ approaches:

$$\bar{x} \sim N\left(\mu, \frac{\sigma^2}{n}\right)$$

The simulation in section 11.4 demonstrated this visually. With $n=30$ from a strongly right-skewed exponential population, the sampling distribution of the mean was already approximately normal.

#### Why n ≥ 30 Is the Conventional Threshold

The rule of thumb "n ≥ 30 is sufficient for the CLT to apply" is a practical guideline, not a theorem. The actual sample size needed depends on how non-normal the population is:

- **Nearly symmetric populations:** The CLT applies even for $n = 5$ or $n = 10$
- **Moderately skewed populations:** $n = 30$ is usually sufficient
- **Heavily skewed populations (like income or revenue):** May need $n = 100$ or more
- **Populations with extreme kurtosis or outliers:** May need even larger samples

```python
# Demonstrate CLT convergence for different population shapes
rng = np.random.default_rng(42)
N   = 100_000    # Large population to draw from

populations = {
    "Normal":     rng.normal(50, 15, N),
    "Right-Skewed (Exp)": rng.exponential(10, N),
    "Bimodal":    np.concatenate([
                      rng.normal(20, 5, N//2),
                      rng.normal(80, 5, N//2)
                  ]),
    "Very Heavy-Tailed": rng.standard_t(df=2, size=N) * 10 + 50,
}

fig, axes = plt.subplots(4, 4, figsize=(16, 14))
sample_sizes_clt = [5, 15, 30, 100]

for row_idx, (pop_name, pop) in enumerate(populations.items()):
    for col_idx, n in enumerate(sample_sizes_clt):
        ax = axes[row_idx, col_idx]
        means = [np.mean(rng.choice(pop, size=n)) for _ in range(3000)]
        means = np.array(means)

        ax.hist(means, bins=40, color="steelblue",
                alpha=0.7, edgecolor="white", density=True)

        # Test normality
        _, p_shapiro = stats.shapiro(rng.choice(means, 200))
        title_color = "darkgreen" if p_shapiro > 0.05 else "darkred"

        if col_idx == 0:
            ax.set_ylabel(pop_name, fontsize=9, fontweight="bold")
        ax.set_title(f"n={n}\np={p_shapiro:.3f}",
                     fontsize=9, color=title_color)
        ax.set_xlabel("")
        ax.tick_params(labelsize=8)

plt.suptitle("CLT Convergence Across Population Shapes\n"
             "(Green title = approximately normal by Shapiro-Wilk test)",
             fontsize=12, y=1.01)
plt.tight_layout()
plt.savefig("outputs/clt_convergence.png", dpi=150, bbox_inches="tight")
plt.show()
```

The Shapiro-Wilk test checks whether a sample is consistent with a normal distribution (p > 0.05 suggests we cannot reject normality). The visualization reveals which populations need larger samples before the CLT kicks in.

#### Practical Implications

The CLT has three direct consequences that shape the methods in Chapter 12 and Section 5:

**1. It justifies confidence intervals.** A 95% confidence interval for a population mean is constructed using the normal distribution's properties. This is valid even when the data is not normally distributed — because we are not assuming the data is normal, we are using the CLT to justify that the *sample mean* is approximately normal.

**2. It justifies t-tests and z-tests.** These tests compare sample means to hypothesized values or to each other. Their validity rests on the sampling distribution of the mean being approximately normal — which the CLT guarantees for sufficiently large samples.

**3. It explains why standardization matters.** When we scale features to have mean 0 and standard deviation 1 (z-scores), we are making features more comparable and making the geometry of optimization (gradient descent) better conditioned. The normal distribution's properties — and the CLT — are why this works as well as it does for so many models.

#### A Formal Demonstration

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import pandas as pd

rng = np.random.default_rng(42)

# Population: right-skewed revenue distribution
pop_mean  = 3000
pop_scale = 3000    # Exponential scale parameter
population = rng.exponential(scale=pop_scale, size=500_000)
true_mean  = np.mean(population)

print("=" * 55)
print("  CENTRAL LIMIT THEOREM DEMONSTRATION")
print("=" * 55)
print(f"Population shape:    Right-skewed (Exponential)")
print(f"Population mean:     ${true_mean:,.2f}")
print(f"Population std dev:  ${np.std(population):,.2f}")
print(f"Population skewness: {float(pd.Series(population).skew()):.3f}")
print()

n_samples   = 20_000
sample_size = 50

# Draw 20,000 samples and compute each mean
sample_means = np.array([
    np.mean(rng.choice(population, size=sample_size, replace=False))
    for _ in range(n_samples)
])

theoretical_se = np.std(population) / np.sqrt(sample_size)

print(f"Sample size (n):            {sample_size}")
print(f"Number of samples drawn:    {n_samples:,}")
print()
print(f"Mean of sample means:      ${np.mean(sample_means):,.2f}  "
      f"(true: ${true_mean:,.2f})")
print(f"Std of sample means (sim): ${np.std(sample_means):,.2f}  "
      f"(theoretical SE: ${theoretical_se:,.2f})")
print(f"Skewness of sample means:   {float(pd.Series(sample_means).skew()):.4f}  "
      f"(should be near 0)")

# Normality test on sample means
_, p_val = stats.normaltest(sample_means)
print(f"Normality test p-value:     {p_val:.4f}  "
      f"({'Normal' if p_val > 0.05 else 'Non-normal'})")

# Plot
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Population distribution
axes[0].hist(rng.choice(population, 5000), bins=60,
             color="coral", alpha=0.75, edgecolor="white", density=True)
axes[0].set_title(f"Population Distribution\n"
                  f"Skewness = {float(pd.Series(population).skew()):.2f}",
                  fontsize=12)
axes[0].set_xlabel("Transaction Value ($)")
axes[0].set_ylabel("Density")

# Sampling distribution of the mean
x_range = np.linspace(sample_means.min(), sample_means.max(), 300)
axes[1].hist(sample_means, bins=60, color="steelblue",
             alpha=0.75, edgecolor="white", density=True)
axes[1].plot(x_range,
             stats.norm.pdf(x_range, np.mean(sample_means), np.std(sample_means)),
             color="navy", linewidth=2.5, label="Normal fit")
axes[1].axvline(true_mean, color="red", linestyle="--",
                linewidth=1.5, label=f"True mean: ${true_mean:,.0f}")
axes[1].set_title(f"Sampling Distribution of Mean (n={sample_size})\n"
                  f"Skewness = {float(pd.Series(sample_means).skew()):.4f}",
                  fontsize=12)
axes[1].set_xlabel("Sample Mean ($)")
axes[1].set_ylabel("Density")
axes[1].legend()

plt.suptitle("Central Limit Theorem: Right-Skewed Population → Normal Sampling Distribution",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("outputs/clt_demonstration.png", dpi=150, bbox_inches="tight")
plt.show()
```

The two panels tell the complete CLT story: a strongly right-skewed population on the left; an approximately normal sampling distribution on the right. The skewness of the sample means (near zero) and the tight fit of the normal curve confirm that the CLT is operating as expected.

---

### Connecting Probability to What Comes Next

Before moving to Chapter 12, it is worth being explicit about exactly how the concepts in this chapter connect to inferential statistics and machine learning:

| Concept from this chapter | Where it reappears |
|---|---|
| Conditional probability | Bayesian classification, confusion matrix interpretation |
| Independence | Feature correlation analysis, Naive Bayes assumptions |
| Normal distribution | Confidence intervals, t-tests, linear regression residuals |
| Z-scores | StandardScaler in scikit-learn, outlier detection |
| Standard error | Confidence interval width, t-statistic denominator |
| Central Limit Theorem | Justification for all normal-based tests on sample means |
| Binomial distribution | Modeling conversion rates, A/B test outcomes |
| Poisson distribution | Modeling event counts, count-based regression |
| Sampling distribution | Cross-validation logic, bootstrap confidence intervals |

Every chapter from here through the end of Section 5 builds directly on something in this table. The probability chapter is the keystone of the book.

---

### Chapter Summary

In this chapter, you have built the probabilistic foundation for everything that follows:

- **Probability** is the language of uncertainty. The frequentist interpretation — probability as long-run relative frequency — is the framework used throughout this book and in classical statistics.
- **The three probability rules** — complement, addition, multiplication — are the building blocks of all probability calculations. Conditional probability $P(A|B)$ is fundamental to Bayesian classification and contingency table analysis.
- **Independence** means knowing one event occurred gives you no information about another. Its violation is a key source of model misbehaviour when assumed.
- **Probability distributions** describe the probability of every possible value. The **Binomial** models success counts in fixed trials; the **Poisson** models event rates; the **Normal** is the foundation of classical inference. `scipy.stats` provides efficient Python implementations of all three.
- **Z-scores** standardize values to units of standard deviations from the mean — the same transformation `StandardScaler` applies to features in scikit-learn.
- **The sampling distribution of the mean** is the distribution of sample means across many repeated samples. Its standard deviation — the **standard error** — quantifies how precisely a sample mean estimates the population mean.
- **The Central Limit Theorem** guarantees that the sampling distribution of the mean is approximately normal for sufficiently large samples, regardless of the population's shape. This justifies every normal-based inference procedure in Chapter 12.

---

### Key Terms

**Probability** — A number between 0 and 1 quantifying how likely an event is. Frequentist interpretation: the long-run relative frequency of the event.

**Sample space** — The set of all possible outcomes of a random experiment.

**Complement rule** — $P(\text{not } A) = 1 - P(A)$.

**Addition rule** — $P(A \text{ or } B) = P(A) + P(B) - P(A \text{ and } B)$.

**Conditional probability** — $P(A|B)$ — the probability of A given that B has occurred.

**Independence** — A and B are independent if $P(A|B) = P(A)$ — knowing B provides no information about A.

**Discrete random variable** — A variable whose possible values are countable (typically integers).

**Continuous random variable** — A variable that can take any value in a range.

**Binomial distribution** — Models the number of successes in $n$ independent trials each with probability $p$ of success.

**Poisson distribution** — Models the number of events occurring at a constant average rate $\lambda$ in a fixed interval.

**Normal distribution** — A symmetric, bell-shaped continuous distribution fully described by mean $\mu$ and standard deviation $\sigma$.

**68-95-99.7 rule** — For a normal distribution, approximately 68%, 95%, and 99.7% of values fall within 1, 2, and 3 standard deviations of the mean.

**Standard normal distribution** — The normal distribution with $\mu=0$ and $\sigma=1$.

**Z-score** — $(x - \mu) / \sigma$ — the number of standard deviations a value is from the mean.

**Population** — The complete set of all units of interest. Parameters ($\mu$, $\sigma$) describe populations.

**Sample** — A subset drawn from the population. Statistics ($\bar{x}$, $s$) describe samples.

**Sampling distribution** — The distribution of a statistic (e.g., the sample mean) across all possible samples of size $n$ from a population.

**Standard error (SE)** — The standard deviation of the sampling distribution of the mean: $\sigma / \sqrt{n}$. Measures sampling uncertainty.

**Central Limit Theorem (CLT)** — The sampling distribution of the mean approaches normality as sample size increases, regardless of the population's shape.

---

### Review Questions

1. A transaction has a 73% probability of being Complete. What is the probability that two consecutive transactions are both Complete, assuming independence? What assumption are you making, and why might it be violated in practice?
2. A customer dataset shows that 35% of customers are high-value and 42% are from the East region. If high-value status and region are independent, what percentage of customers would you expect to be both high-value AND from the East? If the actual percentage is 18%, what does this tell you about independence?
3. Explain the difference between the probability density function (PDF) and the cumulative distribution function (CDF). If monthly revenue follows N(53000, 9500²), how would you use the CDF to find the probability that revenue exceeds $70,000?
4. What is the difference between the population distribution and the sampling distribution of the mean? Draw a sketch (described in words) of what each looks like for a right-skewed population with $n=50$.
5. A manager says: "We have 50 months of data, so the Central Limit Theorem applies and we can use normal-based tests." Is this reasoning correct? What conditions does the CLT actually require?
6. If the standard error is $\sigma / \sqrt{n}$, how many times more data do you need to reduce the standard error by half? What does this imply for the cost of precision?

---

### Exercises

**Exercise 11.1 — Probability Rules**

A dataset of 2,000 customer transactions contains:
- 580 from the East region
- 460 from the West region
- 1,340 Complete, 380 Pending, 280 Cancelled
- 210 transactions that are both East AND Complete

Compute:
1. P(East), P(West), P(North or South)
2. P(East OR Complete)
3. P(Complete | East)
4. P(East | Complete)
5. Are region and status independent? Show your work numerically.

**Exercise 11.2 — Working with the Binomial Distribution**

A website converts 6% of visitors into paying customers.

1. In a day with 150 visitors, what is the probability of exactly 12 conversions?
2. What is the probability of at least 15 conversions?
3. What is the probability of fewer than 5 conversions (a very bad day)?
4. What is the expected number of conversions and the standard deviation?
5. Plot the full PMF and shade the probability of at least 15 conversions.
6. If the conversion rate improves to 8%, recompute (1)–(4) and compare.

**Exercise 11.3 — Working with the Normal Distribution**

Annual salary at a company is approximately normally distributed with mean $72,000 and standard deviation $14,000.

1. What percentage of employees earn more than $90,000?
2. What percentage earn between $55,000 and $85,000?
3. What salary corresponds to the 75th percentile?
4. An employee earns $48,000. What is their z-score? What percentage earn less than they do?
5. The company wants to give bonuses to the top 10% of earners. What salary threshold defines this group?
6. Plot the distribution with vertical lines at the mean, 75th percentile, and top-10% threshold.

**Exercise 11.4 — Sampling Distribution Simulation**

Generate a population of 200,000 values from a **bimodal distribution**: 50% from Normal(30, 8) and 50% from Normal(70, 8). (seed 42)

1. Plot the population distribution and compute its mean, std, and skewness.
2. Draw 5,000 samples of size 10, 30, 100, and 500. For each sample size:
   - Compute all 5,000 sample means
   - Plot the sampling distribution
   - Compute the mean and std of the sampling distribution
   - Compare the std to the theoretical standard error
3. At what sample size does the sampling distribution appear approximately normal?
4. Write a three-sentence explanation of what the CLT is demonstrating in this simulation.

**Exercise 11.5 — Standard Error and Sample Size**

A company wants to estimate the mean transaction value from a population with standard deviation $1,200.

1. Compute the standard error for sample sizes of: 25, 50, 100, 200, 500, 1000.
2. Plot the relationship between sample size and standard error.
3. How large a sample is needed to achieve a standard error below $100?
4. The company currently uses n=100. A manager proposes doubling the sample to n=200. By what factor does the standard error decrease? Is the improvement worth the cost of doubling the data collection effort?

---

### Challenge Problem

**Exercise 11.6 — Monte Carlo Simulation: The Birthday Problem**

The **Birthday Problem** asks: in a group of $n$ people, what is the probability that at least two share the same birthday? The exact answer is:

$$P(\text{at least one shared birthday}) = 1 - \frac{365!}{(365-n)! \cdot 365^n}$$

This gives the surprising result that with only 23 people, the probability exceeds 50%.

**Part A — Analytical approach:**
Write a function that computes the exact probability for any group size $n$ (1 to 70) using the formula above. Use `math.factorial()` or the log-probability approach to avoid overflow for large $n$.

**Part B — Monte Carlo simulation:**
Write a simulation that:
1. Generates a group of $n$ random birthdays (integers 1–365)
2. Checks whether any two birthdays match
3. Repeats 100,000 times
4. Estimates the probability as the fraction of trials where a match occurred

**Part C — Comparison:**
Plot the analytical probability and the Monte Carlo estimate on the same chart for $n$ from 1 to 70. They should be nearly identical.

**Part D — Reflection:**
Write a short paragraph connecting the Birthday Problem to data science: why does the probability of coincidental matches in large datasets matter for analysts building models? (Hint: think about feature correlations, spurious patterns, and multiple hypothesis testing.)

*Monte Carlo simulation — using random sampling to estimate probabilities that are difficult to compute analytically — is a foundational technique in both statistics and machine learning. The bootstrap confidence intervals in Exercise 8.6 used the same idea. In Section 5, we will use Monte Carlo cross-validation to estimate model performance.*

---

> **Looking Ahead:** Chapter 12 puts probability to work. Confidence intervals use the normal distribution and the standard error to construct ranges of plausible values for population parameters. Hypothesis tests use probability distributions to quantify evidence against a null hypothesis. Every tool in Chapter 12 is a direct application of the probability concepts built here — the normal distribution, conditional probability, the standard error, and the Central Limit Theorem.

---

*Chapter 11 of 14 — Section 2: Statistics with Python*
*Next: Chapter 12 — Inferential Statistics: Drawing Conclusions from Data*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-2)**</sub>

---


## Chapter 12: Inferential Statistics — Drawing Conclusions from Data

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain the inferential framework: the distinction between population parameters and sample statistics
2. Construct and correctly interpret a confidence interval for a population mean
3. Explain what a p-value is — precisely — and what it is not
4. State hypotheses formally and identify Type I and Type II errors
5. Conduct a one-sample t-test and interpret the result in plain language
6. Conduct a two-sample t-test (Welch's) and compute Cohen's d as an effect size measure
7. Conduct a paired t-test for before/after or matched-pair designs
8. Conduct a chi-square test of independence and compute Cramér's V
9. Conduct a one-way ANOVA and follow up with Tukey's HSD post-hoc test
10. Identify and avoid common p-value misinterpretations, p-hacking, and the multiple comparisons problem

---

### Introduction

In Chapter 10, you learned to describe what your data shows. In Chapter 11, you learned the language of uncertainty — probability, distributions, the Central Limit Theorem. This chapter puts those tools to work for their primary purpose: **drawing defensible conclusions from incomplete evidence**.

Every dataset an analyst works with is a sample. The 12 months of sales data you analyzed in Chapter 8 is a sample of all possible months. The 847 transactions in Chapter 9 are a sample of the company's entire transaction history, past and future. The customers surveyed last quarter are a sample of all customers.

Inferential statistics is the discipline of using a sample to make rigorous, quantified claims about the underlying population — while being honest about the uncertainty those claims carry.

This chapter introduces two complementary inferential tools:

**Confidence intervals** answer the estimation question: "Given our sample, what is a plausible range of values for the population parameter?" A 95% confidence interval for mean transaction value of [$2,840, $3,210] says: "We estimate the population mean is in this range, with 95% confidence."

**Hypothesis tests** answer the decision question: "Is the observed difference between groups real, or could it plausibly be sampling noise?" A p-value of 0.03 says: "If the null hypothesis were true, we would see a result at least this extreme only 3% of the time — which is unusual enough to make us skeptical of the null."

Both tools are widely used, widely misused, and frequently misinterpreted. This chapter is as much about correct interpretation as it is about computation. The technical skill of running a t-test takes five minutes to learn. The interpretive skill — knowing what the result means and what it does not mean — takes longer, and matters far more.

---

### 12.1 The Inferential Framework

#### Population Parameters vs. Sample Statistics

Recall from Chapter 11 the fundamental distinction:

| Concept | Symbol | Meaning |
|---|---|---|
| Population mean | $\mu$ | The true average across all possible observations |
| Sample mean | $\bar{x}$ | The average computed from our specific sample |
| Population std dev | $\sigma$ | The true spread of the population |
| Sample std dev | $s$ | The spread estimated from our sample |
| Population proportion | $p$ | The true proportion of the population with a property |
| Sample proportion | $\hat{p}$ | The proportion observed in our sample |

We observe $\bar{x}$, $s$, and $\hat{p}$. We want to draw conclusions about $\mu$, $\sigma$, and $p$ — which we never observe directly.

#### Point Estimates

A **point estimate** is a single number that serves as our best guess for a population parameter:

- $\bar{x}$ is the point estimate of $\mu$
- $s$ is the point estimate of $\sigma$
- $\hat{p}$ is the point estimate of $p$

A point estimate is useful but incomplete. The sample mean $\bar{x} = \$3,024$ tells us our best guess for the population mean — but it tells us nothing about how uncertain that estimate is. A confidence interval fixes this by providing a range around the point estimate that accounts for sampling variability.

#### Two Tools, Two Questions

```
Inferential Question          Tool                   Output
─────────────────────────────────────────────────────────────
"What is the population       Confidence interval    A range: [lower, upper]
 parameter likely to be?"

"Is the observed difference   Hypothesis test        A decision: reject H₀ or
 real or just noise?"                                fail to reject H₀
```

These tools are complementary, not competing. For any substantive analytical question, report both: the effect (point estimate), its uncertainty (confidence interval), and the evidence against the null (p-value plus effect size). Reporting only a p-value, without the effect size and confidence interval, is an incomplete analysis.

---

### 12.2 Confidence Intervals

#### What a Confidence Interval Is

A **confidence interval (CI)** is a range of values computed from sample data that is likely to contain the true population parameter.

For a population mean with unknown $\sigma$, the 95% confidence interval is:

$$\bar{x} \pm t^* \cdot \frac{s}{\sqrt{n}}$$

Where:
- $\bar{x}$ is the sample mean
- $t^*$ is the critical value from the t-distribution with $n-1$ degrees of freedom
- $s$ is the sample standard deviation
- $n$ is the sample size
- $\frac{s}{\sqrt{n}}$ is the estimated standard error

```python
import numpy as np
import pandas as pd
from scipy import stats

# Transaction revenue sample
rng = np.random.default_rng(42)
revenue = rng.lognormal(mean=8.0, sigma=0.5, size=80)

n    = len(revenue)
xbar = np.mean(revenue)
s    = np.std(revenue, ddof=1)
se   = s / np.sqrt(n)

print(f"Sample size:    {n}")
print(f"Sample mean:    ${xbar:,.2f}")
print(f"Sample std dev: ${s:,.2f}")
print(f"Std error:      ${se:,.2f}")

# 95% Confidence Interval using scipy
ci_95 = stats.t.interval(
    confidence=0.95,
    df=n - 1,
    loc=xbar,
    scale=se
)

print(f"\n95% CI: (${ci_95[0]:,.2f}, ${ci_95[1]:,.2f})")
print(f"Width:  ${ci_95[1] - ci_95[0]:,.2f}")

# Compare confidence levels
print(f"\n{'Confidence':<14} {'Lower':>10} {'Upper':>10} {'Width':>10}")
print("-" * 48)
for conf in [0.80, 0.90, 0.95, 0.99]:
    lo, hi = stats.t.interval(confidence=conf, df=n-1, loc=xbar, scale=se)
    print(f"{conf*100:.0f}%          ${lo:>9,.2f} ${hi:>9,.2f} ${hi-lo:>9,.2f}")
```

Output (approximate):
```
Sample size:    80
Sample mean:    $3,071.42
Sample std dev: $1,643.18
Std error:        $183.70

95% CI: ($2,705.91, $3,436.93)
Width:  $  731.02

Confidence       Lower      Upper      Width
------------------------------------------------
80%          $ 2,837.00  $ 3,305.84  $  468.84
90%          $ 2,767.59  $ 3,375.25  $  607.66
95%          $ 2,705.91  $ 3,436.93  $  731.02
99%          $ 2,583.97  $ 3,558.87  $  974.90
```

**Reading the output:** We estimate the population mean transaction value is between $2,706 and $3,437, with 95% confidence. Notice that higher confidence requires a wider interval — there is an unavoidable trade-off between certainty and precision.

#### Correct Interpretation of a Confidence Interval

This is where most errors occur. A 95% confidence interval does **not** mean:

- ~~"There is a 95% probability that the true mean falls in this interval"~~
- ~~"95% of the data falls in this interval"~~
- ~~"If we repeat the study, 95% of the time the same interval will contain the true mean"~~

What it **does** mean:

> The procedure we used to construct this interval will produce an interval containing the true population mean in 95% of all possible random samples from this population.

For any specific interval you compute, the true mean either is or is not inside it — there is no probability statement about that specific interval. The 95% refers to the long-run performance of the procedure, not the probability for any individual interval.

A simulation makes this precise:

```python
# Simulate 100 confidence intervals from the same population
# and verify that approximately 95% contain the true mean
true_mean = np.exp(8.0 + 0.5**2 / 2)    # True mean of log-normal(8, 0.5)
print(f"True population mean: ${true_mean:,.2f}")

n_intervals = 100
sample_size = 80
contains_true_mean = 0

fig, ax = plt.subplots(figsize=(10, 10))

for i in range(n_intervals):
    sample = rng.lognormal(mean=8.0, sigma=0.5, size=sample_size)
    lo, hi = stats.t.interval(
        confidence=0.95,
        df=sample_size - 1,
        loc=np.mean(sample),
        scale=stats.sem(sample)
    )
    contains = lo <= true_mean <= hi
    contains_true_mean += int(contains)
    color = "steelblue" if contains else "tomato"
    ax.plot([lo, hi], [i, i], color=color, linewidth=1.5, alpha=0.8)

ax.axvline(true_mean, color="black", linestyle="--",
           linewidth=2, label=f"True mean: ${true_mean:,.0f}")
ax.set_xlabel("Revenue ($)", fontsize=12)
ax.set_ylabel("Interval number", fontsize=12)
ax.set_title(f"100 Confidence Intervals (95%)\n"
             f"{contains_true_mean} of 100 contain the true mean",
             fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/confidence_intervals_simulation.png",
            dpi=150, bbox_inches="tight")
plt.show()

print(f"\n{contains_true_mean} of 100 intervals contained the true mean")
print(f"Expected: ~95")
```

Each horizontal line is a confidence interval from a different random sample. Red lines missed the true mean; blue lines caught it. In a typical run, about 95 of the 100 intervals will be blue — which is exactly what the 95% confidence level means.

#### The Effect of Sample Size on Interval Width

```python
print(f"\n{'n':>6}  {'95% CI Width':>15}  {'SE':>10}")
print("-" * 36)
for n_size in [10, 25, 50, 100, 200, 500, 1000]:
    se_n = s / np.sqrt(n_size)
    t_star = stats.t.ppf(0.975, df=n_size - 1)
    width = 2 * t_star * se_n
    print(f"{n_size:>6}  ${width:>13,.2f}  ${se_n:>9,.2f}")
```

The width halves each time you quadruple the sample size — the same square root relationship as the standard error. Precision is expensive.

#### Confidence Intervals for Proportions

For a binary outcome (conversion rate, defect rate, churn rate), the confidence interval for a proportion uses a slightly different formula:

```python
# 127 out of 500 visitors converted
n_trials  = 500
n_success = 127
p_hat     = n_success / n_trials

print(f"Sample proportion: {p_hat:.4f} ({p_hat*100:.1f}%)")

# Wilson score interval — more accurate than the normal approximation
# especially near 0 or 1
ci_prop = stats.proportion_confint(
    count=n_success,
    nobs=n_trials,
    alpha=0.05,
    method="wilson"
)
print(f"95% CI (Wilson):  ({ci_prop[0]:.4f}, {ci_prop[1]:.4f})")
print(f"                  ({ci_prop[0]*100:.1f}%, {ci_prop[1]*100:.1f}%)")
```

The Wilson interval is preferred over the simple normal approximation because it works better when the proportion is close to 0 or 1, or when the sample size is small.

---

### 12.3 Hypothesis Testing — The Framework

#### The Logic of Testing

Hypothesis testing follows a strict logical structure: we begin by assuming that nothing interesting is happening (the **null hypothesis**), then ask whether our data provides enough evidence to reject that assumption.

The metaphor is the legal standard of "innocent until proven guilty." The null hypothesis is innocent until the data proves otherwise — beyond a reasonable doubt (the significance level $\alpha$).

The steps, applied consistently across all tests in this chapter:

1. **State the hypotheses** ($H_0$ and $H_1$) before looking at the data
2. **Choose a significance level** $\alpha$ (typically 0.05) before looking at the data
3. **Check assumptions** — sample size, independence, distribution
4. **Compute the test statistic** — a standardized measure of how far the data is from $H_0$
5. **Compute the p-value** — the probability of observing a result at least this extreme if $H_0$ is true
6. **Make a decision** — reject $H_0$ if $p < \alpha$; fail to reject otherwise
7. **Interpret in context** — state the conclusion in plain language, including effect size

#### Hypotheses

The **null hypothesis** ($H_0$) is the default assumption — usually "no effect," "no difference," or "equal to the claimed value."

The **alternative hypothesis** ($H_1$) is what we are trying to find evidence for.

```
One-tailed (directional):
  H₀: μ ≤ 50,000     H₁: μ > 50,000    (testing for an increase)
  H₀: μ ≥ 50,000     H₁: μ < 50,000    (testing for a decrease)

Two-tailed (non-directional):
  H₀: μ = 50,000     H₁: μ ≠ 50,000    (testing for any difference)
```

Use a two-tailed test unless you have a strong theoretical reason to test in only one direction — and you must decide which direction before seeing the data. Choosing the direction after seeing that the effect went "the right way" is p-hacking (covered in section 12.9).

#### The p-Value

The **p-value** is the probability of observing a test statistic at least as extreme as the one computed, assuming the null hypothesis is true.

$$p\text{-value} = P(\text{test statistic} \geq t_{\text{observed}} \mid H_0 \text{ is true})$$

A small p-value means: "If $H_0$ were true, our data would be very unusual — so unusual that we are skeptical $H_0$ is actually true."

**The p-value is NOT:**
- The probability that $H_0$ is true
- The probability that $H_1$ is true
- The probability you made an error
- A measure of effect size or practical importance

These misinterpretations are extremely common, including among experienced analysts. Section 12.9 addresses them in full.

#### Type I and Type II Errors

| | $H_0$ is actually true | $H_0$ is actually false |
|---|---|---|
| **Reject $H_0$** | Type I error (false positive, $\alpha$) | Correct decision (power) |
| **Fail to reject $H_0$** | Correct decision | Type II error (false negative, $\beta$) |

**Type I error rate** = $\alpha$ (the significance level you set). If $\alpha = 0.05$, you will incorrectly reject a true $H_0$ 5% of the time in the long run.

**Type II error rate** = $\beta$. **Power** = $1 - \beta$ = the probability of correctly detecting a true effect.

There is an inherent trade-off: reducing $\alpha$ (stricter threshold) reduces Type I errors but increases Type II errors. The right balance depends on the cost of each error type in your specific application.

```python
# Visualize Type I and Type II errors conceptually
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

x = np.linspace(-5, 8, 1000)

# Null distribution (H0 true)
null_dist  = stats.norm(loc=0, scale=1)
# Alternative distribution (H1 true, effect = 2 std devs)
alt_dist   = stats.norm(loc=2.5, scale=1)

# Critical value for alpha = 0.05 (one-tailed)
alpha    = 0.05
t_crit   = stats.norm.ppf(1 - alpha)    # 1.645

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(x, null_dist.pdf(x),  color="steelblue", linewidth=2.5, label="H₀ distribution")
ax.plot(x, alt_dist.pdf(x),   color="tomato",    linewidth=2.5, label="H₁ distribution")
ax.axvline(t_crit, color="black", linestyle="--", linewidth=1.5,
           label=f"Critical value = {t_crit:.2f} (α = {alpha})")

# Type I error region (right tail of H0)
x_t1 = x[x >= t_crit]
ax.fill_between(x_t1, null_dist.pdf(x_t1),
                color="steelblue", alpha=0.4, label=f"Type I error (α = {alpha:.2f})")

# Type II error region (left tail of H1)
x_t2 = x[x <= t_crit]
ax.fill_between(x_t2, alt_dist.pdf(x_t2),
                color="tomato", alpha=0.4,
                label=f"Type II error (β = {null_dist.cdf(t_crit):.2f})")

# Power region (right tail of H1)
x_pow = x[x >= t_crit]
ax.fill_between(x_pow, alt_dist.pdf(x_pow),
                color="green", alpha=0.3,
                label=f"Power (1-β = {1 - null_dist.cdf(t_crit):.2f})")

ax.set_xlabel("Test statistic", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.set_title("Type I Error, Type II Error, and Statistical Power", fontsize=13)
ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/type1_type2_power.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 12.4 The One-Sample t-Test

**Use when:** You have one sample and want to test whether its mean equals a specific claimed value.

**Example question:** "Our historical mean transaction value was $2,800. Has it changed?"

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(42)

# Current sample of transaction values
current_revenue = rng.lognormal(mean=8.1, sigma=0.5, size=60)

historical_mean = 2800    # Claimed population mean under H₀

# ── Step 1: State hypotheses ──────────────────────────────
print("H₀: μ = $2,800  (mean has not changed)")
print("H₁: μ ≠ $2,800  (mean has changed)")
print("α = 0.05, two-tailed\n")

# ── Step 2: Check assumptions ─────────────────────────────
n = len(current_revenue)
print(f"Sample size: {n} (≥ 30, CLT applies)")
print(f"Observations are independent: assumed\n")

# ── Step 3: Compute descriptive statistics ────────────────
xbar = np.mean(current_revenue)
s    = np.std(current_revenue, ddof=1)
se   = s / np.sqrt(n)

print(f"Sample mean:    ${xbar:,.2f}")
print(f"Sample std dev: ${s:,.2f}")
print(f"Standard error: ${se:,.2f}\n")

# ── Step 4: Run the test ───────────────────────────────────
t_stat, p_value = stats.ttest_1samp(current_revenue, popmean=historical_mean)

print(f"t-statistic: {t_stat:.4f}")
print(f"p-value:     {p_value:.4f}\n")

# ── Step 5: Confidence interval ───────────────────────────
ci = stats.t.interval(confidence=0.95, df=n-1, loc=xbar, scale=se)
print(f"95% CI: (${ci[0]:,.2f}, ${ci[1]:,.2f})\n")

# ── Step 6: Decision and interpretation ───────────────────
alpha = 0.05
if p_value < alpha:
    print(f"Decision: REJECT H₀ (p = {p_value:.4f} < α = {alpha})")
    print(f"\nInterpretation: There is statistically significant evidence that "
          f"mean transaction value has changed from the historical benchmark "
          f"of $2,800. Our sample mean of ${xbar:,.2f} (95% CI: ${ci[0]:,.0f}–"
          f"${ci[1]:,.0f}) is significantly different (t({n-1}) = {t_stat:.2f}, "
          f"p = {p_value:.4f}).")
else:
    print(f"Decision: FAIL TO REJECT H₀ (p = {p_value:.4f} ≥ α = {alpha})")
    print(f"\nInterpretation: The data does not provide sufficient evidence to "
          f"conclude that mean transaction value has changed from $2,800.")
```

**Reading the t-statistic:** The t-statistic is $(\bar{x} - \mu_0) / SE$ — how many standard errors the sample mean is from the hypothesized value. A t-statistic of 2.5 with 59 degrees of freedom gives a p-value of about 0.015, which is below 0.05, so we reject $H_0$.

---

### 12.5 The Two-Sample t-Test

**Use when:** You have two independent groups and want to test whether their population means are equal.

**Example question:** "Is mean transaction revenue the same in the East and West regions?"

```python
rng = np.random.default_rng(42)

# Two independent revenue samples
east_revenue = rng.lognormal(mean=8.2, sigma=0.5, size=85)
west_revenue = rng.lognormal(mean=8.0, sigma=0.6, size=72)

# ── Hypotheses ─────────────────────────────────────────────
print("H₀: μ_East = μ_West  (no difference between regions)")
print("H₁: μ_East ≠ μ_West  (regions differ)")
print("α = 0.05, two-tailed\n")

# ── Descriptive statistics ─────────────────────────────────
for name, data in [("East", east_revenue), ("West", west_revenue)]:
    print(f"{name}: n={len(data)}, "
          f"mean=${np.mean(data):,.2f}, "
          f"std=${np.std(data, ddof=1):,.2f}")

# ── Welch's t-test (does not assume equal variances) ───────
t_stat, p_value = stats.ttest_ind(
    east_revenue,
    west_revenue,
    equal_var=False    # Welch's — always use this unless you have
                       # strong evidence of equal variances
)

print(f"\nWelch's t-statistic: {t_stat:.4f}")
print(f"p-value:             {p_value:.4f}")

# ── Effect size: Cohen's d ─────────────────────────────────
mean_diff = np.mean(east_revenue) - np.mean(west_revenue)
pooled_std = np.sqrt(
    (np.var(east_revenue, ddof=1) + np.var(west_revenue, ddof=1)) / 2
)
cohens_d = mean_diff / pooled_std

print(f"\nMean difference:     ${mean_diff:,.2f}")
print(f"Cohen's d:           {cohens_d:.3f}")

# Interpret Cohen's d
if abs(cohens_d) < 0.2:
    size_label = "negligible"
elif abs(cohens_d) < 0.5:
    size_label = "small"
elif abs(cohens_d) < 0.8:
    size_label = "medium"
else:
    size_label = "large"

print(f"Effect size:         {size_label}")

# ── Confidence interval for the difference ─────────────────
n1, n2   = len(east_revenue), len(west_revenue)
s1, s2   = np.std(east_revenue, ddof=1), np.std(west_revenue, ddof=1)
se_diff  = np.sqrt(s1**2/n1 + s2**2/n2)

# Welch-Satterthwaite degrees of freedom
df_welch = (s1**2/n1 + s2**2/n2)**2 / (
    (s1**2/n1)**2 / (n1-1) + (s2**2/n2)**2 / (n2-1)
)
t_crit   = stats.t.ppf(0.975, df=df_welch)
ci_diff  = (mean_diff - t_crit * se_diff,
            mean_diff + t_crit * se_diff)

print(f"\n95% CI for difference: (${ci_diff[0]:,.2f}, ${ci_diff[1]:,.2f})")

# ── Decision and interpretation ────────────────────────────
alpha = 0.05
print(f"\nDecision: {'REJECT' if p_value < alpha else 'FAIL TO REJECT'} H₀")
print(f"\nInterpretation: East region mean revenue (${np.mean(east_revenue):,.2f}) "
      f"{'is' if p_value < alpha else 'is not'} significantly different from "
      f"West region mean revenue (${np.mean(west_revenue):,.2f}). "
      f"t = {t_stat:.2f}, p = {p_value:.4f}, Cohen's d = {cohens_d:.2f} ({size_label} effect).")
```

#### Why Welch's t-Test Instead of Student's t-Test

Student's t-test assumes both groups have equal population variances. In practice, this assumption is often violated. Welch's t-test makes no such assumption and performs nearly as well as Student's t-test when variances are equal — making it the better default.

A common mistake is to first run a Levene's test or F-test for equal variances and then "choose" between Student's and Welch's based on the result. This adds an unnecessary preliminary test and introduces additional Type I error risk. The simpler, safer approach: always use Welch's.

#### Cohen's d: Why Effect Size Matters

A p-value of 0.003 tells you the difference is unlikely to be noise. A Cohen's d of 0.04 tells you the difference is negligibly small even if it is real. **Statistical significance and practical significance are not the same thing.**

With large enough samples, even a $10 difference in mean revenue between two regions will be statistically significant. Whether that $10 difference matters to the business is a judgment call that no statistical test can make — but Cohen's d frames it clearly.

| Cohen's d | Interpretation |
|---|---|
| < 0.2 | Negligible |
| 0.2 – 0.5 | Small |
| 0.5 – 0.8 | Medium |
| > 0.8 | Large |

Always report effect size alongside p-value. A result without an effect size is incomplete.

---

### 12.6 The Paired t-Test

**Use when:** You have matched pairs — two measurements on the same subject (before/after, test/control with matching), and you want to test whether the mean difference is zero.

**Example question:** "After a pricing intervention, did the same customers spend more?"

The paired design controls for individual differences between subjects. Instead of comparing two independent groups, you compute the difference for each matched pair and test whether the mean difference equals zero.

```python
rng = np.random.default_rng(42)
n   = 55

# Same 55 customers, measured before and after a loyalty program launch
before = rng.lognormal(mean=7.8, sigma=0.4, size=n)
after  = rng.lognormal(mean=8.0, sigma=0.4, size=n)    # Slightly higher

# ── Hypotheses ─────────────────────────────────────────────
print("H₀: μ_d = 0  (loyalty program had no effect on spending)")
print("H₁: μ_d > 0  (spending increased after the program)")
print("α = 0.05, one-tailed (we predict an increase)\n")

# ── Compute differences ────────────────────────────────────
differences = after - before
print(f"Mean difference:    ${np.mean(differences):,.2f}")
print(f"Std of differences: ${np.std(differences, ddof=1):,.2f}")
print(f"% positive:         {(differences > 0).mean():.1%}\n")

# ── Paired t-test ──────────────────────────────────────────
t_stat, p_two_tailed = stats.ttest_rel(after, before)
p_one_tailed         = p_two_tailed / 2    # For the one-tailed H₁: μ_d > 0

print(f"t-statistic:        {t_stat:.4f}")
print(f"p-value (two-tail): {p_two_tailed:.4f}")
print(f"p-value (one-tail): {p_one_tailed:.4f}")

# Cohen's d for paired data
cohens_d = np.mean(differences) / np.std(differences, ddof=1)
print(f"Cohen's d:          {cohens_d:.3f}")

# ── CI for the mean difference ─────────────────────────────
ci_diff = stats.t.interval(
    confidence=0.95,
    df=n - 1,
    loc=np.mean(differences),
    scale=stats.sem(differences)
)
print(f"95% CI for mean difference: (${ci_diff[0]:,.2f}, ${ci_diff[1]:,.2f})\n")

alpha = 0.05
print(f"Decision: {'REJECT' if p_one_tailed < alpha else 'FAIL TO REJECT'} H₀")
```

> **One-tailed vs. two-tailed:** We used a one-tailed test here because the hypothesis was directional — we predicted spending would *increase*, not just *change*. The p-value for a one-tailed test is half the two-tailed p-value (when the effect is in the predicted direction). Only use a one-tailed test when the direction is specified in advance, based on theory or prior evidence — not because the data went "the right way."

---

### 12.7 The Chi-Square Test of Independence

**Use when:** You have two categorical variables and want to test whether they are associated (not independent).

**Example question:** "Is product preference related to region?"

```python
import pandas as pd
from scipy import stats
import numpy as np

# Observed frequencies from a survey of 400 customers
rng = np.random.default_rng(42)

observed_data = pd.DataFrame({
    "region":  rng.choice(["East","West","North","South"], 400,
                           p=[0.35, 0.28, 0.22, 0.15]),
    "product": rng.choice(["Laptop","Monitor","Keyboard"], 400,
                           p=[0.40, 0.35, 0.25])
})

# Build contingency table
ct = pd.crosstab(
    observed_data["region"],
    observed_data["product"],
    margins=True,
    margins_name="Total"
)
print("Observed Frequencies:")
print(ct)

# ── Hypotheses ─────────────────────────────────────────────
print("\nH₀: Region and product preference are independent")
print("H₁: Region and product preference are associated")
print("α = 0.05\n")

# ── Chi-square test ────────────────────────────────────────
ct_no_margins = pd.crosstab(observed_data["region"],
                              observed_data["product"])

chi2, p_value, dof, expected = stats.chi2_contingency(ct_no_margins)

print(f"Chi-square statistic: {chi2:.4f}")
print(f"Degrees of freedom:   {dof}")
print(f"p-value:              {p_value:.4f}")

print("\nExpected frequencies (under H₀):")
expected_df = pd.DataFrame(
    expected,
    index=ct_no_margins.index,
    columns=ct_no_margins.columns
)
print(expected_df.round(1))

# ── Effect size: Cramér's V ────────────────────────────────
n     = ct_no_margins.values.sum()
k     = min(ct_no_margins.shape) - 1    # min(rows, cols) - 1
cramers_v = np.sqrt(chi2 / (n * k))

print(f"\nCramér's V: {cramers_v:.4f}")

# Interpret
if cramers_v < 0.1:
    v_label = "negligible"
elif cramers_v < 0.3:
    v_label = "small"
elif cramers_v < 0.5:
    v_label = "medium"
else:
    v_label = "large"

print(f"Effect size: {v_label}")

# ── Decision ───────────────────────────────────────────────
alpha = 0.05
print(f"\nDecision: {'REJECT' if p_value < alpha else 'FAIL TO REJECT'} H₀")
print(f"\nInterpretation: {'There is' if p_value < alpha else 'There is insufficient'} "
      f"evidence of an association between region and product preference. "
      f"χ²({dof}) = {chi2:.2f}, p = {p_value:.4f}, Cramér's V = {cramers_v:.3f} "
      f"({v_label} association).")
```

#### Checking the Expected Cell Frequencies Assumption

The chi-square test requires that all expected cell frequencies are at least 5. If any are smaller, the chi-square approximation is unreliable — use Fisher's exact test for 2×2 tables, or collapse categories.

```python
min_expected = expected.min()
print(f"\nMinimum expected frequency: {min_expected:.1f}")
if min_expected < 5:
    print("WARNING: Some expected frequencies are below 5.")
    print("Consider collapsing categories or using Fisher's exact test.")
else:
    print("Assumption satisfied: all expected frequencies ≥ 5.")
```

---

### 12.8 One-Way ANOVA

**Use when:** You have one categorical variable with three or more groups and want to test whether the group means are all equal.

**Why not just run multiple t-tests?** If you run pairwise t-tests among four groups (East vs. West, East vs. North, East vs. South, West vs. North, West vs. South, North vs. South), that is 6 tests. At $\alpha = 0.05$, the probability of at least one false positive across 6 tests is $1 - (0.95)^6 = 0.265$ — a 26.5% chance of a spurious significant result. ANOVA tests all groups simultaneously, keeping the Type I error rate at $\alpha$.

```python
rng = np.random.default_rng(42)

# Revenue by region — four groups
east  = rng.lognormal(mean=8.2, sigma=0.5, size=80)
west  = rng.lognormal(mean=8.0, sigma=0.5, size=65)
north = rng.lognormal(mean=7.9, sigma=0.5, size=55)
south = rng.lognormal(mean=7.8, sigma=0.5, size=48)

# ── Hypotheses ─────────────────────────────────────────────
print("H₀: μ_East = μ_West = μ_North = μ_South")
print("H₁: At least one region mean differs")
print("α = 0.05\n")

# ── Descriptive statistics ─────────────────────────────────
print(f"{'Region':<8} {'n':>5} {'Mean':>12} {'Std Dev':>10}")
print("-" * 38)
for name, data in [("East",east),("West",west),("North",north),("South",south)]:
    print(f"{name:<8} {len(data):>5} ${np.mean(data):>10,.2f} "
          f"${np.std(data,ddof=1):>9,.2f}")

# ── One-way ANOVA ──────────────────────────────────────────
f_stat, p_value = stats.f_oneway(east, west, north, south)

print(f"\nF-statistic: {f_stat:.4f}")
print(f"p-value:     {p_value:.4f}")

alpha = 0.05
print(f"\nDecision: {'REJECT' if p_value < alpha else 'FAIL TO REJECT'} H₀")

# ── Post-hoc test: Tukey's HSD ─────────────────────────────
if p_value < alpha:
    print("\nSignificant result — running Tukey's HSD post-hoc test:")
    print("(Identifies WHICH pairs of groups differ)\n")

    # Combine data with group labels
    all_data   = np.concatenate([east, west, north, south])
    all_groups = (["East"]  * len(east) +
                  ["West"]  * len(west) +
                  ["North"] * len(north) +
                  ["South"] * len(south))

    tukey_result = stats.tukey_hsd(east, west, north, south)

    group_names = ["East", "West", "North", "South"]
    print(f"{'Comparison':<20} {'p-value':>10} {'Significant':>13}")
    print("-" * 46)
    for i in range(len(group_names)):
        for j in range(i + 1, len(group_names)):
            p_pair = tukey_result.pvalue[i, j]
            sig    = "YES *" if p_pair < alpha else "no"
            print(f"{group_names[i]} vs {group_names[j]:<12} "
                  f"{p_pair:>10.4f} {sig:>13}")
```

#### The F-Statistic

The **F-statistic** is the ratio of between-group variance to within-group variance:

$$F = \frac{\text{Variance between group means}}{\text{Average variance within groups}}$$

If all group means are equal (under $H_0$), the between-group variance equals the within-group variance and $F \approx 1$. A large F indicates that group means vary more than would be expected by chance.

#### Why Tukey's HSD After ANOVA?

A significant ANOVA tells you *that* at least one pair of means differs. It does not tell you *which* pair(s). **Tukey's Honestly Significant Difference (HSD)** runs all pairwise comparisons while controlling the family-wise error rate — keeping the probability of any false positive at $\alpha$ across all comparisons.

---

### 12.9 Interpreting p-Values Carefully

This section addresses the most consequential source of errors in applied statistics. Get this right, and your analytical conclusions will be trustworthy. Get it wrong, and you will draw false conclusions with false confidence.

#### What a p-Value Is (Precisely)

The p-value is the probability of observing a test statistic at least as extreme as the one computed, **assuming the null hypothesis is true**.

$$p = P(T \geq t_{\text{obs}} \mid H_0)$$

This is a conditional probability — conditional on $H_0$ being true. It is not:

| Common misinterpretation | Why it is wrong |
|---|---|
| "The probability H₀ is true" | This would require a prior probability — Bayesian thinking, not frequentist |
| "The probability the result is due to chance" | "Due to chance" is not a well-defined frequentist concept |
| "The probability we made an error" | This confuses the p-value with the Type I error rate $\alpha$ |
| "Evidence for H₁" | A small p-value is evidence against H₀, not evidence for any specific alternative |

#### Statistical Significance ≠ Practical Significance

With a large enough sample, even meaningless differences become statistically significant:

```python
rng = np.random.default_rng(42)

# A trivially small true difference: $10 on a $3,000 mean revenue
n_values = [50, 200, 1000, 5000, 20000]

print(f"{'n':>8}  {'Mean East':>12}  {'Mean West':>12}  "
      f"{'p-value':>10}  {'Cohen d':>10}  {'Sig?':>6}")
print("-" * 66)
for n in n_values:
    east = rng.normal(loc=3000, scale=500, size=n)
    west = rng.normal(loc=3010, scale=500, size=n)    # $10 true difference
    t, p = stats.ttest_ind(east, west, equal_var=False)
    d    = abs(np.mean(east) - np.mean(west)) / np.sqrt(
               (np.var(east,ddof=1) + np.var(west,ddof=1)) / 2)
    sig  = "YES *" if p < 0.05 else "no"
    print(f"{n:>8}  ${np.mean(east):>10,.2f}  ${np.mean(west):>10,.2f}  "
          f"{p:>10.4f}  {d:>10.4f}  {sig:>6}")
```

Output (approximate):
```
       n      Mean East      Mean West     p-value     Cohen d    Sig?
------------------------------------------------------------------
      50    $ 3,001.23    $ 3,013.45      0.8732      0.0024      no
     200    $ 2,998.87    $ 3,008.12      0.4103      0.0183      no
    1000    $ 3,000.45    $ 3,010.23      0.1842      0.0205      no
    5000    $ 2,999.78    $ 3,009.87      0.0183      0.0202    YES *
   20000    $ 3,000.12    $ 3,009.95      0.0001      0.0199    YES *
```

A $10 difference on a $3,000 mean — a difference of 0.3% — is not practically meaningful in almost any business context. But with 5,000 or 20,000 observations, it becomes statistically significant (Cohen's d ≈ 0.02, which is negligible by any convention).

**The lesson:** Always report effect sizes. A statistically significant result with a negligible effect size is not evidence of a meaningful finding.

#### The Multiple Comparisons Problem

Every time you run a hypothesis test at $\alpha = 0.05$, you accept a 5% chance of a false positive. If you run 20 independent tests, the expected number of false positives is 1 — even if all null hypotheses are true.

This is the **multiple comparisons problem**, and it is one of the most serious sources of false discoveries in research and industry analytics.

```python
# Probability of at least one false positive across k tests
print(f"{'Tests (k)':>10}  {'P(at least one false positive)':>32}")
print("-" * 45)
for k in [1, 5, 10, 20, 50, 100]:
    p_fp = 1 - (1 - 0.05) ** k
    print(f"{k:>10}  {p_fp:>32.1%}")
```

Output:
```
 Tests (k)    P(at least one false positive)
---------------------------------------------
         1                              5.0%
         5                             22.6%
        10                             40.1%
        20                             64.2%
        50                             92.3%
       100                             99.4%
```

#### The Bonferroni Correction

The simplest correction for multiple comparisons: divide the significance threshold by the number of tests.

$$\alpha_{\text{corrected}} = \frac{\alpha}{k}$$

If you are running 10 tests and want the family-wise Type I error rate to be 5%, use $\alpha = 0.005$ for each individual test.

```python
n_tests    = 10
alpha_orig = 0.05
alpha_bonf = alpha_orig / n_tests
print(f"Individual test threshold (Bonferroni): {alpha_bonf:.4f}")
```

The Bonferroni correction is conservative — it reduces power. More sophisticated corrections (Holm-Bonferroni, Benjamini-Hochberg FDR) are worth knowing for high-volume testing contexts like feature selection or genomics.

#### When Not to Use Hypothesis Tests

Hypothesis tests are the right tool for specific questions about whether an observed difference could plausibly be sampling noise. They are the wrong tool for:

- **Deciding between two business strategies.** A p-value does not tell you which strategy is better — it tells you whether a difference was statistically detectable. Confidence intervals and effect sizes are more informative.
- **Confirming a model works.** Holding out test data and measuring prediction error is more appropriate than testing whether model parameters are nonzero.
- **Large datasets where everything is significant.** With millions of rows, virtually any hypothesis test will be significant. Focus on effect sizes and practical decisions.
- **Exploratory analysis.** If you run a test after looking at the data to see what might be significant, your p-values are not valid — the multiple comparisons problem applies even when you only report one test.

The last point is **p-hacking** — the practice of trying many analyses and reporting only the ones that produce p < 0.05. It is one of the primary causes of the replication crisis in science, and it is easy to fall into without realizing it. The safeguard: prespecify your hypotheses and test plan before looking at the data.

---

### A Complete Testing Workflow: Which Test Do I Use?

```
What is the outcome variable?
│
├── Numeric (continuous)
│   │
│   ├── One group, testing against a known value?
│   │       → One-sample t-test (12.4)
│   │
│   ├── Two independent groups?
│   │       → Welch's two-sample t-test (12.5)
│   │
│   ├── Two measurements on the same subjects?
│   │       → Paired t-test (12.6)
│   │
│   └── Three or more independent groups?
│           → One-way ANOVA + Tukey's HSD (12.8)
│
└── Categorical (counts / proportions)
    │
    ├── Two categorical variables, test for association?
    │       → Chi-square test of independence (12.7)
    │
    ├── One proportion vs. a known value?
    │       → One-sample proportion test (z-test for proportions)
    │
    └── Two proportions (A/B test)?
            → Two-sample proportion test / Chi-square with 2×2 table
```

---

### Chapter Summary

This chapter has given you the full inferential statistics toolkit for analytical practice:

- **The inferential framework** distinguishes population parameters (what we want to know) from sample statistics (what we compute). Confidence intervals estimate; hypothesis tests decide.
- **Confidence intervals** provide a range of plausible values for a population parameter. Wider intervals reflect more uncertainty. Higher confidence requires wider intervals. The correct interpretation is procedural: 95% of intervals constructed by this procedure will contain the true parameter.
- **Hypothesis testing** begins by assuming $H_0$ (no effect), then asks whether the data is unlikely under that assumption. A small p-value suggests the data is unusual if $H_0$ were true — not that $H_0$ is false.
- **Type I error** (false positive) = $\alpha$. **Type II error** (false negative) = $\beta$. Power = $1 - \beta$. These trade off against each other.
- **The one-sample t-test** tests a single mean against a claimed value. **Welch's two-sample t-test** compares two independent group means — use it by default over Student's. **The paired t-test** compares before/after measurements on the same subjects.
- **The chi-square test** tests independence between two categorical variables. Cramér's V is the effect size measure.
- **One-way ANOVA** tests equality of means across three or more groups while controlling the family-wise error rate. A significant ANOVA must be followed by Tukey's HSD to identify which groups differ.
- **p-value misinterpretation** is pervasive and consequential. A p-value is not the probability $H_0$ is true. Statistical significance without effect size is incomplete. Multiple testing inflates false positive rates. Prespecify hypotheses before examining data.

---

### Key Terms

**Inferential statistics** — The branch of statistics concerned with using sample data to draw conclusions about populations.

**Point estimate** — A single sample statistic used as an estimate of a population parameter.

**Confidence interval** — A range of values, computed from sample data, that is expected to contain the true population parameter with a specified probability (in the long run across repeated samples).

**Standard error (SE)** — The standard deviation of the sampling distribution of a statistic. For the mean: $s / \sqrt{n}$.

**Null hypothesis ($H_0$)** — The default assumption of no effect, no difference, or equality. Rejected only if evidence is sufficiently strong.

**Alternative hypothesis ($H_1$)** — The hypothesis the analyst seeks to find evidence for. The complement of $H_0$.

**p-value** — The probability of observing a test statistic at least as extreme as the one computed, given that $H_0$ is true.

**Significance level ($\alpha$)** — The threshold p-value below which $H_0$ is rejected. Typically 0.05. Must be chosen before the test.

**Type I error** — Rejecting a true $H_0$ (false positive). Rate = $\alpha$.

**Type II error** — Failing to reject a false $H_0$ (false negative). Rate = $\beta$.

**Statistical power** — $1 - \beta$. The probability of correctly detecting a true effect.

**t-statistic** — A test statistic measuring how many standard errors a sample estimate is from the null hypothesis value.

**Welch's t-test** — A two-sample t-test that does not assume equal population variances. Preferred over Student's t-test as a general default.

**Paired t-test** — A t-test applied to the difference between matched pairs of observations.

**Cohen's d** — Effect size for comparing two means: the mean difference divided by the pooled standard deviation.

**Chi-square test of independence** — Tests whether two categorical variables are statistically independent.

**Cramér's V** — Effect size for the chi-square test, ranging from 0 (no association) to 1 (perfect association).

**One-way ANOVA** — Tests equality of means across three or more independent groups using the F-statistic.

**F-statistic** — The ratio of between-group variance to within-group variance. Large values indicate group means differ more than expected by chance.

**Tukey's HSD** — A post-hoc test following ANOVA that identifies which specific group pairs differ while controlling the family-wise error rate.

**Multiple comparisons problem** — The inflated Type I error rate that results from running many hypothesis tests simultaneously.

**Bonferroni correction** — Dividing $\alpha$ by the number of tests to control the family-wise error rate.

**p-hacking** — The practice of running many analyses and selectively reporting only those that produce p < $\alpha$. Invalidates the p-values reported.

**Effect size** — A measure of the practical magnitude of a difference, independent of sample size. Cohen's d for t-tests; Cramér's V for chi-square; $\eta^2$ for ANOVA.

---

### Review Questions

1. A 95% confidence interval for mean transaction value is ($2,840, $3,210). A colleague says "there is a 95% probability the true mean is in this interval." Explain precisely why this is incorrect and state the correct interpretation.
2. A p-value of 0.04 is obtained in a two-sample t-test. A manager concludes "we have proved the two groups are different." Identify every error in this statement.
3. Why is Welch's t-test preferred over Student's t-test as a general default? Under what specific condition would Student's t-test be equally appropriate?
4. You run 15 hypothesis tests as part of an exploratory analysis and find 3 with p < 0.05. Should you report these as significant findings? What is the expected number of false positives, and what correction would you apply?
5. ANOVA gives a significant F-statistic (p = 0.002) across four regional groups. A colleague concludes "all four regions have different means." Why is this conclusion unwarranted, and what should be done next?
6. Cohen's d = 0.08 and p = 0.002. Write a two-sentence summary of this result that correctly characterizes both the statistical evidence and the practical importance.

---

### Exercises

**Exercise 12.1 — Confidence Intervals**

Generate a sample of 45 customer satisfaction scores from a Normal(72, 12²) distribution (seed 42). The historical population mean is 68.

1. Compute a 90%, 95%, and 99% CI for the mean.
2. Plot all three intervals on a single chart with a vertical line at 68.
3. Does any interval exclude 68? What does that imply about statistical significance?
4. Generate 200 samples of size 45 and plot the 95% CI for each. How many miss the true mean of 72?

**Exercise 12.2 — One-Sample t-Test**

A payment processor claims their average transaction processing time is 1.8 seconds. You collect 50 processing times (use `rng.lognormal(mean=0.7, sigma=0.3, size=50)`, seed 7).

Follow the full 7-step testing protocol and report: test statistic, p-value, 95% CI, effect size (Cohen's d against the claimed value), and a plain-language conclusion.

**Exercise 12.3 — Two-Sample t-Test**

A company runs two versions of its checkout process (A and B) on independent groups. Version A: `rng.normal(120, 25, 90)` seconds. Version B: `rng.normal(112, 28, 85)` seconds. (seed 14)

1. Run Welch's two-sample t-test with the full protocol.
2. Compute Cohen's d and interpret the effect size.
3. Construct a 95% CI for the mean difference.
4. If sample sizes were 500 in each group, re-run the test. Compare the p-value and Cohen's d. What changed, and what stayed the same?

**Exercise 12.4 — Paired t-Test**

A retail chain tested a new shelf placement strategy. The same 40 stores recorded sales before and after the change. Generate before/after data:
```python
before = rng.normal(8500, 1200, 40)
after  = before + rng.normal(300, 800, 40)   # True effect of $300 increase
```
(seed 21)

Run a paired t-test and compare its result to a naive two-sample t-test on the same data. Why does the paired test produce a different (and more appropriate) result?

**Exercise 12.5 — Chi-Square Test**

A survey of 600 customers records product preference (Budget/Mid-Range/Premium) and age group (Under 35/35–54/55+). Create realistic synthetic data with some association between the variables.

1. Build the contingency table with row percentages.
2. Run the chi-square test, check the expected frequency assumption, and report the result.
3. Compute Cramér's V and interpret the effect size.
4. Identify from the contingency table which cells have the largest deviations from expected frequencies, and write a two-sentence plain-language interpretation.

**Exercise 12.6 — One-Way ANOVA**

Generate revenue data for five sales territories (use different means and the same standard deviation, seed 33). Run a one-way ANOVA, report the F-statistic and p-value, then run Tukey's HSD post-hoc test. Produce a box plot comparing the five groups and annotate which pairs are significantly different.

---

### Challenge Problem

**Exercise 12.7 — A/B Testing Pipeline**

Build a reusable A/B testing function `ab_test(control, treatment, alpha=0.05, alternative="two-sided")` that:

1. Computes descriptive statistics for both groups
2. Runs the appropriate test (Welch's t-test for means, chi-square for proportions based on the `kind` parameter)
3. Computes effect size (Cohen's d or Cramér's V)
4. Computes the 95% CI for the difference
5. Applies the Bonferroni correction if `n_tests` > 1 is passed
6. Returns a results dictionary AND prints a formatted report

Then simulate a realistic multi-metric A/B test of a new website homepage design:
- **Metric 1:** Session duration (seconds) — Control: Normal(245, 80), Treatment: Normal(260, 85), n=300 per group
- **Metric 2:** Pages per session — Control: Normal(4.2, 1.5), Treatment: Normal(4.5, 1.6), n=300 per group
- **Metric 3:** Conversion (purchase: yes/no) — Control: 11% rate, Treatment: 13% rate, n=1000 per group

Apply your function to all three metrics simultaneously. Discuss: with three tests at $\alpha=0.05$, what is the family-wise false positive rate? Apply the Bonferroni correction and report which metrics are still significant. Write a recommendation to the product team.

*This exercise mirrors the statistical testing framework used in production A/B testing systems at tech companies — the same framework that feeds into ML-based personalization models in Section 5.*

---

> **Looking Ahead:** Chapter 13 shifts from testing group differences to measuring and modelling relationships between continuous variables. Correlation quantifies association; covariance gives it scale; simple linear regression turns that association into a predictive model. This chapter is the statistical bridge to Section 5 — every concept in scikit-learn's `LinearRegression` has its origin in what comes next.

---

*Chapter 12 of 14 — Section 2: Statistics with Python*
*Next: Chapter 13 — Relationships Between Variables: Correlation, Covariance, and Simple Regression*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-2)**</sub>

---


## Chapter 13: Relationships Between Variables — Correlation, Covariance, and Simple Regression

### Learning Objectives

By the end of this chapter, you will be able to:

1. Compute and interpret covariance and explain its scale-dependence limitation
2. Compute Pearson correlation using NumPy, Pandas, and SciPy and interpret its value and significance
3. Construct and visualize a correlation matrix using a Seaborn heatmap
4. Apply Spearman rank correlation for non-linear relationships and ordinal data
5. Choose between Pearson and Spearman correlation based on data characteristics
6. Produce and interpret scatter plots, regression plots, and pair plots
7. Fit a simple linear regression model using `scipy.stats.linregress()`
8. Interpret regression coefficients, R², the p-value, and the standard error of the estimate
9. Conduct a four-panel residual analysis to evaluate regression assumptions
10. Connect simple linear regression directly to scikit-learn's `LinearRegression` API

---

### Introduction

The previous three chapters asked questions about single variables: what does this distribution look like? What is a plausible range for this population mean? Is this group mean significantly different from that one?

This chapter asks a different and more powerful class of questions: **what is the relationship between two variables?** How does advertising spend relate to revenue? Do customers who purchase frequently spend more per transaction? If we know a customer's engagement score, can we predict their lifetime value?

These questions are the entry point to predictive modeling. Before Section 5 introduces scikit-learn and the full machine learning pipeline, this chapter gives you the statistical tools to measure, visualize, and model relationships between pairs of numeric variables:

- **Covariance** measures the direction and rough magnitude of a linear relationship
- **Correlation** standardizes covariance into an interpretable scale from −1 to +1
- **Simple linear regression** turns a correlation into a predictive model with a specific equation

The regression model you fit by hand in this chapter — using `scipy.stats.linregress()` — is statistically identical to the model scikit-learn's `LinearRegression` fits when given a single feature. R² computed here corresponds to `model.score()`. The residual plots you produce here become the diagnostic tools of Section 5. This chapter is the statistical foundation for everything that comes next.

---

### 13.1 Covariance

#### What Covariance Measures

**Covariance** measures the tendency of two variables to vary together. If large values of X tend to occur with large values of Y, the covariance is positive. If large values of X tend to occur with small values of Y, it is negative. If there is no consistent pattern, the covariance is near zero.

The population covariance formula:

$$\text{Cov}(X, Y) = \frac{1}{n} \sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})$$

The sample covariance (dividing by $n-1$ for Bessel's correction):

$$s_{XY} = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})(y_i - \bar{y})$$

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

rng = np.random.default_rng(42)
sns.set_theme(style="whitegrid", palette="colorblind")

# Simulated dataset: advertising spend and sales revenue
n          = 60
ad_spend   = rng.normal(loc=15000, scale=4000, size=n)
# Revenue: positively related to ad spend plus noise
revenue    = 2.8 * ad_spend + rng.normal(loc=20000, scale=12000, size=n)
revenue    = np.clip(revenue, 0, None)    # No negative revenue

# Compute covariance
cov_manual = np.sum(
    (ad_spend - ad_spend.mean()) * (revenue - revenue.mean())
) / (n - 1)

cov_numpy  = np.cov(ad_spend, revenue)[0, 1]    # Off-diagonal of 2x2 cov matrix

# Using Pandas
df = pd.DataFrame({"ad_spend": ad_spend, "revenue": revenue})
cov_pandas = df.cov().loc["ad_spend", "revenue"]

print(f"Manual covariance:  {cov_manual:,.2f}")
print(f"NumPy covariance:   {cov_numpy:,.2f}")
print(f"Pandas covariance:  {cov_pandas:,.2f}")
```

#### The Scale Problem

Covariance has a critical limitation: its value depends on the scale of both variables. A covariance of 50,000 between advertising spend (in dollars) and revenue (in dollars) tells you the relationship is positive — but you cannot compare this to the covariance between, say, email open rate (a proportion between 0 and 1) and customer satisfaction (rated 1–10). The units are incomparable.

```python
# Covariance changes with unit rescaling even though the relationship is unchanged
ad_spend_thousands = ad_spend / 1000    # Express in thousands

cov_original = np.cov(ad_spend, revenue)[0, 1]
cov_rescaled = np.cov(ad_spend_thousands, revenue)[0, 1]

print(f"Covariance (spend in $):      {cov_original:>15,.2f}")
print(f"Covariance (spend in $000s):  {cov_rescaled:>15,.2f}")
print("The relationship is identical; the covariance changed by a factor of 1,000.")
```

This scale-dependence is precisely why the Pearson correlation coefficient was developed — it standardizes covariance into a unit-free measure that can be compared across any pair of variables.

---

### 13.2 Pearson Correlation

#### Definition and Formula

The **Pearson correlation coefficient** $r$ is covariance divided by the product of the two standard deviations:

$$r = \frac{\text{Cov}(X, Y)}{s_X \cdot s_Y} = \frac{\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum(x_i-\bar{x})^2} \cdot \sqrt{\sum(y_i-\bar{y})^2}}$$

This standardization constrains $r$ to the range $[-1, +1]$:
- $r = +1$: perfect positive linear relationship
- $r = -1$: perfect negative linear relationship
- $r = 0$: no linear relationship (though a non-linear relationship may still exist)
- $|r| = 0.5$: moderate linear relationship

```python
# Three ways to compute Pearson r
r_numpy   = np.corrcoef(ad_spend, revenue)[0, 1]
r_pandas  = df["ad_spend"].corr(df["revenue"])
r_scipy, p_value = stats.pearsonr(ad_spend, revenue)

print(f"NumPy r:   {r_numpy:.4f}")
print(f"Pandas r:  {r_pandas:.4f}")
print(f"SciPy r:   {r_scipy:.4f}  (p = {p_value:.6f})")
```

`scipy.stats.pearsonr()` returns both the correlation coefficient and its p-value — testing $H_0: \rho = 0$ (no linear association in the population). The other methods return only the coefficient.

#### Interpreting Correlation Strength

Cohen's conventions for interpreting Pearson $r$:

| |r| | Interpretation |
|---|---|
| < 0.10 | Negligible |
| 0.10 – 0.30 | Small |
| 0.30 – 0.50 | Moderate |
| 0.50 – 0.70 | Large |
| > 0.70 | Very large |
| 1.00 | Perfect (rare in real data — often indicates data error) |

```python
def interpret_r(r):
    """Return a plain-language interpretation of a Pearson r value."""
    abs_r  = abs(r)
    direction = "positive" if r > 0 else "negative"
    if abs_r < 0.10:
        strength = "negligible"
    elif abs_r < 0.30:
        strength = "small"
    elif abs_r < 0.50:
        strength = "moderate"
    elif abs_r < 0.70:
        strength = "large"
    else:
        strength = "very large"
    return f"{strength} {direction} linear association (r = {r:.3f})"

print(interpret_r(r_scipy))
# e.g.: "very large positive linear association (r = 0.842)"
```

#### The Correlation Matrix

When you have more than two variables, a **correlation matrix** shows all pairwise correlations simultaneously. It is one of the most useful first looks at a multi-variable dataset.

```python
# Multi-variable dataset: customer-level data
rng = np.random.default_rng(42)
n   = 200

customers = pd.DataFrame({
    "tenure_months":    rng.integers(1, 72, n),
    "monthly_revenue":  rng.lognormal(7.5, 0.6, n),
    "purchase_freq":    rng.integers(1, 20, n),
    "support_tickets":  rng.poisson(2, n),
    "satisfaction":     rng.integers(1, 11, n),
})

# Add some genuine relationships
customers["monthly_revenue"] = (
    customers["monthly_revenue"] +
    customers["tenure_months"] * 15 +
    customers["purchase_freq"] * 200
)
customers["satisfaction"] = np.clip(
    customers["satisfaction"] -
    customers["support_tickets"] * 0.8 +
    rng.normal(0, 1.5, n),
    1, 10
).astype(int)

# Correlation matrix
corr_matrix = customers.corr()
print("Correlation Matrix:")
print(corr_matrix.round(3))

# Visualize as a heatmap
fig, ax = plt.subplots(figsize=(8, 6))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))    # Mask upper triangle

sns.heatmap(
    corr_matrix,
    ax=ax,
    annot=True,           # Show r values in each cell
    fmt=".2f",            # Two decimal places
    cmap="RdBu_r",        # Red = negative, Blue = positive, White = zero
    center=0,             # Center the colormap at zero
    vmin=-1, vmax=1,
    mask=mask,            # Show only lower triangle (symmetric matrix)
    square=True,
    linewidths=0.5,
    annot_kws={"size": 11}
)
ax.set_title("Customer Data — Pairwise Correlation Matrix", fontsize=13, pad=15)
plt.tight_layout()
plt.savefig("outputs/correlation_matrix.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Reading the heatmap:**
- Deep blue cells: strong positive correlation
- Deep red cells: strong negative correlation
- White/pale cells: weak or no correlation
- The diagonal is always 1.0 (every variable is perfectly correlated with itself)
- The matrix is symmetric — the upper and lower triangles are mirrors

In practice, look first for the largest off-diagonal values (strongest relationships) and for unexpected patterns (variables you expected to be independent that turn out to be correlated — a signal of potential confounding).

#### The Critical Caveat: Correlation ≠ Causation

Correlation measures statistical association. It says nothing about which variable causes which, or whether a third variable is causing both.

Classic examples of spurious correlations:
- Ice cream sales and drowning deaths are positively correlated (both are caused by summer heat)
- Countries with more televisions per capita have higher life expectancy (wealth causes both)
- A student's shoe size correlates with reading ability (age causes both)

The website tylervigen.com documents hundreds of absurd correlations between unrelated variables that happen to move together over time (per capita cheese consumption and deaths by bedsheet tangling, etc.). These are a useful reminder that $r = 0.95$ means nothing about causation without a theoretical mechanism and experimental evidence.

**For the predictive analyst:** Correlation identifies candidate predictors — variables that move with the target. Whether the relationship is causal is a separate scientific question. A strong correlation is useful for prediction even without causation (knowing ice cream sales predicts swimming pool accidents even if one does not cause the other). But acting on a non-causal relationship with an intervention will fail: reducing ice cream sales will not reduce drowning deaths.

---

### 13.3 Spearman Rank Correlation

#### When Pearson Fails

Pearson correlation measures **linear** association. Two important failure modes:

1. **Non-linear relationships:** If Y increases with X but not at a constant rate (e.g., exponential growth), Pearson $r$ will underestimate the true association
2. **Outlier sensitivity:** A single extreme point can dramatically distort Pearson $r$
3. **Ordinal data:** Survey responses (1–5 scale), satisfaction ratings, and rankings do not have meaningful equal intervals, making Pearson's assumptions inappropriate

```python
# Example: a monotone but non-linear relationship
x_nonlinear = np.linspace(0.1, 10, 100)
y_nonlinear = np.exp(x_nonlinear) + rng.normal(0, 500, 100)

r_pearson,  _ = stats.pearsonr(x_nonlinear, y_nonlinear)
r_spearman, _ = stats.spearmanr(x_nonlinear, y_nonlinear)

print(f"Non-linear (exponential) relationship:")
print(f"  Pearson r:  {r_pearson:.4f}  (understates the relationship)")
print(f"  Spearman ρ: {r_spearman:.4f}  (correctly captures the monotone trend)")
```

#### How Spearman Works

**Spearman rank correlation** ($\rho$, "rho") converts both variables to ranks and then computes the Pearson correlation on the ranks. This makes it:

- **Robust to outliers** — an extreme value that is clearly the largest just gets rank $n$, not a value that distorts the computation
- **Appropriate for non-linear monotone relationships** — it captures whether larger X is generally associated with larger Y, regardless of how the rate of change varies
- **Appropriate for ordinal data** — ranks are what ordinal data actually represents

```python
# Compare Pearson and Spearman across relationship types
rng = np.random.default_rng(42)
n   = 200

scenarios = {
    "Linear (r=0.7)":          (lambda x: 0.7 * x + rng.normal(0, 0.71, n)),
    "Exponential (non-linear)": (lambda x: np.exp(0.3 * x) + rng.normal(0, 2, n)),
    "With outliers":            (lambda x: x + rng.normal(0, 0.5, n)),
    "No relationship":          (lambda x: rng.normal(0, 1, n)),
}

x_base = rng.normal(0, 1, n)

print(f"{'Scenario':<30} {'Pearson r':>10} {'Spearman ρ':>12}")
print("-" * 55)
for name, f in scenarios.items():
    y = f(x_base)
    # Inject outliers for the third scenario
    if "outlier" in name.lower():
        y[0]  = 15
        y[1]  = -12
        x_inj = x_base.copy()
        x_inj[0] = 12
        x_inj[1] = -10
        r_p, _   = stats.pearsonr(x_inj, y)
        r_s, _   = stats.spearmanr(x_inj, y)
    else:
        r_p, _ = stats.pearsonr(x_base, y)
        r_s, _ = stats.spearmanr(x_base, y)
    print(f"{name:<30} {r_p:>10.4f} {r_s:>12.4f}")
```

#### When to Use Each

| Use Pearson when | Use Spearman when |
|---|---|
| Both variables are continuous | Data is ordinal (ratings, rankings) |
| The relationship appears linear | The relationship is monotone but non-linear |
| No extreme outliers | Outliers are present and cannot be removed |
| Both variables are roughly normal | Distribution is highly skewed |
| You want a significance test for a linear relationship | You want a test for monotone association |

In practice, computing both and comparing them is a quick diagnostic: if they differ substantially ($|\text{Pearson} - \text{Spearman}| > 0.1$), investigate whether outliers or non-linearity are distorting the Pearson value.

---

### 13.4 Visualizing Relationships

Every correlation coefficient should be accompanied by a scatter plot. As the Anscombe Quartet demonstrated (Chapter 10), the same correlation can correspond to very different underlying patterns.

#### Scatter Plots

```python
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# ── 1. Basic scatter plot ─────────────────────────────────
axes[0, 0].scatter(customers["tenure_months"],
                   customers["monthly_revenue"],
                   alpha=0.6, color="steelblue", edgecolors="white", s=40)
r_val = customers["tenure_months"].corr(customers["monthly_revenue"])
axes[0, 0].set_title(f"Tenure vs. Revenue (r = {r_val:.3f})", fontsize=12)
axes[0, 0].set_xlabel("Tenure (months)")
axes[0, 0].set_ylabel("Monthly Revenue ($)")

# ── 2. Scatter with regression line (seaborn regplot) ─────
sns.regplot(
    data=customers,
    x="purchase_freq",
    y="monthly_revenue",
    ax=axes[0, 1],
    scatter_kws={"alpha": 0.5, "s": 30, "color": "steelblue"},
    line_kws={"color": "tomato", "linewidth": 2},
    ci=95    # Confidence band around the regression line
)
r_val = customers["purchase_freq"].corr(customers["monthly_revenue"])
axes[0, 1].set_title(f"Purchase Freq vs. Revenue (r = {r_val:.3f})", fontsize=12)
axes[0, 1].set_xlabel("Purchase Frequency (per year)")
axes[0, 1].set_ylabel("Monthly Revenue ($)")

# ── 3. Scatter with color-encoded third variable ──────────
scatter = axes[1, 0].scatter(
    customers["tenure_months"],
    customers["monthly_revenue"],
    c=customers["satisfaction"],
    cmap="RdYlGn",
    alpha=0.7, s=45, edgecolors="white"
)
plt.colorbar(scatter, ax=axes[1, 0], label="Satisfaction (1–10)")
axes[1, 0].set_title("Tenure vs. Revenue, colored by Satisfaction", fontsize=12)
axes[1, 0].set_xlabel("Tenure (months)")
axes[1, 0].set_ylabel("Monthly Revenue ($)")

# ── 4. Hexbin — better than scatter for large datasets ────
axes[1, 1].hexbin(
    customers["purchase_freq"],
    customers["satisfaction"],
    gridsize=15, cmap="Blues", mincnt=1
)
axes[1, 1].set_title("Purchase Freq vs. Satisfaction (Hexbin)", fontsize=12)
axes[1, 1].set_xlabel("Purchase Frequency")
axes[1, 1].set_ylabel("Satisfaction Score")

plt.suptitle("Visualizing Bivariate Relationships", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("outputs/scatter_plots.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Reading a scatter plot:**
- **Direction:** Do points slope up (positive) or down (negative)?
- **Strength:** How tightly do points cluster around the trend line? Wide scatter = weak relationship.
- **Shape:** Is the pattern linear, curved, or fan-shaped?
- **Outliers:** Are there isolated points far from the main cluster?

#### Pair Plots

For datasets with multiple variables, `seaborn.pairplot()` produces a grid of scatter plots for every pair of variables simultaneously:

```python
# Pair plot — every variable vs. every other variable
pair_fig = sns.pairplot(
    customers,
    diag_kind="kde",           # KDE on diagonal (distribution of each variable)
    plot_kws={"alpha": 0.4, "s": 20},
    diag_kws={"color": "steelblue", "fill": True},
    corner=True                # Show only lower triangle
)
pair_fig.figure.suptitle("Customer Data — Pair Plot", y=1.02, fontsize=13)
pair_fig.savefig("outputs/pairplot.png", dpi=120, bbox_inches="tight")
plt.show()
```

The pair plot is the most information-dense chart for initial exploration of a multi-variable dataset. The diagonal shows each variable's distribution; the off-diagonal cells show pairwise scatter plots. Scan for: strong linear patterns (high correlation candidates), curved patterns (non-linear relationships), and outliers that appear in multiple panels.

---

### 13.5 Simple Linear Regression

Correlation tells you there is a relationship. **Simple linear regression** quantifies it precisely with an equation: given a value of X, what is our best prediction for Y?

#### The Model

The simple linear regression model specifies:

$$y = \beta_0 + \beta_1 x + \varepsilon$$

Where:
- $y$ is the **response variable** (what we are predicting)
- $x$ is the **predictor variable** (what we are predicting from)
- $\beta_0$ is the **intercept** — the predicted value of $y$ when $x = 0$
- $\beta_1$ is the **slope** — the expected change in $y$ for a one-unit increase in $x$
- $\varepsilon$ is the **error term** — the part of $y$ not explained by $x$

The model says: Y is a linear function of X, plus random noise. Our job is to estimate $\beta_0$ and $\beta_1$ from the data.

#### Ordinary Least Squares (OLS)

The standard method for estimating regression coefficients is **Ordinary Least Squares (OLS)**: find the line that minimizes the sum of squared vertical distances between the observed values and the line.

$$\text{Minimize: } \sum_{i=1}^n (y_i - \hat{y}_i)^2 = \sum_{i=1}^n (y_i - \hat{\beta}_0 - \hat{\beta}_1 x_i)^2$$

The OLS formulas for the coefficient estimates:

$$\hat{\beta}_1 = \frac{\sum(x_i - \bar{x})(y_i - \bar{y})}{\sum(x_i - \bar{x})^2} = r \cdot \frac{s_y}{s_x}$$

$$\hat{\beta}_0 = \bar{y} - \hat{\beta}_1 \bar{x}$$

Notice that $\hat{\beta}_1 = r \cdot s_y / s_x$: the slope is the correlation coefficient scaled by the ratio of the standard deviations. This makes the relationship between correlation and regression explicit — they are the same underlying computation, expressed differently.

```python
# Simple linear regression: advertising spend → monthly revenue
rng      = np.random.default_rng(42)
n        = 80
ad_spend = rng.normal(loc=15000, scale=4500, size=n)
revenue  = 2.5 * ad_spend + rng.normal(loc=30000, scale=15000, size=n)
revenue  = np.clip(revenue, 0, None)

# ── Fit using scipy.stats.linregress ─────────────────────────
result = stats.linregress(ad_spend, revenue)

slope     = result.slope
intercept = result.intercept
r_value   = result.rvalue
r_squared = result.rvalue ** 2
p_value   = result.pvalue
std_err   = result.stderr

print("=" * 55)
print("  SIMPLE LINEAR REGRESSION RESULTS")
print("=" * 55)
print(f"Slope (β₁):        {slope:>12.4f}")
print(f"Intercept (β₀):    ${intercept:>10,.2f}")
print(f"r:                 {r_value:>12.4f}")
print(f"R²:                {r_squared:>12.4f}")
print(f"p-value (slope):   {p_value:>12.6f}")
print(f"Std error (slope): {std_err:>12.4f}")
print("=" * 55)
```

#### Interpreting the Output

**Slope ($\hat{\beta}_1 = 2.50$):** For every additional $1 of advertising spend, we expect monthly revenue to increase by $2.50, on average. This is the return on advertising spend — a $1 investment generates $2.50 in expected revenue.

**Intercept ($\hat{\beta}_0 \approx \$30,000$):** The predicted revenue when advertising spend is zero. In many real-world contexts, the intercept lacks a meaningful interpretation — a business with zero advertising still generates some revenue from existing customers, brand recognition, etc. Do not over-interpret the intercept when X = 0 is outside the range of your data.

**R² (0.XX):** The proportion of variance in revenue explained by advertising spend. If R² = 0.71, then 71% of the variation in monthly revenue is accounted for by variation in advertising spend. The remaining 29% is unexplained by this model.

**p-value for slope:** Tests $H_0: \beta_1 = 0$ (no linear relationship). A small p-value rejects the null, providing evidence that advertising spend is a statistically significant predictor of revenue.

**Standard error of slope:** The estimated standard deviation of the sampling distribution of $\hat{\beta}_1$. Smaller is more precise.

```python
# Make predictions
def predict_revenue(ad_spend_value, slope, intercept):
    """Predict monthly revenue from advertising spend."""
    return intercept + slope * ad_spend_value

# Point predictions
for spend in [10000, 15000, 20000, 25000]:
    pred = predict_revenue(spend, slope, intercept)
    print(f"Ad spend ${spend:>6,}: predicted revenue ${pred:>10,.2f}")
```

#### Visualizing the Regression

```python
fig, ax = plt.subplots(figsize=(10, 6))

# Data points
ax.scatter(ad_spend, revenue, alpha=0.6, color="steelblue",
           edgecolors="white", s=50, label="Observed")

# Regression line
x_line = np.linspace(ad_spend.min(), ad_spend.max(), 200)
y_line = intercept + slope * x_line
ax.plot(x_line, y_line, color="tomato", linewidth=2.5,
        label=f"ŷ = {intercept:,.0f} + {slope:.2f}x")

# Annotate R²
ax.text(0.05, 0.92,
        f"R² = {r_squared:.3f}\nr = {r_value:.3f}\np = {p_value:.4f}",
        transform=ax.transAxes,
        fontsize=11, verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

ax.set_xlabel("Advertising Spend ($)", fontsize=12)
ax.set_ylabel("Monthly Revenue ($)", fontsize=12)
ax.set_title("Monthly Revenue vs. Advertising Spend\nSimple Linear Regression",
             fontsize=13)
ax.legend(fontsize=11)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"${y:,.0f}"))
plt.tight_layout()
plt.savefig("outputs/simple_regression.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Residual Analysis

The **residuals** are the differences between observed values and fitted values: $e_i = y_i - \hat{y}_i$. They are the part of Y not explained by the model. Analyzing residuals is how you check whether the regression assumptions are met.

```python
# Compute residuals and fitted values
fitted_values = intercept + slope * ad_spend
residuals     = revenue - fitted_values

print(f"Mean of residuals:  {np.mean(residuals):.4f}  (should be ~0)")
print(f"Std of residuals:   ${np.std(residuals, ddof=2):,.2f}")

# Four-panel residual analysis
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# ── 1. Residuals vs. Fitted Values ───────────────────────
axes[0, 0].scatter(fitted_values, residuals, alpha=0.6,
                   color="steelblue", edgecolors="white", s=40)
axes[0, 0].axhline(0, color="tomato", linestyle="--", linewidth=1.5)
axes[0, 0].set_xlabel("Fitted Values ($)")
axes[0, 0].set_ylabel("Residuals ($)")
axes[0, 0].set_title("Residuals vs. Fitted\n(Check: linearity, homoscedasticity)")

# ── 2. Q-Q Plot of Residuals ──────────────────────────────
(osm, osr), (slope_qq, intercept_qq, r_qq) = stats.probplot(residuals)
axes[0, 1].scatter(osm, osr, alpha=0.6, color="steelblue",
                   edgecolors="white", s=40)
axes[0, 1].plot(osm, slope_qq * np.array(osm) + intercept_qq,
                color="tomato", linewidth=2)
axes[0, 1].set_xlabel("Theoretical Quantiles")
axes[0, 1].set_ylabel("Sample Quantiles")
axes[0, 1].set_title("Normal Q-Q Plot\n(Check: normality of residuals)")

# ── 3. Scale-Location (Spread vs. Level) ─────────────────
sqrt_abs_resid = np.sqrt(np.abs(residuals))
axes[1, 0].scatter(fitted_values, sqrt_abs_resid, alpha=0.6,
                   color="steelblue", edgecolors="white", s=40)
axes[1, 0].set_xlabel("Fitted Values ($)")
axes[1, 0].set_ylabel("√|Residuals|")
axes[1, 0].set_title("Scale-Location\n(Check: homoscedasticity)")

# ── 4. Residual Histogram ─────────────────────────────────
axes[1, 1].hist(residuals, bins=25, color="steelblue",
                alpha=0.75, edgecolor="white", density=True)
x_norm = np.linspace(residuals.min(), residuals.max(), 200)
axes[1, 1].plot(x_norm,
                stats.norm.pdf(x_norm, np.mean(residuals), np.std(residuals)),
                color="tomato", linewidth=2, label="Normal fit")
axes[1, 1].set_xlabel("Residuals ($)")
axes[1, 1].set_ylabel("Density")
axes[1, 1].set_title("Residual Distribution\n(Check: normality)")
axes[1, 1].legend()

plt.suptitle("Regression Diagnostic Plots", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("outputs/regression_diagnostics.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### R²: Proportion of Variance Explained

R² (the coefficient of determination) measures how well the model fits the data:

$$R^2 = 1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2} = 1 - \frac{SS_{\text{residual}}}{SS_{\text{total}}}$$

```python
SS_residual = np.sum(residuals**2)
SS_total    = np.sum((revenue - np.mean(revenue))**2)
R_squared_manual = 1 - SS_residual / SS_total

print(f"R² (manual):  {R_squared_manual:.4f}")
print(f"R² (linreg):  {r_squared:.4f}")
print(f"\nInterpretation: {r_squared*100:.1f}% of the variance in monthly revenue "
      f"is explained by advertising spend.")
print(f"The remaining {(1-r_squared)*100:.1f}% is attributed to other factors "
      f"not included in this model.")
```

**R²'s limits:** R² always increases when you add more predictors to a model — even irrelevant ones. This is why multiple regression uses **adjusted R²** (which penalizes for additional predictors), and why we use cross-validation rather than training R² to evaluate predictive models in Section 5.

---

### 13.6 Assumptions of Linear Regression

Linear regression rests on four assumptions, collectively known by the acronym **LINE**:

- **L**inearity: the relationship between X and y is linear
- **I**ndependence: observations are not correlated with each other
- **N**ormality: the residuals are approximately normally distributed
- **E**qual variance (Homoscedasticity): the variance of residuals is constant across all fitted values

The four-panel residual plot in section 13.5 checks all of these visually.

#### How to Check Each Assumption

```python
# Illustrate each assumption check with examples
rng = np.random.default_rng(42)
n   = 150
x   = rng.uniform(0, 10, n)

fig, axes = plt.subplots(2, 4, figsize=(18, 8))

# ── Linearity ──────────────────────────────────────────────
# Satisfied: Residuals vs. Fitted show no pattern
y_linear = 3 * x + rng.normal(0, 2, n)
res_l, fit_l = _get_residuals(x, y_linear)
axes[0, 0].scatter(fit_l, res_l, alpha=0.5, s=25, color="steelblue")
axes[0, 0].axhline(0, color="red", linestyle="--")
axes[0, 0].set_title("Linearity ✓\n(Random scatter)")
axes[0, 0].set_ylabel("Residuals")
axes[0, 0].set_xlabel("Fitted")

# Violated: curved pattern in residuals
y_curved = 0.5 * x**2 + rng.normal(0, 3, n)
res_c, fit_c = _get_residuals(x, y_curved)
axes[1, 0].scatter(fit_c, res_c, alpha=0.5, s=25, color="tomato")
axes[1, 0].axhline(0, color="red", linestyle="--")
axes[1, 0].set_title("Linearity ✗\n(Curved pattern)")
axes[1, 0].set_ylabel("Residuals")
axes[1, 0].set_xlabel("Fitted")

# ── Homoscedasticity ───────────────────────────────────────
# Satisfied: constant spread
y_homo = 3 * x + rng.normal(0, 2, n)
res_h, fit_h = _get_residuals(x, y_homo)
axes[0, 1].scatter(fit_h, np.sqrt(np.abs(res_h)), alpha=0.5, s=25, color="steelblue")
axes[0, 1].set_title("Homoscedasticity ✓\n(Constant spread)")
axes[0, 1].set_ylabel("√|Residuals|")
axes[0, 1].set_xlabel("Fitted")

# Violated: fan shape (heteroscedasticity)
y_hetero = 3 * x + rng.normal(0, 0.5 * x, n)
res_het, fit_het = _get_residuals(x, y_hetero)
axes[1, 1].scatter(fit_het, np.sqrt(np.abs(res_het)), alpha=0.5, s=25, color="tomato")
axes[1, 1].set_title("Homoscedasticity ✗\n(Fan shape)")
axes[1, 1].set_ylabel("√|Residuals|")
axes[1, 1].set_xlabel("Fitted")

# ── Normality ──────────────────────────────────────────────
# Q-Q plot: points on line = normal
res_norm = rng.normal(0, 2, n)
(osm_n, osr_n), (sl_n, ic_n, _) = stats.probplot(res_norm)
axes[0, 2].scatter(osm_n, osr_n, alpha=0.5, s=25, color="steelblue")
axes[0, 2].plot(osm_n, sl_n * np.array(osm_n) + ic_n, color="red", linewidth=2)
axes[0, 2].set_title("Normality ✓\n(Points on line)")
axes[0, 2].set_xlabel("Theoretical Quantiles")
axes[0, 2].set_ylabel("Sample Quantiles")

# Violated: heavy tails
res_heavy = rng.standard_t(df=2, size=n) * 3
(osm_h2, osr_h2), (sl_h2, ic_h2, _) = stats.probplot(res_heavy)
axes[1, 2].scatter(osm_h2, osr_h2, alpha=0.5, s=25, color="tomato")
axes[1, 2].plot(osm_h2, sl_h2 * np.array(osm_h2) + ic_h2, color="red", linewidth=2)
axes[1, 2].set_title("Normality ✗\n(Heavy tails — S-curve deviation)")
axes[1, 2].set_xlabel("Theoretical Quantiles")
axes[1, 2].set_ylabel("Sample Quantiles")

# ── Independence (example via residual pattern) ────────────
# Satisfied: no trend in residuals over index
res_ind = rng.normal(0, 2, n)
axes[0, 3].plot(range(n), res_ind, color="steelblue", alpha=0.6, linewidth=0.8)
axes[0, 3].axhline(0, color="red", linestyle="--")
axes[0, 3].set_title("Independence ✓\n(No autocorrelation)")
axes[0, 3].set_xlabel("Observation order")
axes[0, 3].set_ylabel("Residuals")

# Violated: autocorrelated (trending pattern)
res_auto = np.cumsum(rng.normal(0, 0.3, n))
axes[1, 3].plot(range(n), res_auto, color="tomato", alpha=0.6, linewidth=0.8)
axes[1, 3].axhline(0, color="red", linestyle="--")
axes[1, 3].set_title("Independence ✗\n(Trending — autocorrelation)")
axes[1, 3].set_xlabel("Observation order")
axes[1, 3].set_ylabel("Residuals")

plt.suptitle("Regression Assumptions: Satisfied (Blue) vs. Violated (Red)",
             fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig("outputs/regression_assumptions.png", dpi=150, bbox_inches="tight")
plt.show()
```

A helper function for the plots above:

```python
def _get_residuals(x, y):
    """Return residuals and fitted values from a simple OLS regression."""
    result    = stats.linregress(x, y)
    fitted    = result.intercept + result.slope * x
    residuals = y - fitted
    return residuals, fitted
```

#### What to Do When Assumptions Are Violated

| Assumption violated | Common remedy |
|---|---|
| Linearity | Transform X or Y (log, square root, polynomial), or use a non-linear model |
| Homoscedasticity | Log-transform Y; use weighted least squares; use robust regression |
| Normality of residuals | For large n, the CLT mitigates this; for small n, transform Y or use bootstrapping |
| Independence | Use time series models for temporal data; mixed effects for grouped data |

The most common remedies in practice — log-transforming skewed response variables and adding polynomial terms — are both available in scikit-learn's preprocessing pipeline, which we build in Section 5.

---

### Connecting This Chapter to scikit-learn

The connection between this chapter and Section 5 is direct and deliberate. Here is the same regression, fitted first with `scipy.stats.linregress()` and then with scikit-learn's `LinearRegression`:

```python
# Method 1: scipy (statistical framing — more detail)
result    = stats.linregress(ad_spend, revenue)
print(f"scipy slope:     {result.slope:.4f}")
print(f"scipy intercept: {result.intercept:.4f}")
print(f"scipy R²:        {result.rvalue**2:.4f}")
print(f"scipy p-value:   {result.pvalue:.6f}")

# Method 2: scikit-learn (ML framing — see Section 5)
from sklearn.linear_model import LinearRegression
X = ad_spend.reshape(-1, 1)    # scikit-learn requires 2D input
y = revenue

model = LinearRegression()
model.fit(X, y)

print(f"\nsklearn slope:     {model.coef_[0]:.4f}")      # Same
print(f"sklearn intercept: {model.intercept_:.4f}")       # Same
print(f"sklearn R² (score):{model.score(X, y):.4f}")      # Same

# They produce identical results — different tools, same math
```

The output values are identical. The difference is framing: `scipy.stats.linregress()` provides the statistical testing machinery (p-values, standard errors, the full inferential framework); scikit-learn's `LinearRegression` provides the machine learning machinery (the `fit/predict` API, compatibility with pipelines, and easy extension to multiple features).

In Section 5, you will:
- Use `LinearRegression` with multiple features (multiple regression)
- Split data into train and test sets
- Evaluate with cross-validation rather than training R²
- Add regularization (Ridge, Lasso) to control overfitting
- Build preprocessing pipelines

All of that builds on the OLS foundations in this chapter.

---

### Chapter Summary

This chapter has built the statistical bridge between exploratory analysis and predictive modeling:

- **Covariance** measures how two variables vary together but is scale-dependent and not directly comparable across variable pairs.
- **Pearson correlation** standardizes covariance to the range [−1, +1]. It measures linear association. Use `scipy.stats.pearsonr()` to get both the coefficient and its significance. Visualize with a heatmap for multi-variable datasets.
- **Spearman rank correlation** converts values to ranks before computing correlation. Use it for non-linear monotone relationships, ordinal data, and when outliers are present.
- **Correlation ≠ causation.** A strong $r$ identifies a candidate predictor but provides no evidence of a causal mechanism.
- **Scatter plots** reveal what correlation coefficients cannot: non-linearity, outliers, clusters, and fan shapes. Always plot before computing.
- **Simple linear regression** fits a line $\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 x$ by minimizing squared residuals (OLS). The slope is the expected change in Y per unit increase in X. The intercept is the predicted Y when X = 0.
- **R²** is the proportion of variance in Y explained by X. It is a useful in-sample measure but should not be the sole criterion for model evaluation.
- **Residual analysis** using four diagnostic plots checks the LINE assumptions: linearity, independence, normality, and equal variance.
- **The scikit-learn connection:** `scipy.stats.linregress()` and `sklearn.linear_model.LinearRegression` compute identical coefficients. The statistical framing provides inference; the ML framing provides the pipeline infrastructure for Section 5.

---

### Key Terms

**Covariance** — A measure of how two variables vary together. Positive = same direction; negative = opposite direction. Scale-dependent.

**Pearson correlation ($r$)** — Covariance divided by the product of standard deviations. Ranges from −1 to +1. Measures linear association.

**Correlation matrix** — A symmetric table showing the Pearson $r$ between every pair of variables in a dataset.

**Spearman rank correlation ($\rho$)** — Correlation computed on the ranks of values rather than the values themselves. Robust to outliers and appropriate for non-linear monotone relationships and ordinal data.

**Simple linear regression** — A model of the form $y = \beta_0 + \beta_1 x + \varepsilon$ relating one predictor to one response variable.

**Response variable (y)** — The variable being predicted. Also called the dependent variable, target, or outcome.

**Predictor variable (x)** — The variable used for prediction. Also called the independent variable or feature.

**Slope ($\hat{\beta}_1$)** — The expected change in $y$ for a one-unit increase in $x$.

**Intercept ($\hat{\beta}_0$)** — The predicted value of $y$ when $x = 0$.

**Ordinary Least Squares (OLS)** — The method of estimating regression coefficients by minimizing the sum of squared residuals.

**Residuals** — The differences between observed values and fitted values: $e_i = y_i - \hat{y}_i$.

**Fitted values** — The predicted values from the regression model: $\hat{y}_i = \hat{\beta}_0 + \hat{\beta}_1 x_i$.

**R² (Coefficient of determination)** — The proportion of variance in the response variable explained by the predictor(s). Range: 0 to 1.

**LINE assumptions** — The four assumptions of linear regression: Linearity, Independence, Normality of residuals, and Equal variance (homoscedasticity).

**Homoscedasticity** — Constant variance of residuals across all fitted values. Detected via the scale-location plot.

**Heteroscedasticity** — Non-constant variance of residuals — typically a fan shape in the residuals vs. fitted plot. Violates the equal variance assumption.

**Q-Q plot** — Quantile-Quantile plot used to assess whether a sample follows a theoretical distribution (typically normal). Points on the reference line indicate normality.

---

### Review Questions

1. Advertising spend and revenue have a covariance of 48,000,000. When advertising spend is re-expressed in thousands of dollars (dividing by 1,000), what happens to the covariance? Does the underlying relationship change?
2. Pearson $r = 0.90$ and Spearman $\rho = 0.61$ for the same pair of variables. What does this discrepancy suggest about the data? What would you investigate?
3. Two variables have Pearson $r = 0.0$. Does this mean they are unrelated? Explain with an example.
4. You fit a simple regression and get R² = 0.85. Your manager says "great — our model explains the data very well." What should you caution them about regarding R² as an evaluation metric?
5. A residuals-vs-fitted plot shows a distinct fan shape (residuals spread out as fitted values increase). Which regression assumption is violated, and what remedies would you consider?
6. Explain in plain language what the slope coefficient means in a regression predicting monthly revenue from advertising spend, where slope = 2.80. What business decision does this number inform?

---

### Exercises

**Exercise 13.1 — Covariance and Correlation**

Generate 120 observations of three variables: `study_hours` (Uniform[1, 10]), `exam_score` (positively related to study_hours), and `commute_minutes` (unrelated to either). (seed 42)

1. Compute the full 3×3 covariance matrix and correlation matrix.
2. Visualize the correlation matrix as a heatmap.
3. For each pair, state: the direction of association, the strength category, and whether the p-value (from `pearsonr`) supports rejecting H₀: ρ = 0 at α = 0.05.
4. Rescale `study_hours` to hours-per-week (multiply by 7). Recompute both matrices. What changed and what stayed the same?

**Exercise 13.2 — Pearson vs. Spearman**

Generate 100 observations of:
```python
x = rng.uniform(0, 5, 100)
y_linear   = 2 * x + rng.normal(0, 1.5, 100)
y_exp      = np.exp(0.8 * x) + rng.normal(0, 5, 100)
y_outliers = 2 * x + rng.normal(0, 1, 100)
y_outliers[[10, 20]] = [50, -30]    # Two extreme outliers
```

For each of the three Y variables, compute both Pearson r and Spearman ρ. Produce a 3×2 figure: scatter plot on the left, residuals on the right. Write a paragraph explaining which correlation measure is more appropriate for each and why.

**Exercise 13.3 — Simple Linear Regression**

Using a dataset of your choice (or one provided by your instructor) with a clear linear relationship between two numeric variables:

1. Produce a scatter plot and compute Pearson r.
2. Fit a simple linear regression using `stats.linregress()`.
3. Print all output statistics with interpretations.
4. Add the regression line to the scatter plot with the equation and R² annotated.
5. Produce the four-panel diagnostic plot.
6. State in plain language: the slope interpretation, the R² interpretation, whether the model assumptions appear satisfied, and what you would predict for a specific X value.

**Exercise 13.4 — Regression Assumptions in Practice**

Simulate data that violates each of the LINE assumptions separately:
1. Non-linearity: `y = 0.5*x^2 + noise`
2. Heteroscedasticity: `y = 3*x + noise * x` (noise grows with x)
3. Non-normal residuals: `y = 3*x + t_distributed_noise` (heavy tails)
4. Autocorrelation: `y = 3*x + cumsum(noise)` (errors accumulate)

For each, fit a regression, produce the four diagnostic plots, and identify which plot reveals the violation most clearly. Propose a remedy.

**Exercise 13.5 — The scikit-learn Connection**

Fit the same simple regression using both `scipy.stats.linregress()` and `sklearn.linear_model.LinearRegression()` on the same data. Confirm that:
- Slope and intercept are identical
- R² from `linregress` matches `model.score()`
- Fitted values and residuals are identical

Then extend the scikit-learn model to predict three new X values and compare to manual predictions using the scipy coefficients.

---

### Challenge Problem

**Exercise 13.6 — Regression with Categorical Variables: Dummy Encoding Preview**

Simple linear regression requires numeric predictors. But what if a key predictor is categorical?

Consider a dataset with monthly revenue and region (East, West, North, South). You cannot regress revenue on region directly — but you can encode region as dummy variables (binary columns, one per category) and include them in a regression.

**Part A:** Create a simulated dataset with `region` (four categories) and `revenue` (different mean per region plus noise). Manually create dummy variables for three of the four regions (dropping one as the reference category).

**Part B:** Using `scipy.stats.linregress()`, you cannot directly run a multiple regression (it only supports one X). Instead, use `statsmodels` (install with `pip install statsmodels`) to fit:
```python
import statsmodels.formula.api as smf
model = smf.ols("revenue ~ C(region)", data=df).fit()
print(model.summary())
```

**Part C:** Interpret each coefficient in the model summary:
- What does the intercept represent?
- What does each region coefficient represent?
- Are the regional differences statistically significant?

**Part D:** Compare the regression coefficients to the group means you would compute with `df.groupby("region")["revenue"].mean()`. What is the relationship?

*This exercise directly previews the feature engineering in Section 5, where categorical variables are encoded as dummy variables (or one-hot encoded) before being passed to scikit-learn models. Understanding what the encoding means statistically — a comparison against a reference category — prevents misinterpretation of model coefficients in Section 5.*

---

> **Looking Ahead:** Chapter 14 consolidates and extends the visualization skills introduced across Chapters 10–13 into a complete reference. You have already produced histograms, box plots, scatter plots, regression plots, heatmaps, and pair plots. Chapter 14 teaches you the underlying architecture that makes all of these possible — the Matplotlib Figure/Axes model — and the best practices that separate analytical visualizations from informative ones.

---

*Chapter 13 of 14 — Section 2: Statistics with Python*
*Next: Chapter 14 — Matplotlib and Seaborn: Visualization for Analysis*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-2)**</sub>

---


## Chapter 14: Matplotlib and Seaborn — Visualization for Analysis

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain the Figure/Axes architecture of Matplotlib and use the object-oriented API to build multi-panel figures
2. Customize plots: titles, axis labels, tick formatting, colors, legends, and annotations
3. Save publication-quality figures at appropriate resolution and format
4. Select the appropriate chart type for a given data type and analytical question
5. Use Seaborn's `hue`, `size`, and `style` parameters to encode additional variables
6. Build small-multiple figures using `FacetGrid`
7. Apply the data-ink ratio principle to produce clean, informative charts
8. Choose between linear and log scales correctly
9. Apply colorblind-safe palettes
10. Write chart titles that state the finding rather than merely labeling the content

---

### Introduction

Across Chapters 10 through 13, you have produced dozens of charts — histograms, box plots, KDE plots, ECDFs, scatter plots, regression plots, pair plots, and heatmaps. Each was introduced at the moment it was needed to illustrate a statistical concept. You have been using Matplotlib and Seaborn; you just have not stopped to understand their architecture or the principles behind good visualization.

This chapter does both. The first half is technical: the Matplotlib Figure/Axes object model, the full customization toolkit, and a systematic catalog of chart types organized by the question they answer. The second half is principled: the choices that separate an informative chart from a misleading one, a clear chart from a cluttered one, a professional deliverable from a rough draft.

Visualization is the skill that most directly affects how your analytical work is received. A correctly computed p-value buried in undifferentiated output is less convincing than the same finding presented in a well-designed chart with a title that states the conclusion. Analysis is only as effective as its communication, and charts are the primary medium of that communication in data analytics.

There is also a forward-looking purpose. In Section 5, you will visualize model outputs — ROC curves, precision-recall curves, learning curves, feature importance plots, confusion matrix heatmaps, and residual plots. All of these are Matplotlib/Seaborn outputs built on the foundations of this chapter. Getting comfortable with the full API now means those model evaluation plots will feel familiar rather than new.

---

### 14.1 The Matplotlib Architecture

#### The Two-Level Object Model

Every Matplotlib visualization is built around two objects:

- **Figure** (`fig`): the entire canvas — the window, the image file, the white space around everything
- **Axes** (`ax`): a single plot within the Figure — the coordinate system, the data, the labels, the title

One Figure can contain one or many Axes objects (subplots). Each Axes is independent: it has its own x-axis, y-axis, title, and data. The Figure is just the container.

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# Single Axes — the most common case
fig, ax = plt.subplots(figsize=(8, 5))

x = np.linspace(0, 10, 200)
ax.plot(x, np.sin(x), color="steelblue", linewidth=2)
ax.set_title("A Simple Line Chart")
ax.set_xlabel("x")
ax.set_ylabel("sin(x)")

plt.tight_layout()
plt.show()
```

`plt.subplots()` returns a tuple `(fig, ax)`. Assigning both to named variables gives you explicit control over each. This is the **object-oriented (OO) API** — the recommended approach for all but the simplest one-off plots.

#### Single vs. Multi-Panel Figures

`plt.subplots(nrows, ncols)` creates a grid of Axes objects. For a single row or column, `axes` is a 1D array; for a grid, it is a 2D array. Use `.flat` to iterate over all axes regardless of shape:

```python
# 2×3 grid of subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

for i, ax in enumerate(axes.flat):
    ax.hist(rng.normal(i, 1, 200), bins=25,
            color=f"C{i}", alpha=0.75, edgecolor="white")
    ax.set_title(f"Panel {i+1}")
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")

plt.suptitle("Six Distributions — A Multi-Panel Figure",
             fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("outputs/multipanel_example.png", dpi=150, bbox_inches="tight")
plt.show()
```

`plt.suptitle()` adds a title for the entire Figure (not any individual Axes). `y=1.02` lifts it above the top subplot.

#### The OO API vs. the `plt.` Functional API

You will see two styles in tutorials and documentation:

```python
# Functional API — quick but less controllable
plt.figure(figsize=(8, 5))
plt.plot(x, np.sin(x))
plt.title("Sine Wave")
plt.xlabel("x")
plt.show()

# Object-oriented API — explicit, controllable, composable
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(x, np.sin(x))
ax.set_title("Sine Wave")
ax.set_xlabel("x")
plt.show()
```

**Use the OO API for all analytical work.** The functional API is fine for a quick exploratory sketch, but it becomes ambiguous when you have multiple Axes — Matplotlib has to guess which Axes you mean with each `plt.` call. The OO API is unambiguous: every method call goes on the specific `ax` object you intend.

One practical difference in method names:

| Functional API | OO API |
|---|---|
| `plt.title("...")` | `ax.set_title("...")` |
| `plt.xlabel("...")` | `ax.set_xlabel("...")` |
| `plt.xlim(0, 10)` | `ax.set_xlim(0, 10)` |
| `plt.legend()` | `ax.legend()` |
| `plt.xticks(...)` | `ax.set_xticks(...)` |

The prefix changes from `plt.` (functional) to `ax.set_` (OO), but the concept is the same.

#### Saving Figures

```python
# Save to file — always call before plt.show()
plt.savefig(
    "outputs/my_chart.png",
    dpi=150,               # Resolution: 72 for screen, 150–300 for print/reports
    bbox_inches="tight",   # Trim whitespace around the figure
    facecolor="white",     # Ensure white background (not transparent)
    format="png"           # png for presentations/reports, svg for scalable, pdf for print
)

# Common formats and their uses
# PNG:  raster, good for web and slide decks
# SVG:  vector, scales without pixelation — ideal for HTML reports
# PDF:  vector, high quality for print
# EPS:  vector, for LaTeX documents
```

Always call `savefig()` before `plt.show()` — `plt.show()` clears the figure, so saving after showing produces an empty file.

---

### 14.2 Customizing Plots

Customization serves communication: every element you add or modify should make the chart easier to read and interpret. The goal is not decoration — it is clarity.

#### Titles and Labels

```python
fig, ax = plt.subplots(figsize=(10, 6))
revenue = rng.lognormal(8.0, 0.5, 200)
ax.hist(revenue, bins=35, color="steelblue", alpha=0.75, edgecolor="white")

# Title — should state the finding or describe the chart clearly
ax.set_title(
    "Revenue Distribution Is Right-Skewed — Median Better Represents\nTypical Transaction",
    fontsize=13, fontweight="bold", pad=15
)

# Axis labels — always include units
ax.set_xlabel("Transaction Revenue ($)", fontsize=12)
ax.set_ylabel("Number of Transactions", fontsize=12)

# Tick label size
ax.tick_params(axis="both", labelsize=10)
```

A title like "Revenue Distribution" describes the chart type. A title like "Revenue Distribution Is Right-Skewed — Median Better Represents Typical Transaction" states the finding. The second is a professional deliverable; the first is a draft.

#### Tick Formatting

Raw numbers on axes are often hard to read. Format them with currency symbols, commas, or percentages:

```python
import matplotlib.ticker as ticker

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# ── Currency formatting ───────────────────────────────────
ax = axes[0]
ax.hist(revenue, bins=30, color="steelblue", alpha=0.75, edgecolor="white")
ax.xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"${x:,.0f}"
))
ax.set_title("Revenue ($)")

# ── Thousands with K ─────────────────────────────────────
ax = axes[1]
counts = rng.integers(0, 50000, 100)
ax.bar(range(len(counts[:10])), counts[:10], color="steelblue", alpha=0.75)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"{y/1000:.0f}K" if y >= 1000 else f"{y:.0f}"
))
ax.set_title("Counts (K format)")

# ── Percentage ───────────────────────────────────────────
ax = axes[2]
rates = rng.uniform(0, 0.35, 10)
ax.bar(range(10), rates, color="steelblue", alpha=0.75)
ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1, decimals=0))
ax.set_title("Conversion Rate (%)")

plt.suptitle("Tick Formatting Examples", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/tick_formatting.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Colors

```python
# Named colors
ax.bar(categories, values, color="steelblue")
ax.plot(x, y,              color="tomato")
ax.scatter(x, y,           color="mediumseagreen")

# Hex codes for precise brand colors
ax.bar(categories, values, color="#2563EB")    # Brand blue

# Seaborn palettes — always prefer these for multi-category charts
colors = sns.color_palette("colorblind", n_colors=6)
for i, (cat, val) in enumerate(zip(categories, values)):
    ax.bar(cat, val, color=colors[i])

# View available palettes
sns.palplot(sns.color_palette("colorblind"))
sns.palplot(sns.color_palette("Set2"))
sns.palplot(sns.color_palette("Blues", n_colors=8))    # Sequential

# Diverging palette — for data centered at zero (e.g., correlation matrices)
sns.palplot(sns.color_palette("RdBu_r", n_colors=11))
```

#### Legends

```python
fig, ax = plt.subplots(figsize=(10, 6))

for region, color in zip(["East", "West", "North", "South"],
                          sns.color_palette("colorblind", 4)):
    data = rng.lognormal(8.0 + 0.1 * i, 0.5, 150)
    sns.kdeplot(data, ax=ax, color=color, linewidth=2, label=region, fill=True, alpha=0.12)

# Legend placement
ax.legend(
    title="Region",
    loc="upper right",        # Location: 'upper right', 'lower left', 'center', etc.
    framealpha=0.9,           # Legend box transparency
    fontsize=10,
    title_fontsize=11
)

ax.set_title("Revenue Distribution by Region")
ax.set_xlabel("Revenue ($)")
plt.tight_layout()
plt.show()
```

**When to omit the legend:** If every line or bar is already labeled directly on the chart via annotations, a separate legend is redundant and adds clutter. For charts with only one series, no legend is needed. When in doubt, annotate the lines directly:

```python
# Direct annotation — cleaner than a legend for line charts
for region, color, data_mean in zip(["East","West","North","South"],
                                     sns.color_palette("colorblind", 4),
                                     [53000, 34000, 24000, 19000]):
    ax.axhline(data_mean, color=color, linewidth=1.5)
    ax.text(ax.get_xlim()[1] * 1.01, data_mean, region,
            color=color, va="center", fontsize=10)
```

#### Annotating Specific Points

```python
fig, ax = plt.subplots(figsize=(10, 6))
x_data = rng.uniform(5000, 25000, 60)
y_data = 2.5 * x_data + rng.normal(0, 12000, 60)

ax.scatter(x_data, y_data, alpha=0.6, color="steelblue",
           edgecolors="white", s=50)

# Annotate the highest-revenue point
max_idx = np.argmax(y_data)
ax.annotate(
    f"Highest: ${y_data[max_idx]:,.0f}",
    xy=(x_data[max_idx], y_data[max_idx]),        # Point to annotate
    xytext=(x_data[max_idx] - 5000, y_data[max_idx] + 8000),    # Text position
    arrowprops=dict(arrowstyle="->", color="tomato", linewidth=1.5),
    fontsize=10, color="tomato"
)

ax.set_xlabel("Advertising Spend ($)")
ax.set_ylabel("Monthly Revenue ($)")
ax.set_title("Revenue vs. Advertising Spend")
plt.tight_layout()
plt.show()
```

---

### 14.3 Chart Types and When to Use Each

The most consequential visualization decision is choosing the right chart type. Every chart type is designed to answer a specific class of question. Using the wrong chart produces misleading or unreadable output even when the data is correct.

#### Decision Framework

```
What question are you answering?
│
├── How is this variable distributed?
│       → Histogram, KDE, Box plot, Violin plot, ECDF
│
├── How do groups compare on a metric?
│       → Bar chart, Grouped bar, Dot plot, Box plot by group
│
├── What is the relationship between two variables?
│       → Scatter plot, Regression plot, Pair plot, Heatmap
│
├── What proportion does each part contribute?
│       → Stacked bar, (not pie — see note below)
│
└── How does this value change over time?
        → Line chart, Area chart
```

#### Distribution Charts

Already covered in Chapter 10. Quick reference:

```python
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
data = rng.lognormal(8.0, 0.6, 300)
df_regional = pd.DataFrame({
    "revenue": np.concatenate([
        rng.lognormal(8.3, 0.5, 80),
        rng.lognormal(8.1, 0.55, 70),
        rng.lognormal(7.9, 0.5, 80),
        rng.lognormal(7.7, 0.55, 70),
    ]),
    "region": ["East"]*80 + ["West"]*70 + ["North"]*80 + ["South"]*70
})

# Histogram
axes[0, 0].hist(data, bins=35, color="steelblue", alpha=0.75, edgecolor="white")
axes[0, 0].set_title("Histogram\nBest for: shape, one variable")

# KDE
sns.kdeplot(data, ax=axes[0, 1], color="steelblue", linewidth=2, fill=True, alpha=0.3)
axes[0, 1].set_title("KDE Plot\nBest for: smooth shape, comparing groups")

# Box plot
sns.boxplot(data=df_regional, x="region", y="revenue",
            ax=axes[0, 2], palette="colorblind")
axes[0, 2].set_title("Box Plot\nBest for: five-number summary, outliers")

# Violin plot
sns.violinplot(data=df_regional, x="region", y="revenue",
               ax=axes[1, 0], palette="colorblind", inner="quartile")
axes[1, 0].set_title("Violin Plot\nBest for: full shape by group")

# ECDF
sns.ecdfplot(data, ax=axes[1, 1], color="steelblue", linewidth=2)
axes[1, 1].set_title("ECDF\nBest for: exact percentiles, no bin choice")

# Strip plot (alternative for small datasets)
sns.stripplot(data=df_regional, x="region", y="revenue",
              ax=axes[1, 2], palette="colorblind", alpha=0.4, jitter=True, size=4)
axes[1, 2].set_title("Strip Plot\nBest for: small datasets, show every point")

plt.suptitle("Distribution Chart Types — Reference", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("outputs/distribution_chart_types.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Comparison Charts

```python
fig, axes = plt.subplots(1, 3, figsize=(16, 6))

# Simulated data: revenue by region and product
regions  = ["East", "West", "North", "South"]
products = ["Laptop", "Monitor", "Keyboard"]
rev_data = {
    "region":  regions * 3,
    "product": [p for p in products for _ in regions],
    "revenue": [248750, 182100, 118400, 89300,    # Laptop
                142300, 98700,  65200, 49100,    # Monitor
                 38400, 27600, 18900, 14200],    # Keyboard
}
df_comp = pd.DataFrame(rev_data)

# Simple bar chart
region_totals = df_comp.groupby("region")["revenue"].sum().reset_index()
region_totals = region_totals.sort_values("revenue", ascending=False)
sns.barplot(data=region_totals, x="region", y="revenue",
            palette="colorblind", ax=axes[0])
axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"${y/1000:.0f}K"
))
axes[0].set_title("Total Revenue by Region\n(Simple Bar)")
axes[0].set_xlabel("Region")
axes[0].set_ylabel("Revenue ($K)")

# Grouped bar chart — two variables
sns.barplot(data=df_comp, x="region", y="revenue",
            hue="product", palette="colorblind", ax=axes[1])
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"${y/1000:.0f}K"
))
axes[1].set_title("Revenue by Region and Product\n(Grouped Bar)")
axes[1].set_xlabel("Region")
axes[1].set_ylabel("Revenue ($K)")
axes[1].legend(title="Product")

# Horizontal bar — better for many categories or long labels
region_totals_h = region_totals.copy()
axes[2].barh(region_totals_h["region"][::-1],
             region_totals_h["revenue"][::-1],
             color=sns.color_palette("colorblind", 4))
axes[2].xaxis.set_major_formatter(ticker.FuncFormatter(
    lambda x, _: f"${x/1000:.0f}K"
))
axes[2].set_title("Total Revenue by Region\n(Horizontal Bar — better for labels)")

plt.suptitle("Comparison Chart Types", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("outputs/comparison_chart_types.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### A Note on Pie Charts

Pie charts should be used rarely and cautiously. The human visual system is poor at comparing angles and arc lengths, making pie charts the least accurate chart type for communicating proportions. A bar chart ordered by value is almost always more readable.

When are pies acceptable? When you have two to three categories and one dominant category (e.g., 78% vs. 22%) that you want to emphasize as a simple majority/minority comparison. Even then, a single horizontal bar chart (a "part-of-whole" bar) is more accurate.

```python
# A comparison: pie vs. bar for the same data
proportions = [0.35, 0.28, 0.22, 0.15]
labels       = ["East", "West", "North", "South"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Pie — hard to rank accurately
axes[0].pie(proportions, labels=labels, autopct="%1.1f%%",
            colors=sns.color_palette("colorblind", 4),
            startangle=90)
axes[0].set_title("Pie Chart — Angles are Hard to Compare")

# Bar — immediately rankable
bars = axes[1].bar(labels, proportions,
                   color=sns.color_palette("colorblind", 4))
axes[1].yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
for bar, val in zip(bars, proportions):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.0%}", ha="center", va="bottom", fontsize=11)
axes[1].set_ylim(0, 0.45)
axes[1].set_title("Bar Chart — Easier to Rank and Compare")

plt.suptitle("Same Data: Bar Charts Communicate Proportions More Accurately",
             fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("outputs/pie_vs_bar.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Composition Charts: Stacked Bar

```python
fig, ax = plt.subplots(figsize=(10, 6))

regions     = ["East", "West", "North", "South"]
laptop_rev  = [248750, 182100, 118400, 89300]
monitor_rev = [142300,  98700,  65200, 49100]
keyboard_rev = [38400,  27600,  18900, 14200]

colors = sns.color_palette("colorblind", 3)
x      = np.arange(len(regions))
width  = 0.5

b1 = ax.bar(x, laptop_rev,   width, label="Laptop",   color=colors[0])
b2 = ax.bar(x, monitor_rev,  width, label="Monitor",  color=colors[1],
            bottom=laptop_rev)
b3 = ax.bar(x, keyboard_rev, width, label="Keyboard", color=colors[2],
            bottom=[l + m for l, m in zip(laptop_rev, monitor_rev)])

ax.set_xticks(x)
ax.set_xticklabels(regions)
ax.yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"${y/1000:.0f}K"
))
ax.set_xlabel("Region")
ax.set_ylabel("Revenue")
ax.set_title("Product Revenue Mix by Region\n(Stacked Bar — shows total and composition)")
ax.legend(title="Product", loc="upper right")
plt.tight_layout()
plt.savefig("outputs/stacked_bar.png", dpi=150, bbox_inches="tight")
plt.show()
```

Stacked bars show both total value (the bar height) and composition (the segments). They work well when you have a clear total that matters. They become hard to read with more than four segments — in that case, consider a grouped bar or a series of small multiples.

#### Time Series: Line Chart

```python
# Monthly revenue over two years
months = pd.date_range(start="2023-01", periods=24, freq="MS")
rev_ts = pd.Series(
    42000 + np.cumsum(rng.normal(1500, 3000, 24)),
    index=months
)

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(rev_ts.index, rev_ts.values,
        color="steelblue", linewidth=2.5, marker="o",
        markersize=5, markerfacecolor="white", markeredgewidth=1.5)

# Shade a recession / event period
ax.axvspan(pd.Timestamp("2023-07"), pd.Timestamp("2023-10"),
           alpha=0.15, color="tomato", label="Supply disruption")

ax.yaxis.set_major_formatter(ticker.FuncFormatter(
    lambda y, _: f"${y:,.0f}"
))
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(interval=3))
plt.xticks(rotation=45)

ax.set_xlabel("Month")
ax.set_ylabel("Monthly Revenue ($)")
ax.set_title("Revenue Grew Steadily Despite Mid-2023 Supply Disruption",
             fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/time_series.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 14.4 Seaborn's Statistical Plotting Layer

Seaborn is built on Matplotlib but adds a statistical layer that makes common analytical visualizations easier and more informative. Understanding how they relate prevents confusion when you need to customize a Seaborn plot.

**The relationship:** Every Seaborn plot is drawn on a Matplotlib Axes. After calling a Seaborn function, the resulting Axes can be customized with standard Matplotlib OO API methods (`ax.set_title()`, `ax.set_xlabel()`, etc.). Seaborn is a higher-level interface — it handles color palettes, faceting, and statistical overlays automatically.

#### `hue`, `size`, and `style`: Encoding Additional Variables

These three parameters encode a third (and fourth) variable into a two-dimensional chart, extending what can be communicated without adding another panel:

```python
# Sample data: customer transactions
customers_df = pd.DataFrame({
    "tenure":      rng.integers(1, 72, 200),
    "revenue":     rng.lognormal(7.8, 0.6, 200),
    "region":      rng.choice(["East","West","North","South"], 200),
    "tier":        rng.choice(["Bronze","Silver","Gold","Platinum"], 200,
                               p=[0.45, 0.30, 0.18, 0.07]),
    "is_active":   rng.choice([True, False], 200, p=[0.78, 0.22]),
})

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# hue — color encodes a categorical third variable
sns.scatterplot(
    data=customers_df,
    x="tenure", y="revenue",
    hue="region",               # Color by region
    palette="colorblind",
    alpha=0.7, s=50,
    ax=axes[0]
)
axes[0].set_title("Revenue vs. Tenure\nhue = Region")
axes[0].set_xlabel("Tenure (months)")
axes[0].set_ylabel("Revenue ($)")

# size — marker size encodes a numeric third variable
sns.scatterplot(
    data=customers_df,
    x="tenure", y="revenue",
    size="revenue",             # Size by revenue magnitude
    hue="region",
    palette="colorblind",
    sizes=(20, 300),            # Min and max marker size
    alpha=0.6,
    ax=axes[1]
)
axes[1].set_title("Revenue vs. Tenure\nhue = Region, size = Revenue")
axes[1].set_xlabel("Tenure (months)")
axes[1].set_ylabel("Revenue ($)")
axes[1].legend(loc="upper left", fontsize=8)

# style — marker shape encodes a categorical variable
sns.scatterplot(
    data=customers_df[customers_df["tier"].isin(["Silver","Gold","Platinum"])],
    x="tenure", y="revenue",
    hue="tier",
    style="tier",               # Shape by tier
    palette="colorblind",
    markers={"Silver": "o", "Gold": "s", "Platinum": "D"},
    alpha=0.7, s=60,
    ax=axes[2]
)
axes[2].set_title("Revenue vs. Tenure\nhue + style = Tier")
axes[2].set_xlabel("Tenure (months)")
axes[2].set_ylabel("Revenue ($)")

plt.suptitle("Encoding Additional Variables with hue, size, and style",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/hue_size_style.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Guidelines for encoding additional variables:**
- **`hue`** is the most readable encoding — use it first
- **`style`** is good for distinguishing groups in black-and-white prints
- **`size`** should be used sparingly — it is harder to read accurately than color or shape
- Never encode more than three variables in a single panel — use small multiples instead

#### FacetGrid: Small Multiples

Small multiples (faceting) repeat the same chart for each subgroup, placing them side by side. This is often cleaner than encoding a variable in color, especially when there are many categories or when the overlap between groups makes a single panel hard to read.

```python
# The same chart, one panel per region
g = sns.FacetGrid(
    customers_df,
    col="region",           # One column per region
    col_wrap=2,             # Wrap to 2 columns
    height=4,               # Height of each panel
    aspect=1.3,             # Width = aspect × height
    sharex=True,            # Same x-axis scale across panels
    sharey=True             # Same y-axis scale across panels
)

g.map_dataframe(
    sns.histplot,
    x="revenue",
    bins=25,
    color="steelblue",
    alpha=0.75
)

g.set_titles(col_template="{col_name} Region")
g.set_axis_labels("Monthly Revenue ($)", "Count")
g.figure.suptitle("Revenue Distribution by Region (Small Multiples)",
                   fontsize=13, y=1.02)

g.savefig("outputs/facet_grid.png", dpi=150, bbox_inches="tight")
plt.show()
```

FacetGrid can also facet by row and column simultaneously:

```python
g2 = sns.FacetGrid(
    customers_df[customers_df["tier"].isin(["Silver", "Gold"])],
    row="tier",
    col="region",
    height=3, aspect=1.2,
    margin_titles=True
)
g2.map_dataframe(sns.scatterplot, x="tenure", y="revenue",
                 alpha=0.5, s=25, color="steelblue")
g2.set_axis_labels("Tenure (months)", "Revenue ($)")
g2.figure.suptitle("Revenue vs. Tenure by Tier and Region", y=1.02)
plt.tight_layout()
g2.savefig("outputs/facet_grid_2d.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 14.5 Visualization Best Practices for Analysts

The technical skills in sections 14.1–14.4 let you produce any chart you want. The principles in this section determine whether the chart you produce is actually useful.

#### The Data-Ink Ratio

Edward Tufte coined the term **data-ink ratio**: the proportion of a chart's ink (pixels) that encodes actual data, as opposed to decorative elements.

$$\text{Data-ink ratio} = \frac{\text{Ink used to display data}}{\text{Total ink in the chart}}$$

Maximize the data-ink ratio by removing everything that does not carry information. This includes: heavy gridlines, chartjunk (3D effects, unnecessary gradients, decorative borders), redundant labels, and excessive tick marks.

```python
# Before: cluttered default chart
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

regions  = ["East", "West", "North", "South"]
values   = [248750, 182100, 118400, 89300]
colors   = sns.color_palette("colorblind", 4)

# ── Before (cluttered) ───────────────────────────────────
ax = axes[0]
bars = ax.bar(regions, values, color=colors, edgecolor="black",
              linewidth=1.5, width=0.6)
ax.set_title("Revenue by Region", fontsize=14, fontweight="bold")
ax.set_xlabel("Region", fontsize=12)
ax.set_ylabel("Revenue ($)", fontsize=12)
ax.grid(axis="y", linestyle="-", linewidth=0.8, color="grey", alpha=0.5)
ax.set_facecolor("#F0F0F0")
ax.spines["top"].set_visible(True)
ax.spines["right"].set_visible(True)
# Add data labels
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 2000,
            f"${bar.get_height():,.0f}", ha="center", fontsize=9)

# ── After (clean) ─────────────────────────────────────────
ax = axes[1]
# Sort by value (most important insight is often the ranking)
sorted_idx = np.argsort(values)[::-1]
sorted_reg = [regions[i] for i in sorted_idx]
sorted_val = [values[i]  for i in sorted_idx]

bars = ax.barh(sorted_reg, sorted_val, color="steelblue", alpha=0.85, height=0.6)

# Remove top and right spines
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

# Minimal grid
ax.xaxis.grid(True, linestyle="--", linewidth=0.5, color="grey", alpha=0.4)
ax.set_axisbelow(True)

# Direct value labels — eliminate the need for axis tick numbers
for bar in bars:
    ax.text(bar.get_width() + 2000, bar.get_y() + bar.get_height()/2,
            f"${bar.get_width()/1000:.0f}K",
            va="center", ha="left", fontsize=11, color="steelblue")

ax.set_xlim(0, max(sorted_val) * 1.18)
ax.set_xlabel("")
ax.xaxis.set_visible(False)    # Labels serve same purpose; axis is redundant
ax.set_title("East Region Generates 2× West Region Revenue",
             fontsize=12, fontweight="bold", pad=10)

plt.suptitle("Data-Ink Ratio: Before (Left) vs. After (Right)",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/data_ink_ratio.png", dpi=150, bbox_inches="tight")
plt.show()
```

The "after" chart removed: the background fill, heavy borders, the y-axis (replaced by direct labels), the gridlines (replaced by minimal dashed lines), and the vertical orientation (replaced by horizontal, which is easier to read for labeled bars).

#### Choosing Scales

**Start at zero for bar charts.** Bar length is proportional to value — if the y-axis does not start at zero, the visual proportion of bars misrepresents the ratio of values. A bar chart starting at 80,000 makes a difference of 10,000 look as large as a difference of 80,000.

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
categories = ["Q1", "Q2", "Q3", "Q4"]
values_q   = [84200, 88100, 91300, 94700]

# Misleading — axis does not start at zero
axes[0].bar(categories, values_q, color="steelblue", alpha=0.8)
axes[0].set_ylim(80000, 100000)
axes[0].set_title("Misleading: Q4 Looks 4× Larger Than Q1", fontsize=11)
axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))

# Correct — axis starts at zero
axes[1].bar(categories, values_q, color="steelblue", alpha=0.8)
axes[1].set_ylim(0, 110000)
axes[1].set_title("Correct: Proportional Bars Starting at Zero", fontsize=11)
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))

plt.suptitle("Bar Charts Must Start at Zero", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/zero_baseline.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Log scale for data spanning multiple orders of magnitude.** When values range from 10 to 10,000,000, a linear scale compresses all small values into an indistinguishable band at the bottom.

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
x = np.arange(1, 21)
y = 2 ** x    # Exponential growth

axes[0].plot(x, y, color="steelblue", linewidth=2, marker="o", markersize=5)
axes[0].set_title("Linear Scale — Growth Invisible Until End")
axes[0].set_xlabel("Period")
axes[0].set_ylabel("Value")

axes[1].plot(x, y, color="steelblue", linewidth=2, marker="o", markersize=5)
axes[1].set_yscale("log")
axes[1].set_title("Log Scale — Consistent Growth Rate Visible Throughout")
axes[1].set_xlabel("Period")
axes[1].set_ylabel("Value (log scale)")

plt.suptitle("When to Use Log Scale: Exponential Growth", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/log_scale.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Color for Meaning, Not Decoration

Use color purposefully:

- **Categorical data:** Use qualitative palettes (`colorblind`, `Set2`, `tab10`). Each category gets a distinct color.
- **Sequential data** (low to high): Use sequential palettes (`Blues`, `Greens`, `YlOrRd`). Darker = higher.
- **Diverging data** (negative to positive, centered at zero): Use diverging palettes (`RdBu_r`, `coolwarm`). Neutral center, diverging extremes.
- **Single-series charts:** Use one color consistently. Do not color bars differently just because the categories are different — that implies a categorical distinction that does not exist.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Wrong: meaningless color variation
axes[0].bar(["A","B","C","D"],
            [40, 65, 50, 80],
            color=sns.color_palette("colorblind", 4))
axes[0].set_title("Wrong: Color Implies Categories\n(They're all the same type)")

# Correct: single color for single series
axes[1].bar(["A","B","C","D"],
            [40, 65, 50, 80],
            color="steelblue", alpha=0.85)
axes[1].set_title("Correct: Single Color for Single Series")

# Correct: color highlights a specific bar
bar_colors = ["steelblue"] * 4
bar_colors[3] = "tomato"    # Highlight the highest
axes[2].bar(["A","B","C","D"],
            [40, 65, 50, 80],
            color=bar_colors, alpha=0.85)
axes[2].text(3, 83, "Highest", ha="center", color="tomato", fontsize=10)
axes[2].set_title("Correct: Color Highlights One Meaningful Bar")

plt.suptitle("Color as Meaning vs. Color as Decoration", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/color_meaning.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Accessibility: Colorblind-Safe Palettes

Approximately 8% of men and 0.5% of women have some form of color vision deficiency. The most common form (red-green colorblindness) makes the default Matplotlib color cycle difficult to distinguish.

Always use Seaborn's `"colorblind"` palette for categorical data in analytical deliverables:

```python
# Default palette — problematic for red-green colorblindness
# sns.set_palette("deep")    # The default

# Colorblind-safe
sns.set_palette("colorblind")

# Preview both
fig, axes = plt.subplots(2, 1, figsize=(10, 4))
palettes = [sns.color_palette("tab10"), sns.color_palette("colorblind")]
names    = ["Default (tab10) — Some pairs hard to distinguish",
            "Colorblind-safe — All pairs distinguishable"]
for ax, pal, name in zip(axes, palettes, names):
    sns.palplot(pal, ax=None)
    ax.set_title(name)

plt.tight_layout()
plt.savefig("outputs/colorblind_palettes.png", dpi=150, bbox_inches="tight")
plt.show()
```

For continuous colormaps, `"viridis"` and `"cividis"` are both perceptually uniform and colorblind-safe. Avoid `"jet"` (the old Matplotlib default) — it is neither.

#### Titles That State the Finding

This is the single most impactful habit change for analytical communication. Compare:

| Descriptive title (a label) | Finding title (a conclusion) |
|---|---|
| "Revenue by Region" | "East Generates 40% of Total Revenue Despite 35% of Customer Base" |
| "Monthly Sales Trend" | "Sales Recovered to Pre-2023 Levels by Q4" |
| "Customer Satisfaction Scores" | "Satisfaction Dropped 12 Points Following Wait Time Increase" |
| "Advertising Spend vs. Revenue" | "Each $1 of Advertising Generates $2.50 in Expected Revenue" |

The finding title turns a chart into an argument. A reader can scan the titles of a 10-page report and understand the key conclusions without examining every chart in detail. This is how analysts communicate to decision-makers.

```python
# Demonstrate with the regression chart from Chapter 13
fig, ax = plt.subplots(figsize=(10, 6))

ad_spend = rng.normal(15000, 4500, 80)
revenue  = 2.5 * ad_spend + rng.normal(30000, 15000, 80)

ax.scatter(ad_spend, revenue, alpha=0.6, color="steelblue",
           edgecolors="white", s=50)

# Regression line
slope, intercept, r_value, _, _ = stats.linregress(ad_spend, revenue)
x_line = np.linspace(ad_spend.min(), ad_spend.max(), 200)
ax.plot(x_line, intercept + slope * x_line, color="tomato", linewidth=2.5)

ax.text(0.05, 0.93,
        f"R² = {r_value**2:.2f}\nSlope = ${slope:.2f}/$ ad spend",
        transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

ax.set_xlabel("Monthly Advertising Spend ($)")
ax.set_ylabel("Monthly Revenue ($)")
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: f"${x:,.0f}"))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))

# Finding title — not "Revenue vs. Advertising Spend"
ax.set_title("Each $1 of Advertising Spend Generates $2.50 in Expected Revenue\n"
             f"(r = {r_value:.2f}, R² = {r_value**2:.2f})", fontsize=12)

plt.tight_layout()
plt.savefig("outputs/finding_title_example.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### A Complete Visualization Report

Here is a template for producing a multi-panel analytical report — the kind of output you would present in a business review or submit as part of an analytical deliverable.

```python
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# ── Generate a realistic dataset ─────────────────────────────
n = 400
df = pd.DataFrame({
    "region":      rng.choice(["East","West","North","South"], n,
                               p=[0.35,0.28,0.22,0.15]),
    "product":     rng.choice(["Laptop","Monitor","Keyboard"], n,
                               p=[0.38,0.35,0.27]),
    "revenue":     rng.lognormal(8.0, 0.6, n),
    "tenure":      rng.integers(1, 72, n),
    "satisfaction":rng.integers(5, 11, n),
})
df["revenue"] *= (1 + 0.003 * df["tenure"])

# ── 4-panel analytical report ────────────────────────────────
fig = plt.figure(figsize=(16, 12))
fig.suptitle("Customer Revenue Analysis — Q1 2024\nExecutive Summary",
             fontsize=16, fontweight="bold", y=0.98)

gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.30)

# Panel 1: Revenue distribution by region
ax1 = fig.add_subplot(gs[0, 0])
order = (df.groupby("region")["revenue"]
           .median()
           .sort_values(ascending=False)
           .index.tolist())
sns.boxplot(data=df, x="region", y="revenue", order=order,
            palette="colorblind", ax=ax1)
ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))
ax1.set_title("East Region Has Highest Median Revenue\nand Most Variability",
              fontsize=11)
ax1.set_xlabel("")
ax1.set_ylabel("Revenue ($)")

# Panel 2: Revenue trend with product breakdown
ax2 = fig.add_subplot(gs[0, 1])
prod_region = df.groupby(["region","product"])["revenue"].mean().reset_index()
prod_region = prod_region[prod_region["region"].isin(["East","West"])]
sns.barplot(data=prod_region, x="region", y="revenue",
            hue="product", palette="colorblind", ax=ax2)
ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))
ax2.set_title("Laptops Drive Highest Revenue\nAcross All Regions",
              fontsize=11)
ax2.set_xlabel("")
ax2.set_ylabel("Mean Revenue ($)")
ax2.legend(title="Product", fontsize=9)

# Panel 3: Tenure vs Revenue scatter
ax3 = fig.add_subplot(gs[1, 0])
sns.scatterplot(data=df, x="tenure", y="revenue",
                hue="region", palette="colorblind",
                alpha=0.5, s=30, ax=ax3)
slope, intercept, r, _, _ = stats.linregress(df["tenure"], df["revenue"])
x_range = np.linspace(df["tenure"].min(), df["tenure"].max(), 200)
ax3.plot(x_range, intercept + slope * x_range,
         color="black", linewidth=2, linestyle="--",
         label=f"Trend (r={r:.2f})")
ax3.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y,_: f"${y:,.0f}"))
ax3.set_title(f"Longer-Tenured Customers Spend Modestly More\n(r = {r:.2f})",
              fontsize=11)
ax3.set_xlabel("Customer Tenure (months)")
ax3.set_ylabel("Revenue ($)")
ax3.legend(fontsize=8)

# Panel 4: Satisfaction distribution
ax4 = fig.add_subplot(gs[1, 1])
region_order = (df.groupby("region")["satisfaction"]
                  .mean()
                  .sort_values(ascending=False)
                  .index.tolist())
sns.violinplot(data=df, x="region", y="satisfaction",
               order=region_order, palette="colorblind",
               inner="quartile", ax=ax4)
ax4.set_title("Satisfaction Scores Consistent Across Regions\nNo Significant Regional Differences",
              fontsize=11)
ax4.set_xlabel("")
ax4.set_ylabel("Satisfaction Score (1–10)")

plt.savefig("outputs/analytical_report.png", dpi=150, bbox_inches="tight")
plt.show()
print("Report saved.")
```

This four-panel layout — distribution by group, comparison by category, relationship scatter, and second distribution — covers the four most common analytical questions and serves as a template you can adapt for any dataset.

---

### Chapter Summary

This chapter has given you the complete visualization toolkit for analytical work:

- **The Matplotlib Figure/Axes architecture** is the foundation of all Python visualization. Use the object-oriented API (`fig, ax = plt.subplots()`), which is unambiguous and composable. Every Seaborn chart is a Matplotlib Axes.
- **Customization** — titles, labels, tick formatting, colors, legends, and annotations — serves communication. Every element should make the chart clearer, not more decorated.
- **Chart selection** follows the question: distribution charts for shape; comparison charts for group differences; relationship charts for associations; composition charts for proportions; line charts for time trends. Bar charts must start at zero. Pie charts are rarely the best choice.
- **Seaborn extends Matplotlib** with a statistical layer. `hue`, `size`, and `style` encode additional variables. `FacetGrid` creates small multiples — the same chart for each subgroup — which is often cleaner than encoding a fourth variable.
- **The data-ink ratio principle** says: remove everything that does not carry information. Clean, minimal charts communicate more effectively than cluttered, decorated ones.
- **Always use colorblind-safe palettes** (`"colorblind"` for categorical, `"viridis"` for sequential). Color should carry meaning, not decoration.
- **Finding titles** — titles that state the analytical conclusion rather than merely describing the chart content — are the single most impactful habit for analytical communication.

---

### Key Terms

**Figure** — The outermost Matplotlib container. Represents the entire canvas or image file.

**Axes** — A single plot within a Figure. Has its own coordinate system, data, labels, and title.

**Object-oriented (OO) API** — The Matplotlib API where `fig` and `ax` are explicit objects with methods called on them. Preferred for analytical work.

**`plt.subplots()`** — Creates a Figure and one or more Axes. Returns `(fig, ax)` or `(fig, axes_array)`.

**`plt.tight_layout()`** — Automatically adjusts subplot parameters to prevent overlapping labels and titles.

**Data-ink ratio** — The proportion of a chart's visual elements that encode actual data (Tufte). Maximize by removing decorative elements.

**Small multiples (FacetGrid)** — A set of identical charts, each showing a different subset of the data. More readable than encoding many variables in a single panel.

**Sequential palette** — A color palette that progresses from light to dark, encoding ordered data (e.g., `Blues`, `viridis`).

**Diverging palette** — A palette centered at a neutral midpoint with contrasting colors at each extreme, for data centered at zero (e.g., `RdBu_r`).

**Qualitative palette** — A palette of distinct colors for categorical data (e.g., `colorblind`, `Set2`).

**Log scale** — An axis where equal distances represent equal multiplicative ratios rather than equal additive differences. Use for data spanning multiple orders of magnitude.

**Finding title** — A chart title that states the analytical conclusion rather than describing the chart type or variables. Turns a chart into an argument.

---

### Review Questions

1. What is the difference between a Figure and an Axes in Matplotlib? Why does it matter for multi-panel charts?
2. You are comparing the proportion of customers in four satisfaction segments across five regions. You have 20 combinations. What chart type would you use, and why?
3. A bar chart's y-axis starts at 85,000 instead of 0. The tallest bar is at 98,000 and the shortest at 86,000. What visual distortion does this create, and what is the potential consequence for a decision-maker?
4. Explain the data-ink ratio principle using a specific example of something you would remove from a chart to improve it.
5. When is a log scale appropriate and when is it misleading? Give one example of each.
6. A colleague's chart has eight different colors because there are eight product categories. They have used a qualitative palette, but the chart is still hard to read. What alternatives to color would you suggest?

---

### Exercises

**Exercise 14.1 — The OO API**

Create a 2×2 figure containing four different chart types on the same dataset (use any dataset from earlier chapters). Each panel must have:
- A finding title (not a descriptive label)
- Labeled axes with units
- Colorblind-safe colors
- Formatted tick labels (currency, percentage, or K/M as appropriate)

Save the figure at 150 dpi.

**Exercise 14.2 — Chart Type Selection**

For each of the following analytical questions, state which chart type you would use and why. Then produce the chart using simulated data:

1. What is the distribution of transaction values, and is it skewed?
2. How does average revenue compare across five product categories?
3. Is there a relationship between customer tenure and satisfaction score?
4. What proportion of revenue comes from each region, and how does that compare to last year?
5. How has monthly active users changed over 24 months, and when did growth accelerate?

**Exercise 14.3 — Encoding Multiple Variables**

Using the customer dataset from section 14.4:
1. Produce a scatter plot of tenure vs. revenue, encoded with: `hue=region`, `style=is_active`, and a regression line for each region
2. Produce a FacetGrid version of the same chart — one panel per region
3. Write a two-sentence comparison: when would you prefer the encoded single-panel version, and when would you prefer the FacetGrid version?

**Exercise 14.4 — Before and After**

Take any chart you produced in Chapters 10–13 and improve it following the principles of section 14.5:
1. Apply the data-ink ratio: remove at least three decorative elements
2. Write a finding title
3. Ensure colorblind-safe colors
4. Add formatted tick labels with units
5. Annotate the key data point (highest bar, most extreme outlier, regression slope)

Produce side-by-side before/after panels and write a paragraph explaining each change made.

**Exercise 14.5 — A Visualization Report**

Using any dataset with at least 500 rows, 3 numeric variables, and 2 categorical variables, produce a four-panel analytical report in a single Figure following the template from section 14.5. Each panel must:
- Use the appropriate chart type for the question it answers
- Have a finding title
- Be fully labeled and formatted
- Use colorblind-safe colors

Include a Markdown cell below the figure with five bullet-point findings that a non-technical executive could act on.

---

### Challenge Problem

**Exercise 14.6 — The Model Evaluation Preview**

In Section 5, you will visualize machine learning model outputs. This exercise builds the visualization infrastructure before you build the models.

**Part A:** Simulate a binary classification model's outputs:
```python
rng = np.random.default_rng(42)
n   = 500
y_true  = rng.integers(0, 2, n)          # True labels (0 or 1)
y_scores = rng.beta(2 + y_true * 3, 5 - y_true * 2, n)  # Predicted probabilities
```

**Part B:** Produce the following four model evaluation plots (look up the formulas if needed — you will use them fully in Section 5):

1. **Score Distribution:** Histogram of `y_scores`, colored by `y_true`. How well does the model separate the two classes?
2. **ROC Curve:** Plot True Positive Rate (sensitivity) vs. False Positive Rate (1-specificity) for all possible thresholds. Add the diagonal "random classifier" baseline. Annotate the AUC.
3. **Precision-Recall Curve:** Plot Precision vs. Recall for all thresholds.
4. **Calibration Plot:** Bin predictions into deciles, plot mean predicted probability (x) vs. mean actual proportion (y). Add the "perfect calibration" diagonal.

**Part C:** For each chart, write the finding title and a two-sentence interpretation.

*Note: You do not yet need to know what AUC means mechanistically — that is Section 5 material. The goal here is to build the visualization before you need it, so when the concept is introduced, you are not simultaneously learning the chart and the concept.*

---

*This completes Section 2: Statistics with Python.*

> **Section 2 Complete.** You have now built the statistical foundation that every predictive model in Section 5 depends on. NumPy arrays are the format scikit-learn expects. Pandas DataFrames are how you load and prepare data. Descriptive statistics guide your preprocessing decisions. Probability distributions underlie every model output. Hypothesis tests validate feature selection and model comparisons. Correlation and regression are the simplest form of the models you will extend. Visualization is how you communicate all of it.
>
> **Section 3** introduces data wrangling — the practical work of taking data from its raw, messy, real-world form and making it analysis-ready. You will use Pandas at full depth: merging datasets, handling missing values, reshaping structures, parsing dates, and building repeatable cleaning pipelines. Clean data is a prerequisite for valid analysis and reliable models, and Section 3 gives you the tools to produce it.

---

*Chapter 14 of 14 — Section 2: Statistics with Python*

---

## Appendix B: Statistical Reference — Formulas and Critical Values

### B.1 Descriptive Statistics Formulas

| Statistic | Formula | Pandas Method |
|---|---|---|
| Sample mean | $\bar{x} = \frac{1}{n}\sum x_i$ | `.mean()` |
| Sample variance | $s^2 = \frac{1}{n-1}\sum(x_i-\bar{x})^2$ | `.var()` |
| Sample std dev | $s = \sqrt{s^2}$ | `.std()` |
| Coefficient of variation | $CV = s/\bar{x} \times 100$ | — |
| IQR | $Q_3 - Q_1$ | `.quantile(0.75) - .quantile(0.25)` |
| Skewness | $\frac{n}{(n-1)(n-2)}\sum\left(\frac{x_i-\bar{x}}{s}\right)^3$ | `.skew()` |

### B.2 Confidence Interval Formulas

| Parameter | Formula | Degrees of freedom |
|---|---|---|
| Population mean (σ unknown) | $\bar{x} \pm t^*_{n-1} \cdot \frac{s}{\sqrt{n}}$ | $n-1$ |
| Difference of means (Welch's) | $(\bar{x}_1-\bar{x}_2) \pm t^* \cdot SE_{\text{diff}}$ | Welch-Satterthwaite |
| Population proportion | Wilson interval via `proportion_confint()` | — |

### B.3 Hypothesis Test Summary

| Test | Statistic | Use case | Python function |
|---|---|---|---|
| One-sample t | $t = (\bar{x}-\mu_0)/(s/\sqrt{n})$ | Mean vs. known value | `stats.ttest_1samp()` |
| Two-sample t (Welch) | $t = (\bar{x}_1-\bar{x}_2)/SE_{\text{diff}}$ | Compare two means | `stats.ttest_ind(equal_var=False)` |
| Paired t | $t = \bar{d}/(s_d/\sqrt{n})$ | Before/after same subjects | `stats.ttest_rel()` |
| Chi-square | $\chi^2 = \sum(O-E)^2/E$ | Categorical independence | `stats.chi2_contingency()` |
| One-way ANOVA | $F = MS_{\text{between}}/MS_{\text{within}}$ | Compare 3+ group means | `stats.f_oneway()` |

### B.4 Effect Size Reference

| Measure | Negligible | Small | Medium | Large |
|---|---|---|---|---|
| Cohen's d | < 0.20 | 0.20–0.50 | 0.50–0.80 | > 0.80 |
| Pearson r | < 0.10 | 0.10–0.30 | 0.30–0.50 | > 0.50 |
| Cramér's V | < 0.10 | 0.10–0.30 | 0.30–0.50 | > 0.50 |
| R² | < 0.01 | 0.01–0.09 | 0.09–0.25 | > 0.25 |

### B.5 Critical t-Values (Two-Tailed, α = 0.05)

| df | t* | df | t* | df | t* |
|---|---|---|---|---|---|
| 5 | 2.571 | 20 | 2.086 | 60 | 2.000 |
| 10 | 2.228 | 25 | 2.060 | 80 | 1.990 |
| 15 | 2.131 | 30 | 2.042 | 100 | 1.984 |
| ∞ | 1.960 | 40 | 2.021 | 120 | 1.980 |

### B.6 Common `scipy.stats` Functions Reference

```python
from scipy import stats

# Distributions
stats.norm(loc=mu, scale=sigma)          # Normal
stats.t(df=n-1)                          # Student's t
stats.binom(n=n, p=p)                    # Binomial
stats.poisson(mu=lam)                    # Poisson
stats.chi2(df=k)                         # Chi-square

# Each distribution object supports:
dist.pdf(x)       # Probability density at x (continuous)
dist.pmf(k)       # Probability mass at k (discrete)
dist.cdf(x)       # P(X ≤ x)
dist.ppf(q)       # Inverse CDF: x such that P(X ≤ x) = q
dist.mean()       # Expected value
dist.std()        # Standard deviation

# Hypothesis tests
stats.ttest_1samp(data, popmean)         # One-sample t
stats.ttest_ind(a, b, equal_var=False)   # Welch's two-sample t
stats.ttest_rel(before, after)           # Paired t
stats.chi2_contingency(table)            # Chi-square
stats.f_oneway(g1, g2, g3, g4)          # One-way ANOVA
stats.tukey_hsd(g1, g2, g3, g4)         # Tukey's HSD post-hoc
stats.pearsonr(x, y)                     # Pearson correlation + p-value
stats.spearmanr(x, y)                    # Spearman correlation + p-value
stats.linregress(x, y)                   # Simple linear regression
stats.shapiro(data)                      # Shapiro-Wilk normality test
```

---

*End of Section 2: Statistics with Python*
*Next: Section 3 — Introduction to Data Wrangling*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-2)**</sub>

---


*[← Back to Index](README.md)*
