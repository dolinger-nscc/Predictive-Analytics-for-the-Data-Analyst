# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 1: Python for Data Analysts

## Section Overview

This section introduces Python from the ground up — but not as a general programming course. Every concept, every example, and every exercise is framed around the work of a data analyst. You will not be asked to build web apps, games, or command-line tools. Instead, you will learn Python the way a data professional uses it: reading files, exploring datasets, transforming values, and writing reusable code that supports analysis.

By the end of this section, you will have the Python foundation needed to move confidently into statistical computing, data wrangling, and ultimately predictive modeling with scikit-learn.

**Prerequisites:** No prior programming experience required. Familiarity with spreadsheets (Excel or Google Sheets) is helpful but not necessary.

**Tools used in this section:**
- Python 3.x
- Anaconda (with Anaconda Navigator)
- Conda environments (one per project, managed as isolated workspaces)
- pip (for all library installation within environments)
- Jupyter Notebook / JupyterLab
- Standard library only (no external libraries yet — those are introduced in Section 2)

---

## Section Learning Objectives

By the end of Section 1, students will be able to:

1. Set up a working Python environment using Anaconda and Jupyter Notebook
2. Understand and use Python's core data types in the context of data analysis tasks
3. Write conditional logic and loops to process and filter data
4. Define and call functions to create reusable analytical code
5. Read from and write to common data file formats (CSV, plain text)
6. Recognize and handle common Python errors with confidence
7. Apply Python fundamentals directly to simple, real-world data scenarios

---

## Chapter List

---

### Chapter 1: Setting Up Your Environment

**Purpose:** Remove the technical barrier to entry. Students leave this chapter with a fully working environment and their first executed notebook.

#### 1.1 What is Python and Why Do Analysts Use It?
- Python vs. Excel: when and why to make the switch
- What Python can do that spreadsheets cannot
- A brief map of the Python data ecosystem (overview only — detail comes in later sections)
- The role of Python in the broader data analyst workflow

#### 1.2 Installing Anaconda and Setting Up Your Environment
- What Anaconda is and why it is the standard starting point for data science
- Step-by-step installation (Windows and Mac)
- What comes bundled: Python, Jupyter, Anaconda Navigator, and key libraries
- Introduction to Anaconda Navigator: the graphical interface for managing environments

**Conda Environments as Isolated Workspaces**
- The "virtual machine" mental model: each environment is a clean, self-contained project space
- Why isolation matters: preventing library conflicts across projects
- Creating and activating a named environment with `conda create` and `conda activate`
- Using `pip` inside a conda environment for library installation
- The one rule: always activate your environment before running `pip install`; never mix `conda install` and `pip install` in the same environment after setup
- Verifying your environment is active before launching Jupyter

> **Sidebar — What is Miniconda?**
> Miniconda is a minimal installer that gives you conda and Python without the full Anaconda package bundle. It is preferred by experienced developers who want lean, precisely controlled environments. If you are comfortable with the command line and want a lighter footprint, Miniconda is an excellent choice — the conda commands and pip workflow taught in this book work identically in both. For beginners, Anaconda's graphical Navigator lowers the setup barrier significantly, and we recommend starting there.

> **Appendix Reference — Windows Command Line Navigation**
> Several steps in this chapter (activating environments, launching Jupyter from a specific folder) are easier from the command line than from Navigator. If you are on Windows and unfamiliar with the terminal, see **Appendix A: Command Line Navigation for Windows** before continuing with the environment activation steps.

#### 1.3 Introduction to Jupyter Notebook
- Launching Jupyter from Anaconda Navigator and from the terminal
- Understanding the notebook interface: cells, kernel, toolbar
- The difference between code cells and markdown cells
- Running your first cell: `print("Hello, data world!")`
- Saving, renaming, and organizing notebooks

#### 1.4 Your First Data-Flavoured Script
- A short end-to-end script: load a list of numbers, compute a mean, print the result
- Reinforces why the environment setup matters: the payoff is immediate analysis

> **Forward link:** The libraries introduced briefly in 1.1 (NumPy, Pandas, scikit-learn) will become the backbone of Sections 2 through 5.

---

### Chapter 2: Python Basics — Data Types and Variables

**Purpose:** Establish the building blocks of Python, always anchored to data analyst use cases.

#### 2.1 Variables and Assignment
- What a variable is: a labelled container for data
- Naming conventions (`snake_case`, descriptive names)
- The `=` operator vs. mathematical equality
- Analogy: variables as column headers holding a single value

#### 2.2 Numeric Types: Integers and Floats
- `int` vs. `float`: when does it matter for analysis?
- Arithmetic operators: `+`, `-`, `*`, `/`, `//`, `%`, `**`
- Rounding, precision, and the analyst's concern with floating point
- Example: calculating percentage change, growth rates, ratios

#### 2.3 Strings
- Defining and working with text data
- Common string methods: `.upper()`, `.lower()`, `.strip()`, `.replace()`, `.split()`
- F-strings for formatted output (the modern, preferred approach)
- Example: cleaning a column of messy city names

#### 2.4 Booleans and Comparisons
- `True` and `False` in Python
- Comparison operators: `==`, `!=`, `<`, `>`, `<=`, `>=`
- Logical operators: `and`, `or`, `not`
- Example: flagging records that meet a condition ("sales > 10000")

#### 2.5 Type Conversion
- `int()`, `float()`, `str()`, `bool()`
- Why type mismatches cause errors in data pipelines
- The `type()` function for inspection

> **Forward link:** Understanding types here is essential for interpreting dtype errors in Pandas (Section 3) and for encoding categorical variables in scikit-learn (Section 5).

---

### Chapter 3: Collections — Storing and Organizing Data

**Purpose:** Introduce Python's core collection types with direct analogies to tabular data structures.

#### 3.1 Lists
- Creating and indexing lists
- Positive and negative indexing
- Slicing: `my_list[1:4]`
- Common list methods: `.append()`, `.extend()`, `.remove()`, `.sort()`, `.pop()`
- Example: a list of sales figures for 12 months

#### 3.2 List Operations for Data Work
- Iterating over a list with `for`
- List comprehensions: a powerful, concise pattern used throughout data science
- Using `len()`, `sum()`, `min()`, `max()` on lists
- Example: computing a manual average; filtering a list of scores above a threshold

#### 3.3 Tuples
- How tuples differ from lists (immutability)
- When and why tuples appear in data science code
- Unpacking tuples
- Example: storing (latitude, longitude) coordinate pairs

#### 3.4 Dictionaries
- Key-value pairs: the dictionary as a lookup table
- Creating, accessing, updating, and deleting entries
- `.keys()`, `.values()`, `.items()`
- Iterating over dictionaries
- Example: a dictionary mapping product codes to product names; encoding a single row of data

#### 3.5 Sets
- Unique values and membership testing
- Set operations: union, intersection, difference
- Example: finding unique categories in a column; identifying records present in one dataset but not another

> **Forward link:** Lists and dictionaries are the foundation for understanding how Pandas Series and DataFrames store data internally. List comprehensions appear constantly in data wrangling code.

---

### Chapter 4: Control Flow — Making Decisions with Data

**Purpose:** Teach conditional logic and loops as tools for data filtering, transformation, and iteration.

#### 4.1 Conditional Statements: `if`, `elif`, `else`
- Syntax and indentation (a Python essential)
- Single, two-branch, and multi-branch conditions
- Nested conditionals
- Example: classifying a customer as "low", "medium", or "high" value based on spend

#### 4.2 `for` Loops
- Iterating over lists, strings, ranges, and dictionaries
- The `range()` function
- `enumerate()` for index-value pairs
- Example: looping through a dataset and computing a running total

#### 4.3 `while` Loops
- When to use `while` vs. `for`
- Loop control: `break` and `continue`
- Avoiding infinite loops
- Example: reading data until a stop condition is met

#### 4.4 Combining Conditions and Loops
- Filtering data during iteration
- Building a result list from a loop
- Example: extracting all transactions above a threshold from a list

> **Forward link:** Explicit loops are used sparingly in professional data science code — Pandas and NumPy vectorized operations replace them. Students will appreciate those tools more having first done things "the hard way."

---

### Chapter 5: Functions — Writing Reusable Analytical Code

**Purpose:** Introduce functions as the primary tool for writing clean, repeatable, and testable analysis code.

#### 5.1 Why Functions Matter for Analysts
- The problem with copy-paste analysis
- Functions as a recipe: define once, run many times
- Analogy: a function as a custom Excel formula

#### 5.2 Defining and Calling Functions
- `def` syntax
- Parameters and arguments
- Return values with `return`
- Functions without return values

#### 5.3 Default and Keyword Arguments
- Setting default parameter values
- Calling functions with keyword arguments for clarity
- Example: a function to calculate percentage change with a default rounding precision

#### 5.4 Scope: Local vs. Global Variables
- What scope means and why it matters
- Why modifying data inside a function does not always affect outside data
- Best practices: keep functions self-contained

#### 5.5 Docstrings and Code Documentation
- Writing a docstring with `""" """`
- Why documentation matters in collaborative and long-term analysis projects
- Example: a well-documented function for computing a weighted average

#### 5.6 Lambda Functions
- The `lambda` keyword for short, anonymous functions
- When to use lambdas (and when not to)
- Example: using a lambda with `sorted()` to sort a list of dictionaries by a value

> **Forward link:** Functions are used constantly in data wrangling (`df.apply()`) and in scikit-learn custom transformers. The discipline of writing clean functions here pays dividends throughout the book.

---

### Chapter 6: Working with Files — Reading and Writing Data

**Purpose:** Connect Python to the outside world — specifically to the flat files analysts work with daily.

#### 6.1 File Paths and the Working Directory
- Absolute vs. relative paths
- How Jupyter handles the working directory
- Using `os.path` for cross-platform compatibility

#### 6.2 Reading Plain Text Files
- `open()`, `read()`, `readlines()`
- The `with` statement and why it is best practice
- Example: reading a log file and counting occurrences of a keyword

#### 6.3 Reading and Writing CSV Files
- The `csv` module: `csv.reader` and `csv.writer`
- Handling headers, delimiters, and quoting
- Example: reading a sales CSV, computing totals, and writing a summary CSV
- **Note:** This is the last time we use raw `csv` — from Section 2 onward, Pandas handles all file I/O

#### 6.4 Introduction to Error Handling
- The try / except pattern
- Common errors when reading files: `FileNotFoundError`, `ValueError`
- Writing defensive code for data pipelines
- Example: gracefully handling a missing data file

> **Forward link:** Pandas' `read_csv()` (Section 3) abstracts everything in this chapter. Students who have done it manually will understand what Pandas is doing under the hood and will debug import errors more easily.

---

### Chapter 7: Python Style and Best Practices for Data Work

**Purpose:** Establish habits that make code readable, shareable, and professional — especially important in a team or academic context.

#### 7.1 PEP 8: The Python Style Guide
- Why consistent style matters
- Key rules: indentation, line length, spacing, naming
- Tools: `flake8` and `black` (brief introduction)

#### 7.2 Commenting and Documentation
- Inline comments vs. docstrings
- What to comment and what not to comment
- Notebook markdown cells as analytical narrative

#### 7.3 Organizing a Jupyter Notebook for Analysis
- Recommended notebook structure: title, imports, data loading, exploration, analysis, conclusions
- Using markdown cells to write the story around the code
- Example: a well-organized exploratory notebook vs. a messy one

#### 7.4 Common Python Mistakes and How to Debug Them
- Reading a traceback: what the error message is actually telling you
- Common mistakes: off-by-one errors, type mismatches, undefined variables
- Using `print()` statements to inspect intermediate values
- Introduction to the Jupyter variable inspector

> **Forward link:** A well-organized notebook is the professional deliverable throughout this course. The habits built here persist through every section.

---

## Section 1 Capstone Exercise

**"My First Data Analysis in Python"**

Students receive a raw CSV file containing one year of fictional retail transaction data (provided). Using only the Python tools from Section 1 (no Pandas yet), they will:

1. Read the file using the `csv` module
2. Parse each row into a dictionary
3. Filter transactions by a condition (e.g., region, product category)
4. Compute summary statistics (total, mean, min, max) using lists and functions
5. Write a summary report to a new CSV file
6. Present findings in a well-organized Jupyter Notebook with markdown narrative

**Deliverable:** A Jupyter Notebook (.ipynb) submitted for peer review.

**Purpose:** This exercise is intentionally done without Pandas. When students meet Pandas in Section 2, they will immediately grasp what it replaces and why it is so powerful.

---

## Section 1 at a Glance

| Chapter | Key Concepts | Data Analyst Lens |
|---|---|---|
| 1 | Environment setup, Jupyter | Your daily workspace |
| 2 | Variables, types | Data values and their formats |
| 3 | Lists, dicts, sets | Rows, lookups, and unique values |
| 4 | Conditionals, loops | Filtering and iterating over records |
| 5 | Functions | Reusable analytical logic |
| 6 | File I/O, error handling | Connecting to real data |
| 7 | Style, debugging, notebooks | Professional, shareable work |

---

## Appendices

Appendices contain reference material that supports the main chapters without interrupting their flow. They are written for students who need them, not required reading for those who do not. New appendices will be added throughout the book as topics arise.

---

### Appendix A: Command Line Navigation for Windows

**Who this is for:** Windows users who are new to working in a terminal or command prompt.

**Why it matters:** Activating conda environments, launching Jupyter from a specific project folder, and running pip installs all happen at the command line. The graphical Anaconda Navigator handles some of this, but knowing the terminal gives you more control and mirrors professional workflows.

#### A.1 Opening the Terminal on Windows
- The difference between Command Prompt, PowerShell, and Anaconda Prompt
- Why we use **Anaconda Prompt** for all Python-related work in this book
- How to find and launch Anaconda Prompt from the Start Menu

#### A.2 Understanding the Prompt
- Reading the prompt: what the current path means
- How Windows paths work: drive letters, backslashes, and spaces in folder names

#### A.3 Essential Navigation Commands

| Command | What it does | Example |
|---|---|---|
| `dir` | List files and folders in the current directory | `dir` |
| `cd foldername` | Move into a folder | `cd Documents` |
| `cd ..` | Move up one level | `cd ..` |
| `cd \` | Go to the root of the drive | `cd \` |
| `cls` | Clear the terminal screen | `cls` |

#### A.4 Working with Conda from the Terminal
- `conda activate my_env` — activating a named environment
- `conda deactivate` — returning to base
- Recognising the active environment name in the prompt: `(my_env) C:\Users\...`
- `pip install libraryname` — installing a package into the active environment

#### A.5 Launching Jupyter from a Specific Folder
- Navigating to your project folder first, then running `jupyter notebook`
- Why this matters: Jupyter's working directory determines where it looks for files

> **Note for Mac and Linux users:** The commands above use Windows syntax. On Mac/Linux, replace `dir` with `ls`, use forward slashes in paths, and open Terminal instead of Anaconda Prompt. All `conda` and `pip` commands are identical across platforms.

---

*Next: Section 2 — Statistics with Python: NumPy, Pandas, and the Mathematics Behind Predictive Modeling*
