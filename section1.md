<a name="section-1"></a>

# Section 1: Python for Data Analysts

*Chapters 1–7 · Appendix A: Windows CLI Navigation*

**[← Back to Index](README.md)**

*© Patrick Scott Dolinger, 2025 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [patrick.dolinger@nscc.ca](mailto:patrick.dolinger@nscc.ca) · [dolinger.ca](https://dolinger.ca)*

---


## Chapter 1: Setting Up Your Environment

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain what Python is and describe why it is widely used in data analysis
2. Identify the key tools in the Python data science ecosystem
3. Install Anaconda and launch Anaconda Navigator
4. Create and activate a conda environment for a data analysis project
5. Install Python libraries using pip inside an active environment
6. Launch Jupyter Notebook and navigate its interface
7. Create, run, and save a Jupyter Notebook containing both code and markdown cells
8. Write and execute a short Python script that performs a basic data calculation

---

### 1.1 What Is Python and Why Do Analysts Use It?

If you have spent any time working with data in Excel or Google Sheets, you already understand the core challenge of analytical work: data is messy, questions are complex, and spreadsheets have limits. You may have hit those limits — a file too large to open, a formula too convoluted to maintain, a report that takes hours to refresh manually every week. Python was built to solve exactly these kinds of problems, and it has become the dominant language in the data analysis and data science fields for good reason.

Python is a general-purpose programming language, meaning it was designed to be readable, flexible, and applicable across many domains. But for our purposes, what matters most is what it can do for a data analyst specifically.

#### Python vs. Excel: When and Why to Make the Switch

Excel is an exceptional tool. It is visual, intuitive, and interactive, and for many everyday analytical tasks, it is the right choice. This book is not arguing that you should stop using Excel. It is arguing that you should know when Excel is not enough — and what to reach for when that moment arrives.

Here is a practical comparison:

| Task | Excel | Python |
|---|---|---|
| Opening a 5-million-row dataset | Difficult or impossible | Routine |
| Repeating the same analysis on 50 files | Manual, error-prone | Automated in seconds |
| Building a predictive model | Not possible | Core use case |
| Documenting your analytical process | Limited | Built into Jupyter Notebooks |
| Collaborating with version control | Difficult | Standard practice |
| Handling irregular, messy data | Tedious | Powerful tools available |

The decision to use Python is not about prestige or complexity for its own sake. It is about having a tool that scales with the size and sophistication of the questions you are trying to answer.

#### What Python Can Do That Spreadsheets Cannot

Beyond raw scale, Python opens capabilities that are simply not available in a spreadsheet environment:

**Automation.** A Python script can read a folder of monthly sales files, clean each one, combine them, compute summaries, and save a final report — all without you clicking anything. Run it once to build it; run it every month in seconds.

**Reproducibility.** When your analysis lives in a Python script or Jupyter Notebook, every step is documented in code. Anyone can re-run it and get the exact same result. Try explaining that about a spreadsheet with 40 nested IF formulas.

**Predictive modeling.** The entire second half of this book is built around scikit-learn, Python's flagship machine learning library. Regression, classification, clustering, model evaluation — none of this exists natively in a spreadsheet.

**Data wrangling at scale.** Merging datasets with millions of rows, reshaping wide data to long format, handling missing values systematically, parsing dates and text — Python's Pandas library handles all of this with clarity and speed.

**Visualization.** Python's visualization ecosystem (Matplotlib, Seaborn, Plotly) produces publication-quality charts and interactive dashboards that go far beyond Excel's charting capabilities.

#### A Map of the Python Data Ecosystem

As you work through this book, you will encounter a small, focused set of Python libraries. Think of them as specialist tools in a well-stocked workshop, each one designed for a specific category of work.

| Library | What it does | When you meet it |
|---|---|---|
| **NumPy** | Fast numerical computing; the foundation everything else builds on | Section 2 |
| **Pandas** | Working with tabular data: DataFrames, data cleaning, file I/O | Sections 2, 3, 4 |
| **Matplotlib** | Core plotting and visualization | Section 2 |
| **Seaborn** | Statistical visualization built on Matplotlib | Section 2 |
| **SciPy** | Statistical tests and scientific computing | Section 2 |
| **scikit-learn** | Machine learning: regression, classification, clustering, model evaluation | Section 5 |

You do not need to know these libraries yet. This table is a map of where you are going. In this first section, we work with Python alone — no external libraries — so that you understand the language before you rely on tools built on top of it.

#### The Role of Python in the Analyst's Workflow

A typical data analyst workflow looks something like this:

1. **Acquire data** — from a database, an API, a flat file, or a web source
2. **Clean and wrangle** — handle missing values, fix data types, reshape structures
3. **Explore** — compute summaries, identify patterns, visualize distributions
4. **Model** — build predictive or statistical models to answer a business question
5. **Communicate** — present findings in a clear, reproducible format

Python, particularly when combined with Jupyter Notebooks, supports every step of this workflow. By the time you finish this book, you will have used Python at each stage. This chapter gets you to the starting line.

---

### 1.2 Installing Anaconda and Setting Up Your Environment

Before you write a single line of Python, you need a working environment. This section walks you through the installation process and — equally important — introduces a disciplined way of organizing your Python projects from day one.

#### What Is Anaconda?

Anaconda is a distribution of Python specifically designed for data science. When you install Anaconda, you get:

- **Python itself** — the language
- **Conda** — a package and environment manager
- **Anaconda Navigator** — a graphical interface for managing your environments and launching tools
- **Jupyter Notebook and JupyterLab** — the interactive coding environments we use throughout this book
- **A collection of pre-installed data science libraries** — including NumPy, Pandas, Matplotlib, and SciPy

For someone new to Python, Anaconda is the right starting point because it bundles everything you need and removes the friction of installing components one by one. It is the most widely used Python distribution in academic and professional data science contexts.

> **Sidebar — What Is Miniconda?**
>
> Miniconda is a stripped-down version of Anaconda. It installs only conda and Python, without the pre-bundled libraries or the graphical Navigator. This gives you a much smaller footprint and complete control over exactly what goes into each environment.
>
> Miniconda is the preferred choice for experienced practitioners who are comfortable at the command line and who want lean, precisely configured environments. If that describes you, Miniconda is an excellent option — every conda command and pip workflow in this book works identically in Miniconda.
>
> For those new to Python, we recommend starting with full Anaconda. The Navigator's graphical interface removes one layer of complexity at a moment when there is already a lot to learn. You can always migrate to Miniconda later, and you will do so with a much better understanding of what it is actually doing.

#### Installing Anaconda on Windows

1. Open your browser and navigate to [https://www.anaconda.com/download](https://www.anaconda.com/download)
2. Click the **Download** button. The site will detect your operating system automatically. Select the Windows installer (64-bit).
3. Once the installer downloads, open it and follow the prompts:
   - Accept the license agreement
   - Choose **Just Me** for the installation type (recommended)
   - Leave the installation path at its default unless you have a specific reason to change it
   - On the Advanced Options screen, leave both checkboxes at their defaults and click **Install**
4. When installation completes, click **Finish**. You do not need to launch Anaconda Navigator immediately.
5. Verify the installation by opening **Anaconda Prompt** from the Start Menu. You should see a prompt beginning with `(base)`, indicating that the base conda environment is active.

#### Installing Anaconda on macOS

1. Navigate to [https://www.anaconda.com/download](https://www.anaconda.com/download) and download the macOS installer (.pkg file).
2. Open the downloaded `.pkg` file and follow the installation wizard.
3. When installation completes, open the **Terminal** application (found in Applications → Utilities).
4. Type `conda --version` and press Enter. You should see a version number confirming that conda is installed correctly.

> **Windows users:** If command-line steps feel unfamiliar, see **Appendix A: Command Line Navigation for Windows** before continuing. The next section involves the Anaconda Prompt, and Appendix A will make those steps much more comfortable.

---

#### Conda Environments: Your Project Workspaces

Here is one of the most important concepts in professional Python work, and one that is often skipped in introductory courses: **environment management**.

Imagine you are working on two separate data analysis projects. Project A requires version 1.3 of a certain library. Project B requires version 2.0 of the same library, and the two versions are not compatible. If you install both into the same Python installation, one of your projects will break.

This is not a hypothetical. It is a real, common, frustrating problem — and conda environments solve it completely.

**The mental model:** Think of each conda environment as its own isolated workspace, similar to a virtual machine. Each one has its own copy of Python and its own set of installed libraries, completely independent of every other environment. What you install in one environment does not affect any other.

In practice, the workflow is:

- Create one environment per project (or per course module, per client, per analysis — whatever unit makes sense to you)
- Activate that environment before starting work
- Install libraries into the active environment
- When you switch projects, switch environments

This keeps your projects clean, reproducible, and conflict-free.

#### Creating Your First Environment

We will create an environment called `data_analyst` that we will use throughout Section 1. Open **Anaconda Prompt** (Windows) or **Terminal** (Mac) and enter the following command:

```bash
conda create --name data_analyst python=3.11
```

This tells conda to create a new environment named `data_analyst` with Python version 3.11 installed. Conda will ask you to confirm by typing `y` and pressing Enter. It will then download and install Python into the new environment. This may take a minute or two.

When it finishes, you will see a message telling you how to activate the environment.

#### Activating Your Environment

Before you do anything else — before you install libraries, before you launch Jupyter — you must activate the environment you want to work in:

```bash
conda activate data_analyst
```

Your prompt will change. Instead of `(base)`, it will now show `(data_analyst)` at the beginning of the line. That prefix is your confirmation that the environment is active. Any libraries you install now will go into `data_analyst` and nowhere else.

> **The one rule of conda + pip:** Once you have created an environment and started installing libraries with pip, do not use `conda install` inside that same environment. Mixing the two package managers in the same environment can create dependency conflicts that are difficult to untangle. The workflow is: **conda creates and activates the environment; pip installs everything inside it.** Keep those roles separate and you will avoid a significant source of frustration.

#### Installing Libraries with pip

With your `data_analyst` environment active, you can install Python libraries using pip. We will not install anything beyond the standard library yet — that comes in Section 2 — but here is the pattern you will use throughout the book:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

That single command will install all the major libraries used in this book at once. **Run it now** so that your environment is ready when we need these tools in Section 2.

You will see pip download and install each library along with its dependencies. This may take several minutes depending on your internet connection.

To verify that an installation worked, you can check the installed version:

```bash
pip show numpy
```

This will print metadata about the installed package, including its version number.

#### Checking Your Environment at Any Time

If you ever want to see what is installed in your active environment:

```bash
pip list
```

This prints a full list of installed packages and their versions — useful for troubleshooting and for documenting your project's dependencies.

If you want to confirm which environment is currently active:

```bash
conda info --envs
```

This lists all your conda environments, with an asterisk next to the active one.

---

### 1.3 Introduction to Jupyter Notebook

With your environment set up, it is time to launch Jupyter Notebook — the interactive environment where all of your analysis in this book will take place.

Jupyter Notebook is a web-based application that lets you write and execute Python code in small, runnable units called cells, interspersed with text, images, and formatted notes written in Markdown. It is the closest thing the data science world has to a scientific lab notebook: code, results, and narrative all live in the same document.

#### Launching Jupyter Notebook

**Method 1: From Anaconda Navigator (recommended for beginners)**

1. Open **Anaconda Navigator** from the Start Menu (Windows) or Applications folder (Mac)
2. In the Navigator home screen, you will see tiles for Jupyter Notebook, JupyterLab, and other tools
3. Before launching, make sure the correct environment is selected. At the top of the Navigator window, there is a dropdown menu labelled **Applications on**. Change this from `base (root)` to `data_analyst`
4. Click **Launch** under Jupyter Notebook

**Method 2: From the command line (faster once you are comfortable)**

1. Open Anaconda Prompt (Windows) or Terminal (Mac)
2. Activate your environment: `conda activate data_analyst`
3. Navigate to your project folder (see Appendix A for Windows navigation help)
4. Type `jupyter notebook` and press Enter
5. Jupyter will start and automatically open in your default web browser

> **Important:** Jupyter Notebook runs in your browser, but it is not a website — it is a local application running on your own computer. No internet connection is required once it has launched, and your notebooks are saved as files on your hard drive.

#### Understanding the Jupyter Interface

When Jupyter opens, you first see the **File Browser** — a view of the files and folders in the directory you launched from. This is your working directory: the folder Jupyter will look in by default when you read or write files.

Click **New** in the top right corner and select **Python 3 (ipykernel)** to create a new notebook. The notebook opens in a new browser tab.

The notebook interface has several key components:

**The toolbar** runs across the top and contains buttons for common actions: saving, adding cells, running cells, stopping the kernel, and changing cell types.

**The menu bar** sits above the toolbar and gives access to all notebook functions.

**Cells** are the building blocks of the notebook. Each cell is an individual unit that can contain either Python code or Markdown text.

**The kernel** is the Python process running behind the scenes. When you run a code cell, the kernel executes it and returns the result. The kernel maintains state across cells — variables defined in one cell are available in later cells, as long as they have been run in order.

#### Code Cells and Markdown Cells

Every cell in a notebook is one of two types:

**Code cells** contain Python code. When you run a code cell (by pressing **Shift + Enter** or clicking the Run button), Python executes it and displays any output directly below the cell. Code cells are identified by `In [ ]:` to their left.

**Markdown cells** contain formatted text written in Markdown syntax. They render into readable prose, headings, bold text, bullet points, and more when you run them. Use Markdown cells to write explanations, document your thinking, and structure your notebook like a report.

To change a cell's type, use the dropdown in the toolbar that says "Code" — change it to "Markdown" for a text cell.

#### Your First Cell

Click on the first empty cell in your new notebook. Make sure it is a Code cell (the default). Type the following:

```python
print("Hello, data world!")
```

Press **Shift + Enter** to run the cell. You should see the text `Hello, data world!` appear directly below the cell, and the cursor will move to a new cell below.

Congratulations — you have just run your first Python code.

#### Keyboard Shortcuts Worth Knowing

Jupyter has two modes:

- **Edit mode** (green cell border): you are typing inside a cell
- **Command mode** (blue cell border): you are navigating between cells

Press **Escape** to enter command mode. Press **Enter** to return to edit mode.

| Shortcut | Action |
|---|---|
| `Shift + Enter` | Run cell, move to next |
| `Ctrl + Enter` | Run cell, stay in place |
| `A` (command mode) | Insert cell above |
| `B` (command mode) | Insert cell below |
| `M` (command mode) | Change cell to Markdown |
| `Y` (command mode) | Change cell to Code |
| `D, D` (command mode) | Delete cell |
| `Z` (command mode) | Undo cell deletion |
| `Ctrl + S` | Save notebook |

You do not need to memorize all of these now. `Shift + Enter` and `Ctrl + S` will get you through most of what you need early on.

#### Saving and Naming Your Notebook

Jupyter auto-saves notebooks periodically, but you should save manually with `Ctrl + S` (or `Cmd + S` on Mac) whenever you reach a good stopping point.

To rename your notebook, click on the title at the top of the page (it will say "Untitled" by default) and type a new name. Use descriptive, lowercase names with underscores instead of spaces — for example, `chapter1_first_notebook`.

Notebooks are saved as `.ipynb` files (short for IPython Notebook) in the folder you launched Jupyter from. You can open, move, and share them like any other file.

#### Organizing Your Work

Before going further, take a moment to set up a simple folder structure for your work in this book. A consistent structure will save you confusion later. Here is a suggested layout:

```
data_analyst_textbook/
├── section1/
│   ├── chapter1/
│   ├── chapter2/
│   └── ...
├── section2/
├── data/
│   └── (datasets used across chapters)
└── capstone/
```

Create this folder structure on your computer before launching Jupyter, then launch Jupyter from the `data_analyst_textbook` root folder so you have access to everything from the file browser.

---

### 1.4 Your First Data-Flavoured Script

Now that your environment is running and your notebook is open, let us write something that actually resembles data analysis. The goal of this section is not to teach you Python deeply — that begins in Chapter 2. The goal is to show you immediately that the environment you just set up is capable of doing real analytical work, so that the investment of getting here feels worthwhile.

We will write a short script that takes a list of monthly sales figures, computes several summary statistics, and prints a formatted report.

#### Setting Up the Notebook

In your open Jupyter Notebook, create a Markdown cell at the very top. Change the cell type to Markdown (using the dropdown in the toolbar or pressing `M` in command mode) and type:

```markdown
# Monthly Sales Summary
## Chapter 1 — First Data Script
This notebook computes basic summary statistics for a list of monthly sales figures.
```

Run the cell with **Shift + Enter**. You should see it render as formatted text with a large heading and a subheading. This is how we give a notebook structure and context — exactly the way a professional analyst would document their work.

#### The Script

Now, in the code cell below the Markdown header, type the following exactly as written. Do not worry about understanding every line yet — we will cover all of this in detail in the chapters ahead. For now, read the comments (the lines beginning with `#`) and focus on what the script is doing at a high level.

```python
# Monthly sales figures in dollars
monthly_sales = [42300, 38750, 51200, 49800, 53100, 47600,
                 61200, 58900, 45300, 52400, 63800, 71500]

# Month names, in order
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Compute summary statistics
total_sales   = sum(monthly_sales)
average_sales = total_sales / len(monthly_sales)
best_month    = max(monthly_sales)
worst_month   = min(monthly_sales)

# Find which months had the best and worst sales
best_month_name  = months[monthly_sales.index(best_month)]
worst_month_name = months[monthly_sales.index(worst_month)]

# Print a formatted report
print("=" * 40)
print("       ANNUAL SALES SUMMARY")
print("=" * 40)
print(f"Total Sales:      ${total_sales:,.2f}")
print(f"Monthly Average:  ${average_sales:,.2f}")
print(f"Best Month:       {best_month_name} (${best_month:,.2f})")
print(f"Worst Month:      {worst_month_name} (${worst_month:,.2f})")
print("=" * 40)
```

Run the cell with **Shift + Enter**. You should see the following output:

```
========================================
       ANNUAL SALES SUMMARY
========================================
Total Sales:      $636,050.00
Monthly Average:  $53,004.17
Best Month:       Dec ($71,500.00)
Worst Month:      Feb ($38,750.00)
========================================
```

#### What Just Happened?

Let us briefly walk through the structure, even before we have formally covered the concepts:

- **Lines 2–3:** We created a list of 12 numbers, one for each month of the year. A list is an ordered collection of values — think of it as a single column of data.
- **Lines 6–7:** We created a second list of month names in the same order, so we can match each number to its label.
- **Lines 10–13:** We used built-in Python functions (`sum`, `len`, `max`, `min`) to compute summary statistics from the sales list.
- **Lines 16–17:** We used the `.index()` method to find the position of the best and worst values in the sales list, then used that position to look up the corresponding month name.
- **Lines 20–28:** We used `print()` and f-strings to produce a formatted report. The `:,.2f` syntax inside the f-string formats numbers with commas and two decimal places.

Every single concept used here — lists, functions, indexing, string formatting — will be covered in depth in the chapters that follow. For now, the important thing is that you have run real analytical code in a real Python environment, and it worked.

#### A Small Challenge

Before moving on, try modifying the script to answer a slightly different question. In a new code cell, see if you can figure out how to compute the total sales for just the second half of the year (July through December). The answer is at the end of this chapter, but try it yourself first.

*Hint: Lists in Python use square brackets and index positions starting at 0. July is the 7th month, which is at position 6 in the list.*

---

### Chapter Summary

In this chapter, you:

- Learned what Python is and how it fits into the data analyst's toolkit
- Installed Anaconda and gained an understanding of the full data science environment it provides
- Created a conda environment (`data_analyst`) as an isolated workspace for your projects
- Installed the core data science libraries using pip into your active environment
- Launched Jupyter Notebook and learned to navigate its interface
- Wrote, ran, and read your first data analysis script in Python

The environment you have built in this chapter is the foundation for everything that follows. Every notebook, every dataset, every model in this book will live and run here.

---

### Key Terms

**Anaconda** — A Python distribution bundled with data science tools, libraries, and the conda package manager. The standard starting environment for data science work.

**conda** — A package and environment manager that ships with Anaconda. Used to create and manage isolated Python environments.

**conda environment** — An isolated Python workspace with its own Python installation and library set. Changes in one environment do not affect others.

**pip** — Python's standard package installer. Used inside conda environments to install libraries from the Python Package Index (PyPI).

**Jupyter Notebook** — An interactive, browser-based environment for writing and running Python code alongside formatted text, creating a combined code-and-narrative document.

**kernel** — The Python process that runs behind a Jupyter Notebook, executing code cells and maintaining variable state across them.

**Markdown** — A lightweight text formatting syntax used in Jupyter Notebook cells to create headings, bullet points, bold text, and other formatting without HTML.

**`.ipynb`** — The file extension for Jupyter Notebook files (short for IPython Notebook).

---

### Review Questions

1. What are two specific limitations of Excel that Python addresses for data analysts?
2. What is the purpose of a conda environment, and why should you create a separate one for each project?
3. Explain the "one rule" of the conda + pip workflow described in this chapter. What problem does it prevent?
4. What is the difference between a code cell and a Markdown cell in Jupyter Notebook?
5. In the sales summary script, what would happen if the `monthly_sales` list and the `months` list were in different orders? What kind of error would that introduce, and would Python catch it automatically?

---

### Exercises

**Exercise 1.1 — Environment Verification**
Open Anaconda Prompt (or Terminal), activate your `data_analyst` environment, and run the following command:
```bash
pip list
```
Identify five libraries in the output that you expect to use in this course. Write a one-sentence description of what you believe each one does, without looking them up. You will revisit these descriptions at the end of Section 2 to see how your understanding has developed.

**Exercise 1.2 — Notebook Structure Practice**
Create a new Jupyter Notebook called `exercise_1_2`. Using Markdown cells, give it the following structure:
- A title heading (H1)
- A short paragraph describing what you hope to learn from this course (2–3 sentences)
- A bulleted list of three questions you have about Python or data analysis

Then, below the Markdown content, add a code cell that prints your name and today's date using `print()`. Run all cells and save the notebook.

**Exercise 1.3 — Modifying the Sales Script**
Return to your Chapter 1 notebook. Below the original sales summary script, add a new code cell and modify the analysis to:
- Compute the total sales for the first half of the year (January–June)
- Compute the total sales for the second half of the year (July–December)
- Print both totals and the difference between them

Format the output clearly with labels, as was done in the original script.

**Exercise 1.4 — Exploring the Notebook Interface**
In a new notebook, practice the following operations:
- Add a cell above an existing cell using a keyboard shortcut
- Change a code cell to Markdown and back to code
- Delete a cell and undo the deletion
- Run all cells in the notebook using the **Cell** menu → **Run All**

Write a Markdown cell in the same notebook documenting the keyboard shortcuts you used.

---

### Challenge Problem

**Exercise 1.5 — Extending the Sales Analysis**

Using only the Python concepts shown in this chapter (no new concepts required, though you are welcome to experiment), extend the monthly sales script to:

1. Create a third list called `targets` containing a monthly sales target for each month. You can make up realistic numbers.
2. For each month, compute whether actual sales were above or below target.
3. Count how many months met or exceeded their target.
4. Print a final line in the report showing: `Months on target: X of 12`

This problem requires you to work with two lists simultaneously, which is a common pattern in data analysis. There is more than one way to solve it. Focus on making it work before making it elegant.

---

### Answer to the In-Chapter Challenge

**Computing second-half sales:**

```python
# Months July through December are at index positions 6 through 11
second_half_sales = monthly_sales[6:12]
second_half_total = sum(second_half_sales)
print(f"Second Half Total: ${second_half_total:,.2f}")
```

Output:
```
Second Half Total: $353,100.00
```

The `[6:12]` syntax is called a **slice**. It extracts a portion of a list from position 6 up to (but not including) position 12. We will cover slicing in full in Chapter 3.

---

> **Looking Ahead:** In Chapter 2, we will move from running scripts to understanding them. We will examine Python's core data types — numbers, text, and boolean values — and learn how Python stores and manipulates each one. Every data type you encounter will be connected directly to the kinds of values you work with as an analyst: prices, categories, dates, flags, and identifiers.

---

*Chapter 1 of 7 — Section 1: Python for Data Analysts*
*Next: Chapter 2 — Python Basics: Data Types and Variables*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-1)**</sub>

---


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



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-1)**</sub>

---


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



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-1)**</sub>

---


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



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-1)**</sub>

---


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



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-1)**</sub>

---


## Chapter 6: Working with Files — Reading and Writing Data

### Learning Objectives

By the end of this chapter, you will be able to:

1. Distinguish between absolute and relative file paths and construct both correctly
2. Use the `os` and `os.path` modules to write cross-platform file handling code
3. Read plain text files using `open()`, `read()`, and `readlines()` with the `with` statement
4. Read structured CSV files using the `csv` module and parse rows into dictionaries
5. Write data to CSV files using `csv.writer` and `csv.DictWriter`
6. Handle file-related errors gracefully using `try`/`except`
7. Build a complete file-based data pipeline: read, process, and write
8. Explain what Pandas `read_csv()` is doing under the hood

---

### Introduction

Every piece of analytical work described in this book so far has used data defined directly in code — lists, dictionaries, and variables typed into a notebook cell. That is useful for learning, but it is not how real analysis works.

Real data lives in files. A database export lands in your downloads folder as a `.csv`. A client sends a tab-delimited text file. An automated system produces daily log files that need to be parsed and summarized. An analysis you complete today needs to be saved so it can be shared, reviewed, and rerun next month.

This chapter connects your Python skills to the file system. You will learn to open files, read their contents, process the data with everything you have learned in Chapters 1 through 5, and write results back out — all in pure Python, using only the standard library.

There is a deliberate reason for doing this the hard way first. In Section 3, Pandas will read an entire CSV file into a DataFrame with a single line: `pd.read_csv("sales.csv")`. That line handles encoding, headers, data types, missing values, and dozens of edge cases automatically. Students who have never read a CSV manually often treat it as magic — they cannot diagnose problems, cannot explain what went wrong, and cannot adapt when the file format deviates from expectation.

After this chapter, you will understand exactly what `pd.read_csv()` is doing. You will know what a header row is, why delimiters matter, what quoting is for, and why some imports fail. That understanding will make you a significantly better analyst when working with Pandas.

---

### 6.1 File Paths and the Working Directory

Before you can open a file in Python, you need to tell Python where to find it. This requires understanding how file paths work — a concept that trips up many beginners because it depends on both the operating system and the current state of the Python session.

#### What Is a File Path?

A file path is the address of a file on your computer's file system. It describes the sequence of folders (directories) that Python must navigate to reach the file.

There are two kinds of paths:

**Absolute paths** start from the root of the file system and specify the complete location of a file, regardless of where your Python session is currently running:

```
# Windows absolute path
C:\Users\patrick\Documents\analysis\sales_data.csv

# Mac / Linux absolute path
/home/patrick/Documents/analysis/sales_data.csv
```

**Relative paths** are relative to the **current working directory** — the folder that Python is currently "standing in." If your working directory is `C:\Users\patrick\Documents\analysis\`, then the relative path to `sales_data.csv` in that folder is simply:

```
sales_data.csv
```

And the relative path to a file one level up would be:

```
../other_folder/another_file.csv
```

The `..` means "go up one level."

#### The Working Directory in Jupyter

When you launch Jupyter Notebook from a specific folder (as recommended in Chapter 1), that folder becomes your working directory. Any relative paths you use in your notebook are interpreted relative to that folder.

You can check your current working directory at any time:

```python
import os

cwd = os.getcwd()
print(cwd)
# Example output: /home/patrick/Documents/data_analyst_textbook/section1
```

And you can list the files in the current directory:

```python
files = os.listdir(".")    # "." means "current directory"
print(files)
# ['chapter1.ipynb', 'chapter2.ipynb', 'data', 'outputs']
```

#### Cross-Platform Path Handling with `os.path`

Windows uses backslashes (`\`) as path separators, while Mac and Linux use forward slashes (`/`). Hardcoding a Windows-style path into your script means it will break on Mac, and vice versa.

The `os.path` module solves this by constructing paths in a way that is appropriate for whatever operating system the code is running on:

```python
import os

# Build a path that works on any OS
data_folder  = "data"
filename     = "sales_2024.csv"
filepath     = os.path.join(data_folder, filename)

print(filepath)
# On Windows:  data\sales_2024.csv
# On Mac/Linux: data/sales_2024.csv
```

`os.path.join()` is the correct way to build file paths in any Python code that might be shared or run on different systems. Avoid constructing paths by concatenating strings with `"/" + filename` or `"\\" + filename`.

Other useful `os.path` functions:

```python
filepath = os.path.join("data", "sales_2024.csv")

# Check if a file exists before trying to open it
print(os.path.exists(filepath))      # True or False

# Split path into directory and filename
directory, filename = os.path.split(filepath)
print(directory)    # "data"
print(filename)     # "sales_2024.csv"

# Get just the file extension
name, ext = os.path.splitext(filename)
print(name)    # "sales_2024"
print(ext)     # ".csv"

# Get the absolute path from a relative one
print(os.path.abspath(filepath))
# /home/patrick/Documents/data_analyst_textbook/section1/data/sales_2024.csv
```

#### Creating Directories

Sometimes your script needs to create an output folder before writing files into it. The `os.makedirs()` function does this, including creating any intermediate directories that do not exist:

```python
output_dir = os.path.join("outputs", "reports", "2024")

# exist_ok=True prevents an error if the directory already exists
os.makedirs(output_dir, exist_ok=True)
```

This is a pattern you will use frequently when building automated reporting pipelines.

#### Recommended Folder Structure for This Chapter

For the examples in this chapter, set up the following folder structure inside your `section1` folder:

```
section1/
├── chapter6/
│   ├── chapter6_notebook.ipynb
│   ├── data/
│   │   ├── sales_log.txt
│   │   └── sales_2024.csv
│   └── outputs/
```

All examples will use relative paths from the `chapter6/` working directory.

---

### 6.2 Reading Plain Text Files

The most fundamental file operation in Python is opening a plain text file and reading its contents. Even if most of your data arrives as CSV, understanding how Python reads text files gives you the foundation to parse any structured format.

#### The `open()` Function

`open()` opens a file and returns a **file object** that you can read from or write to. Its two most important parameters are the path and the **mode**:

| Mode | Meaning |
|---|---|
| `"r"` | Read (default). File must exist. |
| `"w"` | Write. Creates the file if it doesn't exist; overwrites if it does. |
| `"a"` | Append. Creates if it doesn't exist; adds to the end if it does. |
| `"r+"` | Read and write. File must exist. |

```python
# Open a file for reading
file = open("data/sales_log.txt", "r")
content = file.read()
file.close()    # Always close the file when done
```

The `file.close()` call is essential. Open files consume system resources and lock the file from other processes. Forgetting to close a file is a common beginner mistake that can cause subtle problems in long-running scripts.

#### The `with` Statement

The `with` statement is Python's solution to the close-the-file problem. It opens a file, executes the indented block, and then automatically closes the file when the block exits — whether it exits normally or because an exception was raised.

```python
# The preferred pattern — file is automatically closed
with open("data/sales_log.txt", "r") as file:
    content = file.read()

# file is now closed — you can still use 'content'
print(type(content))    # <class 'str'>
print(len(content))     # Number of characters in the file
```

Always use `with open(...)` rather than bare `open()`. It is cleaner, safer, and the universal standard in Python code.

#### Encoding

Text files have an **encoding** — a specification of how characters are stored as bytes. The default encoding varies by operating system (UTF-8 on Mac/Linux, often Windows-1252 on Windows). Always specify the encoding explicitly to avoid surprises when sharing code:

```python
with open("data/sales_log.txt", "r", encoding="utf-8") as file:
    content = file.read()
```

`utf-8` is the standard encoding for data files in modern data science workflows. If you encounter a file that raises a `UnicodeDecodeError`, try `encoding="latin-1"` or `encoding="cp1252"` — common alternatives for older Windows-generated files.

#### Reading Methods

Three methods cover most file reading needs:

**`.read()`** — reads the entire file as a single string:

```python
with open("data/sales_log.txt", "r", encoding="utf-8") as file:
    content = file.read()

print(content[:200])    # Print the first 200 characters
```

**`.readlines()`** — reads all lines into a list, with the newline character `\n` included at the end of each line:

```python
with open("data/sales_log.txt", "r", encoding="utf-8") as file:
    lines = file.readlines()

print(f"Total lines: {len(lines)}")
print(lines[0])    # First line, including trailing \n
```

**Iterating line by line** — the most memory-efficient approach for large files, reads one line at a time without loading the entire file into memory:

```python
with open("data/sales_log.txt", "r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()    # Remove leading/trailing whitespace including \n
        if line:               # Skip empty lines
            print(line)
```

For most analytical tasks, iterating line by line is the right default. It works on files of any size without risk of running out of memory.

#### A Practical Example: Parsing a Log File

Suppose a system generates a daily transaction log in the following format:

```
2024-01-15 | TXN-1001 | East | 4800.00 | Complete
2024-01-15 | TXN-1002 | West | 3200.00 | Complete
2024-01-15 | TXN-1003 | East | 7100.00 | Pending
2024-01-15 | TXN-1004 | North | 1950.00 | Complete
2024-01-16 | TXN-1005 | East | 9200.00 | Complete
2024-01-16 | TXN-1006 | South | 8800.00 | Cancelled
2024-01-16 | TXN-1007 | West | 5600.00 | Complete
```

Here is a function that parses this file, filters to complete transactions, and returns a list of dictionaries:

```python
import os

def parse_transaction_log(filepath, status_filter="Complete"):
    """
    Parse a pipe-delimited transaction log file.

    Parameters
    ----------
    filepath : str
        Path to the log file.
    status_filter : str, optional
        Only include transactions with this status. Default is 'Complete'.

    Returns
    -------
    list of dict
        Parsed transaction records matching the status filter.

    Raises
    ------
    FileNotFoundError
        If the file does not exist at the given path.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Log file not found: {filepath}")

    records = []
    fields  = ["date", "transaction_id", "region", "amount", "status"]

    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue    # Skip blank lines

            parts = [part.strip() for part in line.split("|")]

            if len(parts) != len(fields):
                print(f"Warning: skipping malformed line: {line}")
                continue

            record = dict(zip(fields, parts))
            record["amount"] = float(record["amount"])

            if record["status"] == status_filter:
                records.append(record)

    return records


transactions = parse_transaction_log("data/sales_log.txt")
print(f"Complete transactions loaded: {len(transactions)}")

total = sum(t["amount"] for t in transactions)
print(f"Total revenue: ${total:,.2f}")
```

This function applies everything from Chapters 2 through 5: string methods, type conversion, list comprehensions, `zip()`, dictionary construction, and a docstring with error validation. It also previews what Pandas `read_csv()` does when it parses a delimited file — the logic is the same, just dramatically more robust.

---

### 6.3 Reading and Writing CSV Files

The CSV (Comma-Separated Values) format is the most common data exchange format in the analytical world. Almost every database, spreadsheet application, and reporting tool can export to CSV, which makes it the universal language of tabular data.

Python's standard library includes the `csv` module, which handles the complexity of parsing CSV correctly — including quoted fields that contain commas, fields with embedded newlines, and various delimiter conventions.

#### Reading a CSV File with `csv.reader`

Suppose you have a file `sales_2024.csv` with the following contents:

```
transaction_id,date,region,product,quantity,unit_price,status
TXN-1001,2024-01-15,East,Laptop,3,1299.99,Complete
TXN-1002,2024-01-15,West,Monitor,5,449.99,Complete
TXN-1003,2024-01-16,East,Laptop,1,1299.99,Pending
TXN-1004,2024-01-16,North,Keyboard,10,89.99,Complete
TXN-1005,2024-01-17,East,Monitor,2,449.99,Complete
TXN-1006,2024-01-17,South,Laptop,4,1299.99,Cancelled
TXN-1007,2024-01-18,West,Keyboard,8,89.99,Complete
```

Here is how to read it with `csv.reader`:

```python
import csv

with open("data/sales_2024.csv", "r", encoding="utf-8", newline="") as file:
    reader = csv.reader(file)

    header = next(reader)    # Read the first row as the header
    print(f"Columns: {header}")

    rows = []
    for row in reader:
        rows.append(row)

print(f"Data rows loaded: {len(rows)}")
print(f"First row: {rows[0]}")
```

> **The `newline=""` parameter:** When opening a file for CSV reading or writing, always pass `newline=""` to the `open()` call. This prevents Python from translating newline characters, which can cause the `csv` module to misread files that were created on a different operating system.

`csv.reader` returns each row as a **list of strings**. The values are not automatically converted to their appropriate types — every field arrives as a string, just as it appeared in the file. Type conversion is your responsibility.

#### Reading a CSV with `csv.DictReader`

`csv.DictReader` is almost always preferable to `csv.reader` for data analysis work. It reads the header row automatically and returns each subsequent row as a dictionary, with column names as keys:

```python
import csv

def load_sales_csv(filepath):
    """
    Load a sales CSV file into a list of dictionaries with type conversion.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    list of dict
        Parsed sales records with numeric fields converted.
    """
    records = []

    with open(filepath, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            # Type conversion — everything arrives as a string
            record = {
                "transaction_id": row["transaction_id"],
                "date":           row["date"],
                "region":         row["region"].strip(),
                "product":        row["product"].strip(),
                "quantity":       int(row["quantity"]),
                "unit_price":     float(row["unit_price"]),
                "status":         row["status"].strip(),
            }
            record["revenue"] = record["quantity"] * record["unit_price"]
            records.append(record)

    return records


sales = load_sales_csv("data/sales_2024.csv")

print(f"Records loaded: {len(sales)}")
print(f"\nSample record:")
for key, value in sales[0].items():
    print(f"  {key:<16} {value}")
```

Output:
```
Records loaded: 7

Sample record:
  transaction_id   TXN-1001
  date             2024-01-15
  region           East
  product          Laptop
  quantity         3
  unit_price       1299.99
  status           Complete
  revenue          3899.97
```

This is the pattern that `pd.read_csv()` replaces in Section 3 — but the structure it produces (a list of row-dictionaries) is exactly what Pandas stores internally in its DataFrame.

#### Handling Different Delimiters

Not all "CSV" files use commas. Tab-delimited files (`.tsv` or `.txt`) and pipe-delimited files are common in analytics environments. The `csv` module handles them with the `delimiter` parameter:

```python
# Tab-delimited file
with open("data/sales_tab.tsv", "r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file, delimiter="\t")
    for row in reader:
        print(row)

# Pipe-delimited file
with open("data/sales_pipe.txt", "r", encoding="utf-8", newline="") as file:
    reader = csv.DictReader(file, delimiter="|")
    for row in reader:
        print(row)
```

#### Writing a CSV File with `csv.writer`

`csv.writer` writes rows to a CSV file, handling quoting and delimiter escaping automatically:

```python
import csv

# Data to write
summary_rows = [
    ["Region", "Transactions", "Total Revenue", "Average Revenue"],
    ["East",   3,              5549.95,          1849.98],
    ["West",   2,              2959.91,          1479.96],
    ["North",  1,               899.90,           899.90],
]

with open("outputs/regional_summary.csv", "w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerows(summary_rows)    # Write all rows at once

print("Summary written to outputs/regional_summary.csv")
```

#### Writing with `csv.DictWriter`

When your data is already in dictionary format, `csv.DictWriter` is cleaner — you specify the field names and it handles alignment automatically:

```python
import csv
import os

def write_summary_csv(records, output_path, fields):
    """
    Write a list of dictionaries to a CSV file.

    Parameters
    ----------
    records : list of dict
        The data to write. Each dict must contain all keys in `fields`.
    output_path : str
        Path to the output file.
    fields : list of str
        Column names, in the order they should appear in the output.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields,
                                extrasaction="ignore")
        writer.writeheader()          # Write the column name row
        writer.writerows(records)     # Write all data rows


# Build a regional summary from the loaded sales data
def build_regional_summary(sales):
    """Aggregate sales data by region."""
    summary = {}
    for record in sales:
        if record["status"] != "Complete":
            continue
        region = record["region"]
        if region not in summary:
            summary[region] = {"region": region, "count": 0, "total_revenue": 0.0}
        summary[region]["count"]         += 1
        summary[region]["total_revenue"] += record["revenue"]

    # Compute average and round totals
    for region_data in summary.values():
        region_data["avg_revenue"] = round(
            region_data["total_revenue"] / region_data["count"], 2
        )
        region_data["total_revenue"] = round(region_data["total_revenue"], 2)

    return list(summary.values())


sales   = load_sales_csv("data/sales_2024.csv")
summary = build_regional_summary(sales)

output_fields = ["region", "count", "total_revenue", "avg_revenue"]
write_summary_csv(summary, "outputs/regional_summary.csv", output_fields)

print("Written records:")
for row in summary:
    print(f"  {row['region']:<10} "
          f"Count: {row['count']}  "
          f"Total: ${row['total_revenue']:,.2f}  "
          f"Avg: ${row['avg_revenue']:,.2f}")
```

Output:
```
Written records:
  East       Count: 3  Total: $5,549.95  Avg: $1,849.98
  West       Count: 2  Total: $2,959.91  Avg: $1,479.96
  North      Count: 1  Total: $899.90    Avg: $899.90
```

The `extrasaction="ignore"` parameter tells `DictWriter` to silently skip any dictionary keys that are not in the `fieldnames` list. This is useful when your records contain more fields than you want to write.

---

### 6.4 Introduction to Error Handling

Everything in this chapter assumes the file exists, has the expected format, and contains clean data. In practice, none of those assumptions are guaranteed. Files get moved, renamed, or deleted. Formats change without warning. Values that should be numbers contain text. Encoding mismatches cause characters to render as garbage.

**Error handling** is the practice of anticipating these problems and writing code that responds to them gracefully rather than crashing.

#### Python Exceptions

When Python encounters a problem it cannot recover from, it raises an **exception** — a signal that something went wrong. If the exception is not handled, Python prints a traceback and stops execution.

The exceptions you will encounter most often in file handling work:

| Exception | Cause |
|---|---|
| `FileNotFoundError` | The file path does not exist |
| `PermissionError` | The file exists but cannot be opened (access denied) |
| `UnicodeDecodeError` | The file's encoding does not match the specified encoding |
| `ValueError` | A string value cannot be converted to the expected type |
| `KeyError` | A dictionary key (e.g., a CSV column name) does not exist |
| `IsADirectoryError` | A directory path was given where a file path was expected |

#### The `try` / `except` Pattern

The `try`/`except` block lets you attempt an operation and specify what to do if it fails:

```python
try:
    # Attempt this code
    with open("data/sales_2024.csv", "r", encoding="utf-8") as file:
        content = file.read()
    print("File loaded successfully.")

except FileNotFoundError:
    print("Error: The file was not found. Check the path and try again.")

except PermissionError:
    print("Error: Permission denied. The file may be open in another program.")
```

You can catch multiple exception types, either with separate `except` clauses (to handle them differently) or together in a tuple (to handle them the same way):

```python
try:
    with open("data/sales_2024.csv", "r", encoding="utf-8") as file:
        content = file.read()

except (FileNotFoundError, PermissionError) as error:
    print(f"Could not open file: {error}")
```

The `as error` clause captures the exception object, which contains a descriptive error message you can include in your output.

#### `else` and `finally`

`try`/`except` blocks can include two additional optional clauses:

- **`else`** — runs only if the `try` block succeeded without raising an exception
- **`finally`** — runs always, whether or not an exception was raised, typically used for cleanup

```python
try:
    with open("data/sales_2024.csv", "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        records = list(reader)

except FileNotFoundError:
    print("File not found.")
    records = []

except UnicodeDecodeError:
    print("Encoding error — try opening with encoding='latin-1'.")
    records = []

else:
    print(f"Successfully loaded {len(records)} records.")

finally:
    print("File operation complete.")    # Always runs
```

In most data pipelines, `else` is more useful than `finally` — it lets you execute code that depends on successful file loading only when loading actually succeeded.

#### Handling Type Conversion Errors

A common scenario: you are converting a CSV column to a numeric type, but one or more values are missing or malformed:

```python
def safe_float(value, default=None):
    """
    Convert a value to float, returning a default if conversion fails.

    Parameters
    ----------
    value : str or any
        The value to convert.
    default : float or None, optional
        Value to return if conversion fails. Default is None.

    Returns
    -------
    float or None
    """
    try:
        return float(str(value).replace(",", "").replace("$", "").strip())
    except (ValueError, TypeError):
        return default


print(safe_float("1299.99"))     # 1299.99
print(safe_float("$1,299.99"))   # 1299.99
print(safe_float("N/A"))         # None
print(safe_float(""))            # None
print(safe_float(None))          # None
```

This pattern — a safe conversion function that returns a sentinel value instead of crashing — is one of the most useful building blocks in real-world data pipelines. You will encounter the equivalent in Pandas as `pd.to_numeric(series, errors="coerce")`, which converts non-numeric values to `NaN` rather than raising an error.

#### Building a Robust File Loading Function

Here is a complete, production-quality CSV loading function that incorporates everything in this chapter:

```python
import csv
import os

def load_csv_safe(filepath, required_columns=None, encoding="utf-8"):
    """
    Load a CSV file into a list of dictionaries with comprehensive error handling.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    required_columns : list of str, optional
        Column names that must be present. Raises ValueError if any are missing.
    encoding : str, optional
        File encoding. Default is 'utf-8'.

    Returns
    -------
    list of dict
        Parsed records, or an empty list if loading fails.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If required columns are missing from the file.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"File not found: '{filepath}'\n"
            f"Current working directory: {os.getcwd()}"
        )

    records = []

    try:
        with open(filepath, "r", encoding=encoding, newline="") as file:
            reader = csv.DictReader(file)

            # Validate required columns
            if required_columns:
                actual_columns = set(reader.fieldnames or [])
                missing = set(required_columns) - actual_columns
                if missing:
                    raise ValueError(
                        f"Missing required columns: {sorted(missing)}\n"
                        f"Columns found: {sorted(actual_columns)}"
                    )

            for line_number, row in enumerate(reader, start=2):
                records.append(dict(row))

    except UnicodeDecodeError:
        print(f"Encoding error reading '{filepath}'.")
        print(f"Try: load_csv_safe(filepath, encoding='latin-1')")
        return []

    print(f"Loaded {len(records):,} records from '{os.path.basename(filepath)}'")
    return records


# Usage
try:
    sales = load_csv_safe(
        filepath="data/sales_2024.csv",
        required_columns=["transaction_id", "region", "unit_price", "quantity"]
    )
except (FileNotFoundError, ValueError) as error:
    print(f"Loading failed: {error}")
    sales = []

print(f"Records available for analysis: {len(sales)}")
```

This function will be the last raw file-loading code you write in this book. From Section 2 onward, `pd.read_csv()` handles this role — but it accepts the same kinds of parameters (`encoding`, column validation via `usecols`, type coercion via `dtype`) for the same reasons.

#### A Complete File Pipeline

Pulling together everything in this chapter, here is a complete pipeline that reads raw sales data, processes it, and writes a cleaned summary:

```python
import csv
import os

# ---- Configuration ----
INPUT_FILE   = os.path.join("data",    "sales_2024.csv")
OUTPUT_FILE  = os.path.join("outputs", "sales_summary.csv")
STATUS_FILTER = "Complete"

# ---- Step 1: Load raw data ----
try:
    raw_records = load_csv_safe(
        INPUT_FILE,
        required_columns=["transaction_id", "region", "product",
                          "quantity", "unit_price", "status"]
    )
except (FileNotFoundError, ValueError) as error:
    print(f"Pipeline failed at load step: {error}")
    raw_records = []

# ---- Step 2: Process and enrich ----
processed = []
skipped   = 0

for row in raw_records:
    quantity   = safe_float(row.get("quantity"),   default=None)
    unit_price = safe_float(row.get("unit_price"), default=None)

    if quantity is None or unit_price is None:
        skipped += 1
        continue

    if row.get("status", "").strip() != STATUS_FILTER:
        continue

    record = {
        "transaction_id": row["transaction_id"],
        "date":           row["date"],
        "region":         row["region"].strip().title(),
        "product":        row["product"].strip().title(),
        "quantity":       int(quantity),
        "unit_price":     unit_price,
        "revenue":        round(quantity * unit_price, 2),
        "status":         row["status"].strip(),
    }
    processed.append(record)

print(f"Processed: {len(processed)} records  |  Skipped: {skipped}")

# ---- Step 3: Aggregate by region ----
summary = {}
for record in processed:
    region = record["region"]
    if region not in summary:
        summary[region] = {
            "region":        region,
            "transactions":  0,
            "total_revenue": 0.0,
            "units_sold":    0,
        }
    summary[region]["transactions"]  += 1
    summary[region]["total_revenue"] += record["revenue"]
    summary[region]["units_sold"]    += record["quantity"]

for row in summary.values():
    row["avg_revenue"]    = round(row["total_revenue"] / row["transactions"], 2)
    row["total_revenue"]  = round(row["total_revenue"], 2)

# ---- Step 4: Write output ----
output_fields = ["region", "transactions", "units_sold",
                 "total_revenue", "avg_revenue"]
write_summary_csv(
    records=list(summary.values()),
    output_path=OUTPUT_FILE,
    fields=output_fields
)

# ---- Step 5: Print report ----
print(f"\n{'='*60}")
print(f"  SALES SUMMARY — Complete Transactions Only")
print(f"{'='*60}")
print(f"{'Region':<12} {'Txns':>6} {'Units':>7} "
      f"{'Total Rev':>14} {'Avg Rev':>12}")
print(f"{'-'*60}")

for row in sorted(summary.values(),
                  key=lambda x: x["total_revenue"],
                  reverse=True):
    print(f"{row['region']:<12} {row['transactions']:>6} "
          f"{row['units_sold']:>7} "
          f"${row['total_revenue']:>12,.2f} "
          f"${row['avg_revenue']:>10,.2f}")

print(f"{'='*60}")
print(f"\nOutput saved to: {OUTPUT_FILE}")
```

This pipeline — load safely, validate, clean, enrich, aggregate, write, report — is the template you will follow throughout this book. In Section 3, each of these steps collapses into one or two Pandas operations. In Section 5, it becomes a scikit-learn pipeline. The shape stays the same; the tools become more powerful.

---

### Chapter Summary

In this chapter, you connected Python to the file system — the entry point for all real analytical work:

- **File paths** are either absolute (from the root) or relative (from the current working directory). Use `os.path.join()` to construct paths that work on any operating system.
- **Plain text files** are read with `open()` inside a `with` block. Always specify the encoding explicitly (`encoding="utf-8"`). Read line by line for memory efficiency; use `.read()` for small files where the full content is needed at once.
- **CSV files** are read with `csv.DictReader` (which returns rows as dictionaries keyed by column name) and written with `csv.DictWriter`. Always pass `newline=""` when opening files for CSV operations.
- **Error handling** with `try`/`except` makes pipelines robust to missing files, permission errors, encoding problems, and malformed data. Write safe conversion functions that return sentinel values instead of crashing on bad input.
- **The complete pipeline** — load, validate, clean, enrich, aggregate, write, report — is the template that persists across this entire book, regardless of whether the tools are raw Python, Pandas, or scikit-learn.

The most important forward link in this chapter is to `pd.read_csv()`. Having done it manually, you now understand every decision that function makes on your behalf: delimiter handling, header detection, type inference, encoding specification, and missing value treatment. That understanding will make you a far more effective Pandas user from day one.

---

### Key Terms

**Absolute path** — A file path that starts from the root of the file system and fully specifies a file's location, regardless of the current working directory.

**Relative path** — A file path interpreted relative to the current working directory.

**Working directory** — The folder that Python is currently "standing in," used as the starting point for relative paths.

**`os.path.join()`** — A function that constructs a file path from components using the correct separator for the current operating system.

**`open()`** — Python's built-in function for opening a file and returning a file object for reading or writing.

**`with` statement** — A context manager that automatically closes a file (or releases any other resource) when the indented block exits, regardless of whether an exception occurred.

**Encoding** — The specification of how characters are stored as bytes in a text file. UTF-8 is the standard for modern data science workflows.

**`csv.DictReader`** — A CSV reading class that returns each row as a dictionary with column names as keys.

**`csv.DictWriter`** — A CSV writing class that accepts dictionaries and writes them as rows, aligned to a specified list of field names.

**Exception** — A signal raised by Python when it encounters a problem it cannot recover from automatically.

**`try`/`except`** — A control flow structure that attempts a block of code and catches specific exceptions if they occur.

**`FileNotFoundError`** — An exception raised when a file path does not exist.

**`ValueError`** — An exception raised when a value has the correct type but cannot be used in the requested operation (e.g., converting `"N/A"` to a float).

**Sentinel value** — A special value (such as `None`) returned by a function to signal that a normal result could not be produced.

---

### Review Questions

1. What is the difference between an absolute path and a relative path? Give one example of each for the same file.
2. Why is the `with` statement preferred over manually calling `file.close()`? What problem does it solve?
3. What does `newline=""` do when passed to `open()` for CSV operations? What can go wrong if you omit it?
4. What is the difference between `csv.reader` and `csv.DictReader`? In what situations would you prefer each?
5. A CSV column named `"unit_price"` contains the value `"N/A"` for some rows. Your script calls `float(row["unit_price"])` inside a loop. What exception will be raised, and how would you handle it?
6. Explain what `pd.read_csv()` does that the manual CSV reading approach in this chapter does not do automatically. Name at least three things.

---

### Exercises

**Exercise 6.1 — Path Construction**

Without running the code first, predict the output of the following on both Windows and Mac/Linux:

```python
import os
path = os.path.join("data", "2024", "Q1", "sales.csv")
print(path)
print(os.path.dirname(path))
print(os.path.basename(path))
print(os.path.splitext(os.path.basename(path)))
```

Then run it and verify. Write a short paragraph explaining why `os.path.join()` is preferred over string concatenation for building paths.

**Exercise 6.2 — Reading and Counting**

Create a plain text file called `transactions.txt` with at least 15 lines in the following format (pipe-delimited, with a mix of statuses):

```
TXN-1001 | 2024-01-15 | East | 4800.00 | Complete
TXN-1002 | 2024-01-15 | West | 3200.00 | Pending
...
```

Write a function called `count_by_status` that reads this file and returns a dictionary mapping each status to its count. Call the function and print the results.

**Exercise 6.3 — CSV Round-Trip**

Write two functions:

1. `load_products(filepath)` — loads a CSV file of product data (columns: `product_id`, `name`, `category`, `unit_price`, `stock_qty`) into a list of dictionaries with appropriate type conversion
2. `write_low_stock_report(products, threshold, output_path)` — filters products with `stock_qty` below the threshold and writes them to a new CSV file, adding a computed `inventory_value` field (`unit_price × stock_qty`)

Create a sample CSV file, run both functions, and verify the output file contains the correct records.

**Exercise 6.4 — Error Handling Practice**

Write a function called `safe_load_csv` that:
- Accepts a file path and an optional list of required column names
- Handles `FileNotFoundError`, `PermissionError`, `UnicodeDecodeError`, and `ValueError` with distinct, informative error messages
- Returns the loaded records on success and an empty list on any failure
- Prints a summary line on success: `"Loaded N records from filename.csv"`

Test it by deliberately triggering each error type: wrong path, a file with missing columns, a file with wrong encoding, and a file with a non-numeric value in a column you try to convert.

**Exercise 6.5 — Full Pipeline**

Build a complete file pipeline with the following steps:

1. **Input:** A CSV file of employee expense reports (`employee`, `department`, `category`, `amount`, `approved`)
2. **Load:** Read the file using `load_csv_safe()` (or your own equivalent), with required column validation
3. **Clean:** Strip whitespace from string fields; convert `amount` to float using `safe_float()`; convert `approved` to boolean (`"True"` → `True`)
4. **Filter:** Keep only approved expenses
5. **Aggregate:** Total expenses by department and by category
6. **Write:** Save both summaries to separate CSV files in an `outputs/` folder
7. **Report:** Print a formatted summary to the screen

Make up reasonable data for the input file (at least 15 records across at least 3 departments and 4 categories).

---

### Challenge Problem

**Exercise 6.6 — Multi-File Aggregation**

In real analytical environments, data arrives as multiple files — one per month, one per region, one per source system. Write a pipeline that:

1. Reads all `.csv` files from a `data/monthly/` folder using `os.listdir()` and a filter for the `.csv` extension
2. Loads each file using your safe loading function, skipping any files that fail to load
3. Combines all records into a single list, adding a `source_file` field to each record indicating which file it came from
4. Deduplicates records by `transaction_id` (keep the first occurrence if duplicates exist)
5. Produces a combined summary CSV and a summary printed to the screen showing: total files processed, total records loaded, records after deduplication, and total revenue

Create at least three sample monthly CSV files with overlapping transaction IDs to test the deduplication logic.

*This pattern — discovering files dynamically, loading them safely, combining and deduplicating — is the foundation of every automated data ingestion pipeline. In production systems, it is typically handled by tools like Apache Airflow or dbt. In Python, this is how it starts.*

---

> **Looking Ahead:** Chapter 7 closes Section 1 with something that might seem less exciting than the technical content of the previous six chapters — but is arguably just as important: style, documentation, and debugging. The best analysts are not just the ones who can get the code to run. They are the ones whose code other people can read, verify, and build on. Chapter 7 shows you what that looks like in practice.

---

*Chapter 6 of 7 — Section 1: Python for Data Analysts*
*Next: Chapter 7 — Python Style and Best Practices for Data Work*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-1)**</sub>

---


## Chapter 7: Python Style and Best Practices for Data Work

### Learning Objectives

By the end of this chapter, you will be able to:

1. Apply the key rules of PEP 8 to write consistently styled Python code
2. Distinguish between inline comments and docstrings and use each appropriately
3. Recognize over-commented and under-commented code and find the right balance
4. Structure a Jupyter Notebook as a professional analytical document
5. Use markdown cells to write the narrative that connects code to insight
6. Read a Python traceback and identify the error, location, and likely cause
7. Apply systematic debugging strategies using `print()`, variable inspection, and Jupyter tools
8. Avoid the most common Python mistakes made by new data analysts

---

### Introduction

The first six chapters of this section taught you Python as a technical skill: how to write code that runs correctly. This chapter teaches Python as a professional practice: how to write code that other people — including your future self — can read, understand, and trust.

This distinction matters more in analytical work than in almost any other programming context. A web application's code is largely hidden from its users. A data analysis is different: it is a document as much as a program. A Jupyter Notebook gets shared with managers, reviewed by colleagues, submitted for grading, and revisited months later to answer a follow-up question. If the code is unclear, the analysis cannot be validated. If the notebook is disorganized, the story is lost.

The best data analysts write code the way good writers write prose: with clarity, economy, and consideration for the reader. This chapter is about developing that habit.

There is also a pragmatic chapter within this chapter: debugging. Every analyst, from beginner to expert, writes code that does not work on the first try. What separates efficient analysts from frustrated ones is not whether their code has bugs — it is how quickly and systematically they find and fix them. Section 7.4 gives you a concrete, reliable debugging approach.

---

### 7.1 PEP 8: The Python Style Guide

**PEP 8** (Python Enhancement Proposal 8) is the official style guide for Python code. It was written by Python's creator, Guido van Rossum, and defines conventions for formatting Python code so that it is consistently readable across the entire Python community.

Following PEP 8 does not make your code run faster or more correctly. But it makes your code immediately familiar to any Python reader, signals professionalism, and reduces the mental overhead of reading code that someone else wrote — or that you wrote six months ago.

The full PEP 8 document is available at [https://peps.python.org/pep-0008/](https://peps.python.org/pep-0008/). What follows are the rules you will apply most frequently in analytical work.

#### Indentation: Four Spaces

Use four spaces per indentation level. Do not use tabs. Most text editors and Jupyter Notebook convert Tab keypresses to four spaces automatically, but it is worth verifying your editor's settings.

```python
# Correct — 4 spaces
def classify_customer(spend):
    if spend >= 10000:
        return "Gold"
    else:
        return "Standard"

# Wrong — 2 spaces (inconsistent with community standard)
def classify_customer(spend):
  if spend >= 10000:
    return "Gold"
  else:
    return "Standard"
```

#### Line Length: 79 Characters

PEP 8 recommends keeping lines to a maximum of 79 characters. This ensures code is readable on any screen and in side-by-side diff views. Most editors display a vertical guide line at column 79.

When a line is too long, break it using parentheses (Python allows implicit continuation inside any open bracket):

```python
# Too long — hard to read without scrolling
result = some_function(argument_one, argument_two, argument_three, argument_four, argument_five)

# Correct — broken across lines with implicit continuation
result = some_function(
    argument_one,
    argument_two,
    argument_three,
    argument_four,
    argument_five
)
```

Long boolean expressions, function definitions, and import statements are all broken the same way:

```python
# Long conditional broken across lines
if (customer_is_active and
        annual_spend >= 10000 and
        region in ("East", "West") and
        months_since_purchase <= 6):
    tier = "Priority Gold"
```

#### Blank Lines

Blank lines separate logical sections of code and make its structure visible:

- **Two blank lines** before and after top-level function and class definitions
- **One blank line** between methods inside a class, or between logical sections inside a function
- **No trailing whitespace** at the end of lines

```python
import os
import csv


def load_data(filepath):
    """Load sales data from a CSV file."""
    # ... implementation ...
    pass


def process_data(records):
    """Clean and enrich sales records."""
    # ... implementation ...
    pass


def write_output(summary, output_path):
    """Write summary results to a CSV file."""
    # ... implementation ...
    pass


# Script entry point
records = load_data("data/sales_2024.csv")
processed = process_data(records)
write_output(processed, "outputs/summary.csv")
```

Two blank lines between each function definition make the module structure immediately scannable.

#### Naming Conventions

PEP 8 specifies different naming styles for different kinds of identifiers:

| Kind | Convention | Example |
|---|---|---|
| Variables | `snake_case` | `annual_spend`, `region_name` |
| Functions | `snake_case` | `load_data()`, `classify_customer()` |
| Constants | `UPPER_SNAKE_CASE` | `TAX_RATE`, `MAX_RETRIES` |
| Classes | `PascalCase` | `SalesRecord`, `CustomerProfile` |
| Private/internal | Leading underscore | `_helper_function()` |

For the analytical work in this book, variables and functions (`snake_case`) and constants (`UPPER_SNAKE_CASE`) are the most relevant.

#### Imports

Imports belong at the top of a notebook or script, before any other code. Group them in this order, with a blank line between each group:

1. Standard library imports (`os`, `csv`, `math`)
2. Third-party library imports (`numpy`, `pandas`, `sklearn`)
3. Local imports (your own modules)

```python
# Standard library
import os
import csv
from datetime import datetime

# Third-party
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Local
from analytics_utils import load_csv_safe, safe_float
```

Never use wildcard imports (`from os import *`) in data science code. They pollute the namespace with unknown names, making it impossible to tell where a function came from.

#### Spacing Around Operators

```python
# Correct
x = 10
y = x + 5
revenue_per_unit = total_revenue / units_sold

# Wrong — no spaces
x=10
y=x+5
revenue_per_unit=total_revenue/units_sold

# Exception — no spaces around = in keyword arguments
result = percentage_change(old_value=48000, new_value=52300)
```

#### Automated Style Tools

Two tools enforce PEP 8 automatically:

**`flake8`** is a linter — it reads your code without running it and reports every PEP 8 violation with a line number and description. Install it with:

```bash
pip install flake8
```

Run it on a Python file:

```bash
flake8 my_analysis.py
```

**`black`** is an opinionated auto-formatter — it rewrites your code to conform to a consistent style automatically. Run it and your file is formatted:

```bash
pip install black
black my_analysis.py
```

`black` is particularly useful for notebooks. The Jupyter extension `nb-black` formats entire notebooks automatically. Both tools are worth installing early and using routinely.

> **A note on style in notebooks:** Jupyter Notebooks are less amenable to linting than plain Python files, because the notebook format mixes code with metadata. For now, apply PEP 8 conventions manually as you write. When your work moves to production scripts (`.py` files), run `flake8` and `black` as part of your regular workflow.

---

### 7.2 Commenting and Documentation

Comments and docstrings are how you communicate intent — not just to colleagues, but to yourself when you return to code weeks or months later.

#### Inline Comments

An inline comment begins with `#` and appears either on its own line or at the end of a code line. It should explain **why**, not **what** — the code itself already shows what it does; the comment should explain the reasoning behind it.

```python
# Poor comment — restates what the code already says
total = sum(monthly_sales)    # Sum the monthly_sales list

# Better comment — explains why this matters
total = sum(monthly_sales)    # Denominator for market share calculation below

# Poor comment — explains obvious syntax
for i in range(len(records)):    # Loop through each record

# Better — if you need to explain a loop, explain the business logic
# Process each transaction record; skip refunds handled separately below
for record in transaction_records:
    ...
```

**What deserves a comment:**

- Business rules and thresholds (`# Platinum tier requires spend >= 20000 per Q3 policy`)
- Non-obvious algorithmic choices (`# Winsorize at 99th percentile to reduce outlier influence`)
- Workarounds for known data quality issues (`# Source system encodes missing values as -999`)
- Explanations of external dependencies (`# Rate from Bank of Canada 2024-01-15`)

**What does not need a comment:**

- Code that reads clearly on its own
- Restating what a function name or variable name already says
- Commented-out code left in for "just in case" — use version control instead

#### Docstrings

Docstrings (covered in Chapter 5) are the formal documentation attached to functions, classes, and modules. They differ from inline comments in a critical way: they are accessible at runtime through `help()` and the `?` operator, making them part of the program's interface rather than just a note to the reader.

Every function you write should have at minimum a one-line docstring. Functions that are part of shared code or pipelines that will run unattended should have full NumPy-style docstrings.

```python
# Minimum acceptable docstring
def quarterly_total(monthly_values):
    """Return the sum of a list of monthly values for one quarter."""
    return sum(monthly_values)


# Full docstring for a shared pipeline function
def normalize_revenue(values, method="min-max"):
    """
    Normalize a list of revenue values to a [0, 1] scale.

    Parameters
    ----------
    values : list of float
        The revenue values to normalize. Must contain at least two elements.
    method : str, optional
        Normalization method. One of 'min-max' or 'z-score'. Default is 'min-max'.

    Returns
    -------
    list of float
        Normalized values on a [0, 1] scale (for 'min-max') or in standard
        deviation units from the mean (for 'z-score').

    Raises
    ------
    ValueError
        If `method` is not recognized, or if `values` has fewer than 2 elements.

    Examples
    --------
    >>> normalize_revenue([100, 200, 300, 400])
    [0.0, 0.333..., 0.666..., 1.0]
    """
    if len(values) < 2:
        raise ValueError("At least 2 values required for normalization.")

    if method == "min-max":
        min_v, max_v = min(values), max(values)
        if max_v == min_v:
            raise ValueError("Cannot normalize: all values are identical.")
        return [(v - min_v) / (max_v - min_v) for v in values]

    elif method == "z-score":
        mean = sum(values) / len(values)
        variance = sum((v - mean) ** 2 for v in values) / len(values)
        std_dev = variance ** 0.5
        if std_dev == 0:
            raise ValueError("Cannot normalize: standard deviation is zero.")
        return [(v - mean) / std_dev for v in values]

    else:
        raise ValueError(f"Unknown method: '{method}'. Use 'min-max' or 'z-score'.")
```

#### Notebook Markdown Cells as Analytical Narrative

Jupyter Notebooks have a feature no plain Python script has: the ability to intersperse code with rich formatted text. This is the feature that transforms a notebook from a collection of scripts into a readable analytical document.

A Markdown cell can contain:

- Section headings (`# Heading`, `## Subheading`)
- Prose explaining the analytical question, approach, and findings
- Bullet-point summaries of key observations
- LaTeX mathematical notation for formulas
- Tables, images, and links

The best Jupyter Notebooks read like a report that happens to contain executable code. A reader should be able to read the Markdown cells alone and understand what was done and why, then examine the code cells for the technical detail.

```markdown
## Regional Revenue Analysis

We examine revenue by region for Q1 2024, focusing on three questions:

1. Which region generated the highest total revenue?
2. Which region had the highest revenue per transaction?
3. Are there regions that are significantly under-performing relative to their
   transaction volume?

The data covers 847 transactions across four regions. Refunds and cancelled
transactions have been excluded from all calculations below.
```

The code cells that follow this Markdown cell should be clean and focused. The Markdown does the explaining; the code does the computing.

---

### 7.3 Organizing a Jupyter Notebook for Analysis

A well-organized notebook is both a technical artifact and a communication tool. It should be reproducible (running all cells from top to bottom produces the same results every time), readable (a colleague can understand the analysis without asking you to explain it), and maintainable (updating the data source or modifying a threshold does not require hunting through dozens of cells).

#### The Standard Notebook Structure

Here is a recommended structure that works for most analytical notebooks:

```
1. Title and Metadata
   - H1 heading with the analysis title
   - Author, date, version, purpose (1-2 sentences)
   - Link to data sources or context document

2. Imports
   - All import statements in a single cell at the top
   - Grouped: standard library → third-party → local

3. Configuration
   - File paths, thresholds, constants
   - Anything a future editor might need to change
   - Named with UPPER_SNAKE_CASE

4. Data Loading
   - Read raw data from files or databases
   - Print a brief confirmation (row count, column names)
   - No transformation here — keep loading separate from processing

5. Data Exploration (optional for exploratory notebooks)
   - Quick looks at the data: shape, dtypes, sample rows, missing values
   - Not cleaned up — this is scratch work

6. Data Cleaning and Preparation
   - Type conversion, handling missing values, renaming columns
   - Each cleaning step documented with a Markdown explanation

7. Analysis
   - The core analytical work: aggregation, filtering, computation
   - Broken into logical sub-sections with Markdown headings

8. Visualization (covered in Section 2)
   - Charts that support the analytical findings
   - Each chart accompanied by a Markdown interpretation

9. Summary and Conclusions
   - A Markdown section stating the key findings in plain language
   - Numbered findings that can be read without looking at the code

10. Appendix (optional)
    - Sensitivity analyses, alternative approaches, data quality notes
```

Not every notebook needs all ten sections, but every notebook should have at minimum: imports, configuration, data loading, analysis, and conclusions.

#### A Concrete Example: Organized vs. Disorganized

Here is the same analysis written two ways. First, disorganized:

```python
# Cell 1
import csv
records = []
with open("data/sales_2024.csv", "r") as f:
    r = csv.DictReader(f)
    for row in r:
        records.append(row)
total = 0
for rec in records:
    if rec['status'] == 'Complete':
        total += float(rec['unit_price']) * int(rec['quantity'])
print(total)

# Cell 2
d = {}
for rec in records:
    if rec['status'] != 'Complete': continue
    if rec['region'] not in d: d[rec['region']] = 0
    d[rec['region']] += float(rec['unit_price']) * int(rec['quantity'])
for k,v in d.items(): print(k,v)
```

Now organized:

```python
# Cell 1 — Imports
import csv
import os

# Cell 2 — Configuration (Markdown above: "## Configuration")
DATA_FILE     = os.path.join("data", "sales_2024.csv")
STATUS_FILTER = "Complete"

# Cell 3 — Data Loading (Markdown above: "## Load Data")
def load_sales(filepath):
    """Load sales CSV into a list of typed dictionaries."""
    records = []
    with open(filepath, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            records.append({
                "region":     row["region"].strip(),
                "product":    row["product"].strip(),
                "quantity":   int(row["quantity"]),
                "unit_price": float(row["unit_price"]),
                "status":     row["status"].strip(),
                "revenue":    int(row["quantity"]) * float(row["unit_price"]),
            })
    return records

sales = load_sales(DATA_FILE)
print(f"Loaded {len(sales):,} records from {os.path.basename(DATA_FILE)}")

# Cell 4 — Analysis (Markdown above: "## Total Revenue — Complete Transactions Only")
complete = [r for r in sales if r["status"] == STATUS_FILTER]

total_revenue = sum(r["revenue"] for r in complete)
print(f"Total revenue (complete transactions): ${total_revenue:,.2f}")

# Cell 5 — Regional Breakdown (Markdown above: "## Revenue by Region")
region_totals = {}
for record in complete:
    region = record["region"]
    region_totals[region] = region_totals.get(region, 0) + record["revenue"]

print(f"\n{'Region':<12} {'Revenue':>14}")
print("-" * 28)
for region, revenue in sorted(region_totals.items(),
                               key=lambda x: x[1], reverse=True):
    print(f"{region:<12} ${revenue:>12,.2f}")
```

The organized version is longer — but it is immediately clear what each section does, why configuration is separated from logic, and where to look if a result needs to change. The disorganized version is a burden to read and nearly impossible to safely modify.

#### The Golden Rules of Notebook Organization

**Run top to bottom, always.** A notebook that only produces correct results when cells are run in a specific non-sequential order is broken. After completing an analysis, restart the kernel and run all cells from the top to confirm reproducibility.

**One purpose per cell.** Each code cell should do one thing: load data, or clean one field, or compute one aggregate. Long cells that do many things are hard to debug and hard to understand.

**Never leave dead code in the notebook.** Commented-out cells, old approaches, print statements used for debugging — delete them when you are done. Use Git or Jupyter's checkpoint system to keep old versions if needed.

**Separate configuration from logic.** File paths, thresholds, and tuning parameters belong in a dedicated configuration section at the top. If someone needs to run your notebook on a different file or with different parameters, they should be able to change one cell and have the rest just work.

**Write the conclusion before the code.** When starting an analysis, write the Markdown conclusion section with placeholder text first. It forces you to be clear about what question you are answering before you start writing code.

---

### 7.4 Common Python Mistakes and How to Debug Them

Every analyst — regardless of experience — writes code that does not work on the first try. What matters is how quickly and systematically you can diagnose and fix the problem. This section gives you a concrete debugging approach and a catalog of the most common mistakes made by new Python data analysts.

#### Reading a Traceback

When Python encounters an unhandled exception, it prints a **traceback** — a message that tells you exactly what went wrong, where it happened, and what chain of function calls led there.

New users often feel intimidated by tracebacks. With a little practice, they become your most useful debugging tool. Here is how to read one:

```
---------------------------------------------------------------------------
KeyError                                  Traceback (most recent call last)
Cell In[12], line 8
      5 for record in sales_records:
      6     region = record["region"]
      7     amount = float(record["amount"])
----> 8     summary[region]["total"] += amount
      9     summary[region]["count"] += 1
     10

KeyError: 'East'
```

Reading a traceback top to bottom:

1. **The exception type** (`KeyError`) — tells you what category of error occurred
2. **The traceback** — shows the chain of function calls that led to the error, with `---->` pointing to the exact line that failed
3. **The error message** (`'East'`) — the specific detail about what went wrong

In this case: the code tried to access `summary["East"]`, but `"East"` was not a key in `summary` yet. The fix: initialize the dictionary entry before trying to update it.

Common exception types and what they tell you:

| Exception | What it means | Common cause |
|---|---|---|
| `NameError` | Variable does not exist | Typo in variable name; cell not run yet |
| `TypeError` | Wrong type for an operation | String where a number is expected |
| `ValueError` | Right type, wrong value | `float("N/A")` |
| `KeyError` | Dictionary key does not exist | Missing key; misspelled column name |
| `IndexError` | List index out of range | Off-by-one; empty list |
| `AttributeError` | Object has no such method or property | Calling `.strip()` on a number |
| `FileNotFoundError` | File path does not exist | Wrong path; wrong working directory |
| `IndentationError` | Indentation is inconsistent | Mixed tabs and spaces |
| `ZeroDivisionError` | Division by zero | Missing data; unexpected empty group |

#### The Systematic Debugging Approach

When code does not work, resist the instinct to change things randomly until something works. That produces code you do not understand and bugs that reappear. Instead, follow this approach:

**Step 1: Read the error message carefully.** The traceback tells you the exception type, the line number, and a specific message. Start there, not by scanning the whole notebook.

**Step 2: Isolate the problem.** The failing line is the arrow (`---->`). Examine that line in isolation. What types do the variables have? What values do they currently hold?

**Step 3: Inspect intermediate values.** Add `print()` statements to check the state of variables just before the failing line:

```python
for record in sales_records:
    region = record.get("region", "MISSING")
    amount = record.get("amount", "MISSING")

    print(f"DEBUG: region={region!r}, amount={amount!r}")    # Temporary debug line

    summary[region]["total"] += float(amount)
```

The `!r` format in f-strings displays the value with its type representation — helpful for catching unexpected `None` values, trailing spaces, and type mismatches.

**Step 4: Check your assumptions.** The error is often not where you think it is. Common mismatches between what you assume and what is true:

- "This column should be numeric" — but it loaded as a string
- "This dictionary key exists" — but there is a trailing space in the key
- "This file is in the right place" — but the working directory is different
- "This cell was run" — but it was not, so the variable is undefined

**Step 5: Fix one thing at a time.** Change one thing, run the code, observe the result. Do not make three changes and hope one of them works.

#### Using `print()` for Debugging

The most reliable debugging tool in any Python environment is `print()`. It requires no setup, works everywhere, and shows you exactly what a value is at exactly the point in the code where you print it.

```python
# Debugging a type conversion failure
for i, record in enumerate(records):
    raw_amount = record.get("amount", None)

    print(f"Row {i}: raw_amount = {raw_amount!r}, type = {type(raw_amount).__name__}")

    if raw_amount is None:
        print(f"  → Skipping row {i}: missing amount")
        continue

    amount = float(raw_amount)
    record["amount"] = amount
```

Remove debug `print()` statements when you are done — or, if they are useful to keep, convert them to proper log messages (a topic for production pipelines).

A useful pattern for tracking progress through long loops: print every Nth iteration to avoid flooding the output:

```python
for i, record in enumerate(records):
    if i % 100 == 0:
        print(f"Processing record {i} of {len(records)}...")
    # ... rest of processing ...
```

#### The Jupyter Variable Inspector

Jupyter Notebook and JupyterLab both include a **variable inspector** — a panel that shows the name, type, size, and value of every variable currently defined in the kernel. It is useful for checking variable state without adding print statements.

In JupyterLab: View → Right Sidebar → Variable Inspector (may require the `jupyterlab-variableinspector` extension).

In Jupyter Notebook: The `%whos` magic command prints a summary of all defined variables:

```python
%whos
```

Output:
```
Variable        Type      Data/Info
------------------------------------
monthly_sales   list      n=12
records         list      n=847
region_totals   dict      n=4
total_revenue   float     636050.0
```

The `%who` magic lists just the variable names. `%whos` (with the `s`) includes type and value information.

#### Common Analytical Mistakes

Beyond generic Python errors, there are several mistakes specific to data analysis work:

**Running cells out of order.** Jupyter lets you run cells in any sequence, which means it is possible to define a variable in cell 5, delete it in cell 3, and still have it in memory from the earlier run. If your results seem inconsistent, restart the kernel and run all cells from the top.

**Mutating shared data.** When you do `clean_records = records` and then modify `clean_records`, you also modify `records` — they point to the same list in memory. Use `.copy()` or a list comprehension to make an independent copy.

```python
# Wrong — both names point to the same list
clean_records = records
clean_records.append({"id": 999})    # Also modifies 'records'

# Correct — independent copy
clean_records = records.copy()
clean_records.append({"id": 999})    # Only modifies 'clean_records'
```

**Off-by-one errors in ranges.** `range(12)` generates 0 through 11, not 1 through 12. `monthly_sales[6:12]` includes index 6 but not index 12. These are consistent rules, but they cause errors when you forget them.

**Using `==` to compare floats.** As discussed in Chapter 2, floating-point arithmetic can introduce small rounding errors. Never use `==` to test float equality:

```python
# Unreliable
if total == 636050.0:
    print("Match")

# Reliable — check if they are close enough
if abs(total - 636050.0) < 0.01:
    print("Match within tolerance")
```

**Forgetting that string comparisons are case-sensitive.** `"East" == "east"` is `False`. Always normalize string case before comparing:

```python
if record["region"].strip().lower() == "east":
    ...
```

**Modifying a list while iterating over it.** This produces unpredictable behaviour and is one of the hardest bugs to spot:

```python
# WRONG — do not modify a list while iterating over it
for record in records:
    if record["status"] == "Cancelled":
        records.remove(record)    # Skips elements silently

# Correct — build a new filtered list
records = [r for r in records if r["status"] != "Cancelled"]
```

**Trusting that data is clean.** Real data is almost never what it appears to be. Before writing analysis logic, always inspect:
- `type(value)` for critical fields
- The range of values in categorical fields
- Whether numeric fields have any `None`, empty string, or non-numeric values
- Whether counts match expectations

The habit of checking your data before trusting it is the single most valuable defensive practice in data analysis work.

---

### A Professional Notebook Checklist

Before submitting or sharing any Jupyter Notebook, work through this checklist:

**Reproducibility**
- [ ] Kernel restarted and all cells run from top to bottom without error
- [ ] No cells that depend on variables defined in a later cell
- [ ] All file paths use relative paths or clearly documented absolute paths
- [ ] No hardcoded absolute paths that only work on your machine

**Code Quality**
- [ ] All variable and function names are descriptive and `snake_case`
- [ ] Functions have at least a one-line docstring
- [ ] No commented-out code blocks left over from debugging
- [ ] No `print()` debug statements that were meant to be temporary
- [ ] Imports are at the top, grouped, with no wildcard imports

**Documentation**
- [ ] Notebook has a title (H1 Markdown cell) and a brief purpose statement
- [ ] Each major section has a Markdown heading
- [ ] Business rules, thresholds, and data quality decisions are explained in prose
- [ ] The Conclusions section states findings in plain language

**Results**
- [ ] Numbers in the output are formatted appropriately (commas, decimals, currency symbols)
- [ ] All charts (when present) have titles and labeled axes
- [ ] The final output matches what was promised in the purpose statement

This checklist is not bureaucracy — each item on it corresponds to a real problem that causes real confusion in shared analytical work. Treat it as a quality gate before your notebooks leave your hands.

---

### Chapter Summary

This chapter has established the habits and practices that separate competent Python code from professional analytical work:

- **PEP 8** defines the style conventions the Python community follows: four-space indentation, 79-character line limit, `snake_case` for variables and functions, `UPPER_SNAKE_CASE` for constants, imports at the top. `flake8` and `black` enforce these automatically.
- **Commenting** should explain why, not what. Docstrings are for functions and are accessible at runtime. Markdown cells in Jupyter transform code into readable analytical documents — use them generously.
- **Notebook structure** matters as much as code quality. A well-organized notebook separates imports, configuration, loading, processing, analysis, and conclusions. It runs top to bottom without error and tells a clear story through its Markdown cells.
- **Debugging** is a systematic practice, not a random search. Read the traceback carefully, isolate the failing line, inspect intermediate values with `print()`, check your assumptions, and fix one thing at a time.
- **Common mistakes** — running cells out of order, mutating shared data, off-by-one errors, float comparisons with `==`, case-sensitive string comparisons, modifying lists during iteration — are specific and predictable. Knowing them in advance means you recognize and fix them quickly.

The habits in this chapter persist across the entire book. Every notebook in Sections 2 through 5 will be held to the standard established here.

---

### Key Terms

**PEP 8** — Python Enhancement Proposal 8; the official style guide for Python code, defining conventions for formatting, naming, and organizing code.

**Linter** — A tool that reads code without running it and reports style violations or potential errors. `flake8` is the standard Python linter.

**Auto-formatter** — A tool that rewrites code to conform to a style standard automatically. `black` is the dominant Python auto-formatter.

**Inline comment** — A comment beginning with `#` that explains the intent or reasoning behind a line or block of code.

**Docstring** — A string literal placed immediately after a function (or class or module) definition, documenting its purpose, parameters, and return value.

**Traceback** — The error report printed by Python when an unhandled exception occurs, showing the exception type, the failing line, and the chain of function calls that led there.

**Kernel** — The Python process running behind a Jupyter Notebook. Restarting the kernel clears all variable state and forces a clean re-run.

**`%whos`** — A Jupyter magic command that prints a summary of all variables currently defined in the kernel.

**Reproducibility** — The property of an analysis that produces the same results every time it is run from a clean state, given the same inputs.

**Variable inspector** — A Jupyter tool (built-in in JupyterLab, available via extension) that displays the name, type, size, and value of all current variables without requiring `print()` statements.

---

### Review Questions

1. What does PEP 8 stand for, and why does it exist? Does following PEP 8 change how your code runs?
2. Explain the difference between an inline comment and a docstring. Give an example of a situation where each is more appropriate.
3. What is the difference between `%who` and `%whos` in Jupyter? When would you use each?
4. A classmate's notebook runs correctly when they run it, but produces a `NameError` when you try to run it on your own machine. Name two likely causes and how you would diagnose each.
5. Why is `records_copy = records` not a reliable way to make an independent copy of a list? What is the correct approach?
6. Your loop produces incorrect totals but raises no error. Describe, step by step, the debugging process you would follow to find the cause.

---

### Exercises

**Exercise 7.1 — PEP 8 Audit**

The following code contains at least ten PEP 8 violations. Identify each one, explain what the violation is, and rewrite the code to conform to PEP 8:

```python
import csv,os
from datetime import *
TaxRate=0.15
def CalcTax(Amount,rate = TaxRate) :
    Tax=Amount*rate
    return(Tax)
def ProcessRecord(record,filter=True) :
  if filter==True :
    if record['status']=='Complete':
      return (float(record['amount']),(CalcTax(float(record['amount']))))
  else : return(float(record['amount']),0)
records = []
with open('data/sales.csv','r') as F:
    R=csv.DictReader(F)
    for ROW in R : records.append(ROW)
```

**Exercise 7.2 — Comment Quality**

For each of the following comments, decide whether it is (a) a good comment, (b) a poor comment that restates the code, or (c) a missing comment where one is needed. Rewrite the poor ones and add the missing ones:

```python
# 1
total = sum(monthly_sales)  # Add up all the sales values

# 2
CHURN_THRESHOLD = 180  # Days

# 3
records = [r for r in raw_records if r["amount"] is not None]

# 4
tier = "Gold" if spend >= 10000 else "Standard"

# 5
customer_id = int(str(raw_id).zfill(6))
```

**Exercise 7.3 — Notebook Restructuring**

Take the disorganized notebook from section 7.3 and rewrite it as a fully organized notebook following the recommended structure. Add:
- A title Markdown cell with author and purpose
- A configuration section with named constants
- Markdown headings and explanatory prose between each code section
- A conclusions section with three bullet-point findings in plain language

**Exercise 7.4 — Traceback Diagnosis**

For each of the following tracebacks, identify: (a) the exception type, (b) the line that failed, (c) the most likely cause, and (d) the fix:

**Traceback 1:**
```
TypeError: unsupported operand type(s) for +: 'int' and 'str'
  Cell In[8], line 5
      3 total = 0
      4 for record in records:
----> 5     total += record["revenue"]
```

**Traceback 2:**
```
KeyError: 'unit_price'
  Cell In[14], line 3
      1 for row in sales:
      2     qty = int(row["quantity"])
----> 3     price = float(row["unit_price"])
```

**Traceback 3:**
```
ZeroDivisionError: division by zero
  Cell In[21], line 7
      5 for region, stats in region_summary.items():
      6     stats["avg"] = stats["total"] / stats["count"]
----> 7     stats["share"] = stats["total"] / grand_total
```

**Exercise 7.5 — Debugging a Broken Pipeline**

The following pipeline contains three bugs — one that raises an exception, one that produces a wrong result silently, and one that violates the notebook reproducibility rule. Find all three, explain what each one is, and fix them:

```python
# Cell 1
records = [
    {"id": 1, "region": "East",  "amount": "4800", "status": "Complete"},
    {"id": 2, "region": "West",  "amount": "3200", "status": "Complete"},
    {"id": 3, "region": "East",  "amount": "7100", "status": "Pending"},
    {"id": 4, "region": "North", "amount": None,   "status": "Complete"},
    {"id": 5, "region": "East",  "amount": "9200", "status": "Complete"},
]

# Cell 2
totals = {}
for record in records:
    region = record["region"]
    amount = float(record["amount"])     # Bug 1
    if record["status"] == "Complete":
        totals[region] = totals[region] + amount    # Bug 2

# Cell 3 (run BEFORE Cell 2 to reproduce the "wrong order" bug)
grand_total = sum(totals.values())      # Bug 3
print(f"Grand total: ${grand_total:,.2f}")
```

---

### Challenge Problem

**Exercise 7.6 — The Complete Professional Notebook**

Build a complete, professional-quality Jupyter Notebook that performs an end-to-end analysis on a dataset of your choice (or one provided by your instructor). The notebook must:

**Structure:**
- Title cell with author, date, and 2-sentence purpose statement
- Imports cell (grouped correctly)
- Configuration cell with all paths and parameters as named constants
- Data loading section with validation and row count confirmation
- Data exploration section (at least: shape, sample rows, column types, missing value check)
- Data cleaning section (at least three distinct cleaning operations, each explained in Markdown)
- Analysis section with at least three distinct findings, each in its own subsection
- Conclusions section with numbered findings in plain language

**Code quality:**
- All functions have NumPy-style docstrings
- All variable names follow PEP 8
- No commented-out code
- Error handling on all file operations

**Reproducibility:**
- Kernel restarted and run top-to-bottom confirmed before submission
- Checklist from section 7.3 completed and attached as a final Markdown cell

This notebook is the deliverable that demonstrates mastery of Section 1. It will also serve as the template for every analytical notebook you produce in Sections 2 through 5.

---

> **Section Complete.** You have now completed Section 1: Python for Data Analysts. You have built a working environment, mastered Python's core data types and collections, written conditional logic and loops, defined reusable functions with full documentation, connected Python to the file system, and established the professional habits that will support every analysis in this book.
>
> **Section 2** introduces the Python data science ecosystem: NumPy for numerical computing, Pandas for tabular data, and the statistical foundations — descriptive and inferential — that underpin every predictive model in Section 5. The tools become more powerful; the thinking becomes more quantitative. The Python fluency you have developed here is the foundation everything else is built on.

---

*Chapter 7 of 7 — Section 1: Python for Data Analysts*

---

## Appendix A: Command Line Navigation for Windows

**Who this is for:** Windows users who are new to working in a terminal or command prompt.

**Why it matters:** Activating conda environments, launching Jupyter from a specific project folder, and running pip installs all happen at the command line. The graphical Anaconda Navigator handles some of this, but knowing the terminal gives you more control and mirrors professional workflows.

### A.1 Opening the Terminal on Windows

Windows provides three terminal applications. For all Python-related work in this book, use **Anaconda Prompt**:

- **Command Prompt (`cmd`)** — the classic Windows terminal. Limited PATH configuration for Python.
- **PowerShell** — a more powerful Windows terminal. Can be configured for conda but requires extra setup.
- **Anaconda Prompt** — a command prompt pre-configured with the correct PATH settings for conda and Python. This is what we use.

To open Anaconda Prompt:
1. Press the Windows key
2. Type `Anaconda Prompt`
3. Click the result labelled **Anaconda Prompt (Anaconda3)**

You will see a terminal window with a prompt beginning with `(base)`, confirming that the base conda environment is active.

### A.2 Understanding the Prompt

The Anaconda Prompt shows you three pieces of information:

```
(base) C:\Users\patrick>
```

- `(base)` — the currently active conda environment
- `C:\Users\patrick` — the current working directory (where you are in the file system)
- `>` — the cursor, waiting for your command

When you activate a different environment, the first part changes:

```
(data_analyst) C:\Users\patrick>
```

### A.3 Essential Navigation Commands

| Command | What it does | Example |
|---|---|---|
| `dir` | List files and folders in the current directory | `dir` |
| `cd foldername` | Move into a named folder | `cd Documents` |
| `cd ..` | Move up one level to the parent folder | `cd ..` |
| `cd \` | Go to the root of the drive (e.g., `C:\`) | `cd \` |
| `cd C:\Users\patrick\Documents` | Jump directly to an absolute path | *(as shown)* |
| `cls` | Clear the terminal screen | `cls` |
| `mkdir foldername` | Create a new folder | `mkdir data_analyst_textbook` |

**Spaces in folder names:** If a folder name contains spaces, wrap it in double quotes:

```
cd "C:\Users\patrick\My Documents"
```

**Tab completion:** Press the Tab key after typing part of a folder or file name and Windows will auto-complete it. Press Tab again to cycle through multiple matches.

### A.4 Working with Conda from the Terminal

**Create a new environment:**
```bash
conda create --name data_analyst python=3.11
```

**Activate an environment:**
```bash
conda activate data_analyst
```

Your prompt changes from `(base)` to `(data_analyst)`. Always confirm activation before running `pip install`.

**Deactivate and return to base:**
```bash
conda deactivate
```

**List all environments:**
```bash
conda env list
```

**Install a library with pip (environment must be active first):**
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

**Verify an installation:**
```bash
pip show numpy
```

**List all installed packages:**
```bash
pip list
```

### A.5 Launching Jupyter from a Specific Folder

Jupyter's working directory is the folder you launch it from. To ensure your notebooks can find your data files using relative paths, always navigate to your project folder before launching:

```bash
conda activate data_analyst
cd C:\Users\patrick\Documents\data_analyst_textbook\section1
jupyter notebook
```

Jupyter will open in your browser with the `section1` folder as the root. Any relative path like `"data/sales_2024.csv"` will be interpreted from this folder.

To open JupyterLab instead:
```bash
jupyter lab
```

### A.6 Useful Tips

**Arrow keys** scroll through your command history — press Up to repeat the last command.

**`ctrl + C`** stops a running process (including a Jupyter server or an infinite loop running in the terminal).

**Check Python version:**
```bash
python --version
```

**Check conda version:**
```bash
conda --version
```

**Update conda itself:**
```bash
conda update conda
```

> **Note for Mac and Linux users:** Replace `dir` with `ls`, `cls` with `clear`, and use forward slashes in paths. Open the standard Terminal application rather than Anaconda Prompt — all `conda` and `pip` commands are identical across platforms. Mac users can also use Anaconda Navigator's terminal launcher if they prefer a graphical starting point.

---

*End of Section 1: Python for Data Analysts*
*Next: Section 2 — Statistics with Python: NumPy, Pandas, and the Mathematics Behind Predictive Modeling*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-1)**</sub>

---


*[← Back to Index](README.md)*
