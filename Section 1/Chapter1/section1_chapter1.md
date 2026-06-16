# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 1: Python for Data Analysts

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
