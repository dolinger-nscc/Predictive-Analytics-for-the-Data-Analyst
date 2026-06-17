# Predictive Analytics for the Data Analyst
## A Practical Guide from Python to Machine Learning

**Author:** Patrick Scott Dolinger  
**Institution:** Nova Scotia Community College (NSCC)  
**License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

> *You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.*

---

## About This Book

This textbook is written for students in one-year graduate certificate programs in Business Intelligence and Data Science. It assumes no prior programming experience and builds a complete analytical skill set — from Python fundamentals through statistical computing, data wrangling, and predictive modeling with scikit-learn.

The book has a single architectural principle: **every concept is introduced at the moment it is needed, in the context where it is useful.** Python is not taught as an abstract language — it is taught as the tool you use to compute a median, read a CSV file, and build a pipeline. Statistics is not taught as a collection of formulas — it is taught as the foundation for understanding cross-validation, regularization, and model evaluation.

**Target audience:** Graduate certificate students with no prior coding background. Familiarity with spreadsheets (Excel or Google Sheets) is helpful but not required.

**Prerequisites by section:**

| Section | Prerequisites |
|---|---|
| Section 1 | None |
| Section 2 | Section 1 |
| Section 3 | Sections 1–2 (especially Chapter 9) |
| Section 4 | Section 3 |
| Section 5 | Sections 1–4 |

---

## Repository Structure

```
Predictive-Analytics-for-the-Data-Analyst/
├── Outline/                    # Section outlines and planning documents
├── Section 1/                  # Python for Data Analysts (Chapters 1–7)
├── Section 2/                  # Statistics with Python (Chapters 8–14)
├── Section 3/                  # Introduction to Data Wrangling (Chapters 15–20)
├── Section 4/                  # Data Wrangling Deep Dive (Chapters 21–26)
└── Section 5/                  # Predictive Modeling with Scikit-learn (Chapters 27–36)
```

---

## Book Overview

### Section 1: Python for Data Analysts
*Chapters 1–7 · Appendix A: Windows CLI Navigation*

Python introduced entirely through analytical tasks. No web apps, no games — only the Python a data analyst actually uses: reading files, transforming values, writing functions, and producing reproducible notebooks.

**Environment:** Anaconda, conda environments, Jupyter Notebook, pip

---

### Section 2: Statistics with Python
*Chapters 8–14 · Appendix B: Statistical Reference*

Statistical computing with NumPy, Pandas, SciPy, Matplotlib, and Seaborn. Every statistical concept connects forward to its machine learning equivalent in Section 5.

---

### Section 3: Introduction to Data Wrangling
*Chapters 15–20 · Appendix C: Pandas Quick Reference*

Systematic data quality assessment and cleaning workflow. The core question: given a messy dataset, how do you produce analysis-ready data with every decision documented?

---

### Section 4: Data Wrangling Deep Dive
*Chapters 21–26 · Appendices D (Regex Reference) & E (Pandas Performance Reference)*

Advanced wrangling: complex regex, timezone-aware datetime operations, Excel/JSON multi-source integration, large-scale processing, and repeatable pipeline design. Closes with a complete real-world data preparation project whose output feeds directly into Section 5.

**MOOC companion:** [Inria scikit-learn MOOC](https://inria.github.io/scikit-learn-mooc/)

---

### Section 5: Predictive Modeling with Scikit-learn
*Chapters 27–36 · Appendix F: scikit-learn API Quick Reference*

End-to-end predictive modeling. Aligned to the [Inria scikit-learn MOOC](https://inria.github.io/scikit-learn-mooc/) with three adaptations: statistical grounding (every ML concept connects to Section 2), data lineage (all examples use the feature matrix from Chapter 26), and analyst framing (model interpretation and stakeholder communication weighted equally with technical implementation).

---

## Complete Chapter List

### Section 1: Python for Data Analysts

| Chapter | Title | Key Topics | File |
|---|---|---|---|
| 1 | Setting Up Your Environment | Anaconda, conda environments, pip, Jupyter Notebook | `Section 1/section1_chapter1.md` |
| 2 | Python Basics: Data Types and Variables | int, float, str, bool, type conversion, f-strings | `Section 1/section1_chapter2.md` |
| 3 | Collections: Storing and Organizing Data | lists, tuples, dicts, sets, indexing, slicing | `Section 1/section1_chapter3.md` |
| 4 | Control Flow: Making Decisions with Data | if/elif/else, for loops, while loops, comprehensions | `Section 1/section1_chapter4.md` |
| 5 | Functions: Writing Reusable Analytical Code | def, parameters, return, docstrings, scope | `Section 1/section1_chapter5.md` |
| 6 | Working with Files: Reading and Writing Data | open(), csv module, pathlib, JSON, error handling | `Section 1/section1_chapter6.md` |
| 7 | Python Style and Best Practices | PEP 8, naming conventions, notebook structure · *Includes Appendix A* | `Section 1/section1_chapter7.md` |

---

### Section 2: Statistics with Python

| Chapter | Title | Key Topics | File |
|---|---|---|---|
| 8 | NumPy: The Engine of Numerical Python | arrays, vectorized operations, broadcasting, random | `Section 2/section2_chapter8.md` |
| 9 | Pandas: Tabular Data in Python | DataFrame, Series, indexing, groupby, merging | `Section 2/section2_chapter9.md` |
| 10 | Descriptive Statistics: Understanding Your Data | central tendency, spread, shape, histograms, box plots, ECDF | `Section 2/section2_chapter10.md` |
| 11 | Probability Foundations for Data Analysts | probability distributions, sampling, CLT, z-scores, confidence intervals | `Section 2/section2_chapter11.md` |
| 12 | Inferential Statistics: Drawing Conclusions from Data | hypothesis testing, t-tests, chi-square, ANOVA, effect size, p-hacking | `Section 2/section2_chapter12.md` |
| 13 | Relationships Between Variables | covariance, Pearson/Spearman correlation, simple linear regression, residuals | `Section 2/section2_chapter13.md` |
| 14 | Matplotlib and Seaborn: Visualization for Analysis | Figure/Axes API, chart selection, data-ink ratio · *Includes Appendix B* | `Section 2/section2_chapter14.md` |

---

### Section 3: Introduction to Data Wrangling

| Chapter | Title | Key Topics | File |
|---|---|---|---|
| 15 | Understanding Your Data: The Quality Assessment | data quality dimensions, missing value analysis, MCAR/MAR/MNAR, duplicates, validity checks, `data_quality_report()` | `Section 3/section3_chapter15.md` |
| 16 | Handling Missing Data | deletion, imputation (mean/median/mode/group/forward-fill), missingness indicators, decision framework | `Section 3/section3_chapter16.md` |
| 17 | Type Conversion and Data Standardization | `pd.to_numeric()`, `pd.to_datetime()`, mixed date formats, boolean encoding, Categorical dtype | `Section 3/section3_chapter17.md` |
| 18 | String Cleaning and Standardization | `.str` accessor, whitespace/case, regex replacement, extraction, category harmonization, fuzzy matching | `Section 3/section3_chapter18.md` |
| 19 | Merging and Joining Datasets | inner/left/right/outer joins, `pd.merge()`, validation, anti-join, `pd.concat()`, join problems | `Section 3/section3_chapter19.md` |
| 20 | Reshaping Data | wide vs. long format, `pd.melt()`, `df.pivot()`, `df.pivot_table()`, stack/unstack, column management · *Includes Appendix C* | `Section 3/section3_chapter20.md` |

---

### Section 4: Data Wrangling Deep Dive

| Chapter | Title | Key Topics | File |
|---|---|---|---|
| 21 | Advanced String Operations and Regular Expressions | full regex syntax, lookaheads/lookbehinds, extraction patterns (phone/email/postal/currency/URL), dispatcher pattern, validation | `Section 4/section4_chapter21.md` |
| 22 | Advanced Datetime Operations | timezone-aware operations, UTC-first pattern, DST edge cases, business-day arithmetic, resampling, rolling/expanding windows, lag features, cyclical encoding | `Section 4/section4_chapter22.md` |
| 23 | Working with Excel and Multi-Source Data | `pd.read_excel()`, multi-sheet workbooks, `pd.json_normalize()`, schema conflicts, schema registry, cross-source validation | `Section 4/section4_chapter23.md` |
| 24 | Large-Scale Data Processing | memory profiling, chunked reading, dtype downcasting, vectorization anti-patterns, `np.where()`/`np.select()`, parallel processing, Dask intro | `Section 4/section4_chapter24.md` |
| 25 | Building Repeatable Wrangling Pipelines | `.pipe()` method chaining, modular functions, unit testing, configuration-driven design, logging, run reports, version control | `Section 4/section4_chapters25_26.md` |
| 26 | A Complete Real-World Wrangling Project | Five-phase project: source assessment → cleaning → integration → feature construction → validation and documentation | `Section 4/section4_chapters25_26.md` |

> **Note:** Chapters 25 and 26 are combined in a single file. Appendices D (Regex Reference) and E (Pandas Performance Reference) are included at the end of this file.

---

### Section 5: Predictive Modeling with Scikit-learn

| Chapter | Title | MOOC Alignment | Key Topics | File |
|---|---|---|---|---|
| 27 | Machine Learning Concepts: The Analyst's Framework | Intro module | supervised learning, fit/predict/score API, bias-variance tradeoff, generalization | `Section 5/section5_chapter27.md` |
| 28 | The Predictive Modeling Pipeline | Module 1 | train-test split, data leakage, scaling, encoding, `ColumnTransformer`, `Pipeline` | `Section 5/section5_chapter28.md` |
| 29 | Selecting the Best Model | Module 2 | k-fold CV, `cross_val_score`, overfitting/underfitting diagnosis, validation curves, learning curves, null model | `Section 5/section5_chapter29.md` |
| 30 | Hyperparameter Tuning | Module 3 | `GridSearchCV`, `RandomizedSearchCV`, distributions, nested CV, coarse-to-fine strategy | `Section 5/section5_chapter30.md` |
| 31 | Linear Models | Module 4 | `LinearRegression`, `Ridge`, `Lasso`, `LogisticRegression`, regularization path, polynomial features, coefficient interpretation | `Section 5/section5_chapters31_34.md` |
| 32 | Decision Tree Models | Module 5 | Gini impurity, `DecisionTreeClassifier`, `plot_tree()`, `max_depth` validation curve, instability problem | `Section 5/section5_chapters31_34.md` |
| 33 | Ensemble Methods | Module 6 | bagging vs. boosting, `RandomForestClassifier`, OOB score, `HistGradientBoostingClassifier`, early stopping, model comparison | `Section 5/section5_chapters31_34.md` |
| 34 | Evaluating Model Performance | Module 7 | MAE/RMSE/R², confusion matrix, precision/recall/F1/AUC, imbalanced classes, ROC/PR curves, threshold selection | `Section 5/section5_chapters31_34.md` |
| 35 | Feature Importance and Model Explainability | Extended | impurity importance, permutation importance, SHAP values, summary/dependence/waterfall plots, PDP, ICE | `Section 5/section5_chapters35_36.md` |
| 36 | Putting It All Together: A Complete Modeling Project | Capstone | 8-phase project: framing → pipeline → CV → tuning → test evaluation → explainability → deployment → stakeholder communication | `Section 5/section5_chapters35_36.md` |

> **Note:** Chapters 31–34 are combined in one file. Chapters 35–36 and Appendix F (scikit-learn API Quick Reference) are combined in a second file.

---

## Appendices

| Appendix | Title | Location |
|---|---|---|
| A | Windows CLI Navigation | End of `Section 1/section1_chapter7.md` |
| B | Statistical Reference — Formulas and Critical Values | End of `Section 2/section2_chapter14.md` |
| C | Pandas Method Quick Reference for Data Wrangling | End of `Section 3/section3_chapter20.md` |
| D | Regular Expression Quick Reference | End of `Section 4/section4_chapters25_26.md` |
| E | Pandas Performance Reference | End of `Section 4/section4_chapters25_26.md` |
| F | scikit-learn API Quick Reference + Universal Modeling Workflow | End of `Section 5/section5_chapters35_36.md` |

---

## Structural Audit Notes

The following files exist as combined chapters. Future versions may split these into individual chapter files to match the single-file-per-chapter convention used in Sections 1–3 and the first four chapters of Section 4:

| Combined file | Contains |
|---|---|
| `Section 4/section4_chapters25_26.md` | Chapter 25 (Repeatable Pipelines) + Chapter 26 (Complete Project) + Appendices D & E |
| `Section 5/section5_chapters31_34.md` | Chapter 31 (Linear Models) + Chapter 32 (Decision Trees) + Chapter 33 (Ensembles) + Chapter 34 (Evaluation) |
| `Section 5/section5_chapters35_36.md` | Chapter 35 (Explainability) + Chapter 36 (Complete Project) + Appendix F |

---

## Section Outlines

Each section has a detailed outline file in the `Outline/` directory that documents chapter structure, section-level learning objectives, key design decisions, forward links to later chapters, and appendix placement.

| File | Contents |
|---|---|
| `Outline/section1_outline.md` | Section 1 chapter-by-chapter outline |
| `Outline/section2_outline.md` | Section 2 chapter-by-chapter outline |
| `Outline/section3_outline.md` | Section 3 chapter-by-chapter outline + Appendix C |
| `Outline/section4_outline.md` | Section 4 chapter-by-chapter outline + Appendices D & E |
| `Outline/section5_outline.md` | Section 5 chapter-by-chapter outline + Appendix F + Capstone project specification |

---

## Tools and Environment

```bash
# Create the course environment
conda create -n analytics python=3.11
conda activate analytics

# Install all required libraries
pip install numpy pandas scipy matplotlib seaborn
pip install scikit-learn jupyter jupyterlab
pip install openpyxl xlrd pyyaml
pip install shap
```

**Core libraries by section:**

| Section | Primary libraries |
|---|---|
| Section 1 | Python standard library only |
| Section 2 | `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn` |
| Section 3 | `pandas`, `numpy`, `matplotlib`, `seaborn` |
| Section 4 | `pandas`, `numpy`, `re`, `openpyxl`, `pyyaml`, `difflib` |
| Section 5 | `scikit-learn`, `shap`, `joblib`, `scipy` |

---

## MOOC Companion

Section 5 is aligned to the **Inria scikit-learn MOOC** — a free, open-access course available at:

**[https://inria.github.io/scikit-learn-mooc/](https://inria.github.io/scikit-learn-mooc/)**

| Book Chapter | MOOC Module |
|---|---|
| Chapter 27 | Introducing machine-learning concepts |
| Chapter 28 | The predictive modeling pipeline (Modules 1.1–1.3) |
| Chapter 29 | Selecting the best model (Module 2) |
| Chapter 30 | Hyperparameter tuning (Module 3) |
| Chapter 31 | Linear models (Module 4) |
| Chapter 32 | Decision tree models (Module 5) |
| Chapter 33 | Ensemble of models (Module 6) |
| Chapter 34 | Evaluation of machine-learning models (Module 7) |
| Chapters 35–36 | Extended beyond MOOC scope |

The book makes three adaptations from the MOOC:
1. **Statistical grounding** — every ML concept connects explicitly to Section 2
2. **Data lineage** — all Section 5 examples use the feature matrix from Chapter 26
3. **Analyst framing** — model interpretation and stakeholder communication receive equal weight with technical implementation

---

## License

&copy; Patrick Scott Dolinger, 2025

This work is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

You are free to:
- **Share** — copy and redistribute the material in any medium or format
- **Adapt** — remix, transform, and build upon the material for any purpose, even commercially

Under the following terms:
- **Attribution** — You must give appropriate credit, provide a link to the license, and indicate if changes were made.

---

## About the Author

Patrick Scott Dolinger teaches Business Intelligence and Data Science courses at Nova Scotia Community College (NSCC) in their one-year graduate certificate programs. He holds Bachelor's and Master's Degrees in Education from the University of North Texas and has worked in the analytics space since 2000, with experience at Cognos, Microsoft, and IBM.

Contact: [ps@dolinger.ca](mailto:ps@dolinger.ca) | [dolinger.ca](https://dolinger.ca)
