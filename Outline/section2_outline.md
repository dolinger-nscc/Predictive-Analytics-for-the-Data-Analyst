# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 2: Statistics with Python

## Section Overview

This section builds the statistical foundation that every predictive analyst needs. Statistics and machine learning are not separate disciplines — they are the same discipline at different levels of abstraction. Every concept in scikit-learn has a statistical origin: regression coefficients come from ordinary least squares, decision boundaries come from probability distributions, regularization comes from Bayesian priors, cross-validation comes from sampling theory. Students who skip the statistics and go straight to the models end up with tools they cannot interpret, trust, or explain.

This section is organized around a single governing question: *what does this statistical concept mean for a practitioner building predictive models?* Descriptive statistics teach you to understand your data before you model it. Probability teaches you to think in distributions rather than single values. Inferential statistics teach you to measure uncertainty — the core competency of any analyst who needs to defend a conclusion. Everything is illustrated with Python, NumPy, Pandas, Matplotlib, Seaborn, and SciPy, so students develop statistical thinking and computational fluency simultaneously.

By the end of this section, students will have the statistical vocabulary, intuition, and Python skills to approach scikit-learn not as a black box but as a rigorously grounded toolkit.

**Prerequisites:** Section 1 complete. Comfort with Python variables, functions, lists, dictionaries, and basic file handling.

**Tools introduced in this section:**
- NumPy — numerical computing and array operations
- Pandas — tabular data structures (Series and DataFrame)
- Matplotlib — foundational plotting
- Seaborn — statistical visualization
- SciPy (`scipy.stats`) — statistical tests and distributions

**Conda environment setup for this section:**
```bash
conda activate data_analyst
pip install numpy pandas matplotlib seaborn scipy
```
*(Already installed if you ran the setup in Chapter 1.2)*

---

## Section Learning Objectives

By the end of Section 2, students will be able to:

1. Create and manipulate NumPy arrays and explain how they differ from Python lists
2. Load, inspect, index, filter, and transform data using Pandas Series and DataFrames
3. Compute and interpret all standard descriptive statistics for both numeric and categorical data
4. Visualize distributions, relationships, and comparisons using Matplotlib and Seaborn
5. Explain the core concepts of probability relevant to data analysis and machine learning
6. Apply the Central Limit Theorem and explain its significance for inferential statistics
7. Construct and interpret confidence intervals for population parameters
8. Formulate and execute hypothesis tests, interpret p-values, and avoid common misinterpretations
9. Compute and interpret correlation and covariance between numeric variables
10. Perform and interpret simple linear regression as a statistical model
11. Connect each statistical concept to its direct counterpart in scikit-learn

---

## Chapter List

---

### Chapter 8: NumPy — The Engine of Numerical Python

**Purpose:** Introduce NumPy as the computational foundation of the Python data science ecosystem. Establish array thinking as the mental model that underlies Pandas and scikit-learn.

#### 8.1 Why NumPy Exists — The Limits of Python Lists
- Python lists are flexible but slow for numerical computation
- NumPy's ndarray: typed, fixed-size, stored in contiguous memory
- Benchmark comparison: list loop vs. NumPy vectorized operation
- The concept of vectorization: operating on entire arrays at once

#### 8.2 Creating Arrays
- `np.array()` from lists and nested lists
- One-dimensional and two-dimensional arrays
- Array creation functions: `np.zeros()`, `np.ones()`, `np.arange()`, `np.linspace()`, `np.random.seed()` and reproducibility
- `dtype`: understanding and specifying array data types (`int64`, `float64`, `bool`)

#### 8.3 Array Attributes and Inspection
- `.shape`, `.ndim`, `.size`, `.dtype`
- The shape tuple and its meaning for 1D vs. 2D arrays
- Connecting `.shape` to `(rows, columns)` — the preview of DataFrame dimensions

#### 8.4 Indexing, Slicing, and Boolean Indexing
- 1D indexing and slicing (same as lists, faster)
- 2D indexing: `array[row, column]` and `array[row_slice, column_slice]`
- Boolean indexing: creating a boolean mask and applying it to filter an array
- Fancy indexing: selecting elements by an array of indices
- Example: filtering a sales array to rows where revenue exceeds a threshold

#### 8.5 Vectorized Operations and Universal Functions (ufuncs)
- Arithmetic on arrays: element-wise by default
- Broadcasting: operating on arrays of different shapes
- Common ufuncs: `np.sqrt()`, `np.log()`, `np.exp()`, `np.abs()`, `np.round()`
- Aggregate functions: `np.sum()`, `np.mean()`, `np.std()`, `np.min()`, `np.max()`, `np.median()`
- The `axis` parameter: aggregating across rows vs. columns

#### 8.6 NumPy for Statistical Computing
- `np.percentile()` and `np.quantile()`
- `np.corrcoef()` — correlation matrix
- `np.random` module: `np.random.normal()`, `np.random.uniform()`, `np.random.choice()`
- Setting random seeds for reproducibility: why this matters in analytical and ML work
- Example: simulating a sampling distribution to preview the Central Limit Theorem

> **Forward link:** NumPy arrays are the internal data structure of both Pandas Series/DataFrames and scikit-learn feature matrices. Every `X` and `y` in scikit-learn is a NumPy array. Understanding arrays here makes the scikit-learn API in Section 5 immediately intuitive.

---

### Chapter 9: Pandas — Tabular Data in Python

**Purpose:** Introduce Pandas as the primary tool for loading, inspecting, and working with tabular data. Establish the DataFrame as the central data structure for the rest of the book.

#### 9.1 The Pandas Data Model
- Series: a one-dimensional labeled array — the column
- DataFrame: a two-dimensional labeled table — the dataset
- The Index: row labels and their role in alignment
- How DataFrames relate to the list-of-dictionaries structure from Section 1
- `pd.read_csv()`: what it does and what the parameters mean (informed by Chapter 6)

#### 9.2 Loading and Inspecting Data
- `pd.read_csv()` with key parameters: `sep`, `encoding`, `dtype`, `parse_dates`, `na_values`, `usecols`
- First look methods: `.head()`, `.tail()`, `.shape`, `.dtypes`, `.info()`, `.describe()`
- Identifying missing values: `.isnull()`, `.notnull()`, `.isnull().sum()`
- Checking value counts for categorical columns: `.value_counts()`
- Example: loading a real-world dataset and conducting a systematic first inspection

#### 9.3 Selecting and Filtering Data
- Column selection: `df["column"]` (Series) vs. `df[["col1", "col2"]]` (DataFrame)
- Row selection by position: `.iloc[]`
- Row selection by label: `.loc[]`
- Boolean filtering: `df[df["column"] > threshold]`
- Combining multiple conditions with `&`, `|`, `~`
- The `.query()` method for readable filter expressions
- Example: filtering a sales DataFrame to high-value complete transactions

#### 9.4 Creating and Transforming Columns
- Adding a new column: `df["new_col"] = expression`
- Applying a function to a column: `.apply()` with named functions and lambdas
- String operations via `.str` accessor: `.str.strip()`, `.str.lower()`, `.str.contains()`, `.str.replace()`
- Numeric operations via `.dt` accessor (brief preview — date handling covered in Section 4)
- `pd.cut()` and `pd.qcut()` for binning numeric values into categories
- Example: computing revenue, classifying customer tiers, and cleaning region names

#### 9.5 Sorting and Ranking
- `.sort_values()`: single and multi-column sort, ascending/descending
- `.sort_index()`
- `.rank()`: dense, min, max, and percent rank methods
- Example: ranking products by revenue within each category

#### 9.6 Aggregation and GroupBy
- `.groupby()`: the split-apply-combine pattern
- `.agg()` with single and multiple functions
- Named aggregations with `pd.NamedAgg`
- `.transform()`: returning a result with the same index as the original DataFrame
- `.pivot_table()`: cross-tabulated summaries
- Example: total and average revenue by region and product category

> **Forward link:** Pandas DataFrames are the input format for scikit-learn pipelines (after conversion to NumPy arrays). `.groupby()` and `.agg()` patterns mirror the aggregation logic used in feature engineering for machine learning, covered in Section 5.

---

### Chapter 10: Descriptive Statistics — Understanding Your Data

**Purpose:** Build a complete toolkit for summarizing and visualizing the distribution of data, covering both numeric and categorical variables. Connect every measure to its practical analytical interpretation.

#### 10.1 Why Descriptive Statistics Matter Before Modeling
- The cost of skipping exploration: garbage in, garbage out
- Descriptive statistics as a data quality check
- The analyst's first questions: what does this variable look like?
- Overview of the chapter's workflow: measure → visualize → interpret

#### 10.2 Measures of Central Tendency
- Mean: definition, formula, `.mean()`, sensitivity to outliers
- Median: definition, `.median()`, robustness to outliers
- Mode: definition, `.mode()`, relevance for categorical data
- When to use each: symmetric vs. skewed distributions
- Example: comparing mean and median income in a skewed distribution
- Weighted mean: when observations are not equally important

#### 10.3 Measures of Spread
- Range: `max − min`, limitations
- Variance: definition, formula, population vs. sample variance (`ddof=0` vs. `ddof=1`)
- Standard deviation: `.std()`, interpretation in the same units as the data
- Coefficient of variation: comparing spread across variables with different scales
- Interquartile Range (IQR): `.quantile(0.75) − .quantile(0.25)`, robustness to outliers
- Example: comparing the spread of revenue across regions

> **Forward link:** Variance and standard deviation are used directly in feature scaling (`StandardScaler` in scikit-learn), in regularization penalties, and in the definition of the normal distribution. The IQR is the basis of the box plot and outlier detection rules used in data wrangling.

#### 10.4 Shape of Distributions
- Skewness: left-skewed vs. right-skewed, `.skew()`, what it means for mean vs. median
- Kurtosis: heavy tails vs. light tails, `.kurt()`, implications for outliers
- The normal distribution: why it is so central to statistics and ML
- Recognizing common distribution shapes: uniform, exponential, bimodal
- Example: revenue distributions in real-world datasets are rarely normal — what to do about it

#### 10.5 Visualizing Distributions
- Histograms: `plt.hist()`, bin selection, the tradeoff between resolution and noise
- Kernel Density Estimate (KDE) plots: `seaborn.kdeplot()`, interpreting the smoothed density
- Box plots: `seaborn.boxplot()`, reading quartiles, whiskers, and outlier points
- Violin plots: `seaborn.violinplot()`, combining box plot and KDE
- Empirical Cumulative Distribution Function (ECDF): `seaborn.ecdfplot()`
- Choosing the right plot for the question being asked
- Example: comparing revenue distributions across four regions

#### 10.6 Descriptive Statistics for Categorical Data
- Frequency tables: `.value_counts()`, `.value_counts(normalize=True)`
- Bar charts: `seaborn.countplot()`, `seaborn.barplot()`
- Cross-tabulations: `pd.crosstab()` with margins and normalization
- Example: analysing customer tier distribution by region

#### 10.7 Outlier Detection
- The 1.5 × IQR rule: definition and application
- Z-score method: flagging values more than N standard deviations from the mean
- Visual outlier detection: box plots, scatter plots
- Analytical decisions: remove, cap (winsorize), transform, or keep?
- Example: identifying and handling revenue outliers in a transaction dataset

> **Forward link:** Outlier handling decisions made here reappear in Section 4 (data wrangling) and directly affect model performance in Section 5. Extreme outliers can dominate the loss function of linear models and distort feature scaling.

---

### Chapter 11: Probability Foundations for Data Analysts

**Purpose:** Build the probabilistic intuition that underlies all of inferential statistics and machine learning. Focus on concepts that directly appear in the analyst's toolkit — not abstract probability theory.

#### 11.1 Why Probability Matters for Analysts
- Machine learning models output probabilities, not certainties
- Statistical tests are built on probability distributions
- The analyst's uncertainty is quantified through probability
- Framing probability: relative frequency vs. subjective belief

#### 11.2 Basic Probability Concepts
- Events, outcomes, and sample spaces
- Probability rules: addition rule, multiplication rule, complement rule
- Conditional probability: `P(A|B)` — reading this as "given"
- Independence: when knowing B tells you nothing about A
- Example: computing conditional probabilities from a contingency table

#### 11.3 Probability Distributions
- Discrete vs. continuous random variables
- The Binomial distribution: `scipy.stats.binom`, modeling count of successes
- The Poisson distribution: `scipy.stats.poisson`, modeling event rates
- The Normal (Gaussian) distribution: `scipy.stats.norm`, properties, the 68-95-99.7 rule
- The Standard Normal distribution: Z-scores as standardized distances
- Visualizing distributions with `scipy.stats` and Seaborn
- Example: modeling the probability that a sales rep hits their monthly target

#### 11.4 Sampling and Sampling Distributions
- The difference between a population and a sample
- Why we sample: cost, time, and feasibility
- The sampling distribution of the mean: what it is and why it matters
- Standard error: the standard deviation of a sampling distribution
- Example: simulating sampling distributions with NumPy to build intuition

#### 11.5 The Central Limit Theorem
- Statement: the sampling distribution of the mean approaches normal as n increases
- Demonstration with simulation: non-normal population → normal sampling distribution
- Why n ≥ 30 is the conventional threshold (and when it is not enough)
- Practical implications: why we can use normal-based tests on many real datasets
- Example: illustrating the CLT with a right-skewed revenue distribution

> **Forward link:** The CLT is the mathematical justification for confidence intervals and hypothesis tests. It also explains why the normal distribution appears as an assumption in so many models, including linear regression.

---

### Chapter 12: Inferential Statistics — Drawing Conclusions from Data

**Purpose:** Teach the analyst to reason from sample evidence to population conclusions, with correct interpretation of the tools and honest acknowledgement of their limitations.

#### 12.1 The Inferential Framework
- Population parameters vs. sample statistics
- Point estimates: the sample mean as an estimate of the population mean
- The estimation problem: how confident can we be in a sample-based estimate?
- Overview: confidence intervals estimate; hypothesis tests decide

#### 12.2 Confidence Intervals
- Definition: a range of plausible values for a population parameter
- Constructing a confidence interval for a mean: `scipy.stats.t.interval()`
- Interpreting confidence level: what "95% confident" actually means (and does not mean)
- The effect of sample size on interval width
- The effect of confidence level on interval width
- Confidence intervals for proportions
- Example: constructing a 95% CI for average customer transaction value
- Common misinterpretations: the CI does not contain the true mean 95% of the time (it either does or it doesn't)

#### 12.3 Hypothesis Testing — The Framework
- The logic of hypothesis testing: assume the null, look for evidence against it
- Null hypothesis (H₀) and alternative hypothesis (H₁)
- One-tailed vs. two-tailed tests
- The p-value: the probability of observing results at least this extreme if H₀ is true
- Significance level (α): setting the decision threshold before the test
- Type I error (false positive) and Type II error (false negative)
- Statistical power: the probability of detecting a true effect

#### 12.4 The One-Sample t-Test
- When to use it: testing a sample mean against a known value
- Assumptions: roughly normal distribution or n ≥ 30 (CLT), independent observations
- `scipy.stats.ttest_1samp()`
- Interpreting the t-statistic and p-value
- Example: testing whether mean transaction value differs from a historical benchmark

#### 12.5 The Two-Sample t-Test
- When to use it: comparing means from two independent groups
- Welch's t-test vs. Student's t-test: when equal variance cannot be assumed
- `scipy.stats.ttest_ind(equal_var=False)`
- Effect size: Cohen's d — why statistical significance alone is not enough
- Example: testing whether East region revenue differs from West region revenue

#### 12.6 The Paired t-Test
- When to use it: before/after comparisons on the same subjects
- `scipy.stats.ttest_rel()`
- Example: testing whether a pricing change affected the same customers' spending

#### 12.7 The Chi-Square Test of Independence
- When to use it: testing whether two categorical variables are related
- Building a contingency table with `pd.crosstab()`
- `scipy.stats.chi2_contingency()`
- Interpreting chi-square statistic, degrees of freedom, and p-value
- Cramér's V: effect size for categorical association
- Example: testing whether product category and region are independent

#### 12.8 One-Way ANOVA
- When to use it: comparing means across three or more groups
- The F-statistic: ratio of between-group variance to within-group variance
- `scipy.stats.f_oneway()`
- Post-hoc testing: why you need it after a significant ANOVA result
- Tukey's HSD with `scipy.stats.tukey_hsd()`
- Example: testing whether mean revenue differs across four regions

#### 12.9 Interpreting p-Values Carefully
- What a p-value is, precisely
- What a p-value is not: it is not the probability the null is true
- The problem of p-hacking and multiple comparisons
- The Bonferroni correction
- Practical significance vs. statistical significance
- Effect sizes as the complement to p-values
- When not to use hypothesis tests at all

> **Forward link:** Hypothesis testing appears directly in feature selection (testing whether a feature is significantly related to the target), in A/B testing frameworks built on top of ML models, and in the evaluation of model performance differences. The p-value and effect size framing recurs throughout Section 5.

---

### Chapter 13: Relationships Between Variables — Correlation, Covariance, and Simple Regression

**Purpose:** Introduce the tools for measuring and modelling relationships between pairs of numeric variables. This chapter is the statistical bridge between exploratory analysis and predictive modeling.

#### 13.1 Covariance
- Definition: measuring how two variables move together
- Formula and intuition: positive, negative, and zero covariance
- `np.cov()` and Pandas `.cov()`
- Limitation: covariance is scale-dependent — hard to compare across variable pairs

#### 13.2 Pearson Correlation
- Standardizing covariance: the correlation coefficient r
- Range: −1 to +1, with interpretation at key values
- `np.corrcoef()`, Pandas `.corr()`, `scipy.stats.pearsonr()`
- The correlation matrix: visualizing with `seaborn.heatmap()`
- Interpreting strength: Cohen's conventions (|r| < 0.1 negligible, 0.1–0.3 small, etc.)
- The critical caveat: correlation ≠ causation (with examples)
- Example: correlation matrix for a multi-variable sales dataset

#### 13.3 Spearman Rank Correlation
- When to use it: non-linear relationships, ordinal data, outlier robustness
- `scipy.stats.spearmanr()`
- Comparing Pearson and Spearman on the same dataset
- Example: correlating customer satisfaction rank with revenue rank

#### 13.4 Visualizing Relationships
- Scatter plots: `seaborn.scatterplot()`, reading pattern, direction, strength
- Regression line overlay: `seaborn.regplot()`
- Pair plots: `seaborn.pairplot()` for exploring all pairwise relationships
- Heatmaps for correlation matrices: `seaborn.heatmap()` with `annot=True`
- Residual plots: a preview of model diagnostics
- Example: a full exploratory correlation analysis of a multi-variable dataset

#### 13.5 Simple Linear Regression
- The regression model: `y = β₀ + β₁x + ε`
- What the coefficients mean: intercept and slope in plain language
- The method of Ordinary Least Squares (OLS): minimizing squared residuals
- Fitting a simple regression with `scipy.stats.linregress()`
- Interpreting slope, intercept, R², and p-value
- Residual analysis: checking model assumptions visually
- Example: predicting monthly revenue from advertising spend
- R² as "proportion of variance explained" — its meaning and its limits

#### 13.6 Assumptions of Linear Regression
- Linearity: the relationship between X and y is linear
- Independence: observations are not correlated with each other
- Homoscedasticity: variance of residuals is constant
- Normality of residuals: residuals are approximately normally distributed
- How to check each assumption visually
- What happens when assumptions are violated — and what to do

> **Forward link:** Simple linear regression is the entry point to scikit-learn's `LinearRegression`. R² computed here by hand corresponds to `model.score()` in Section 5. Residual analysis here becomes model diagnostics in Section 5. The OLS derivation is the statistical justification for the coefficients scikit-learn computes.

---

### Chapter 14: Matplotlib and Seaborn — Visualization for Analysis

**Purpose:** Provide a focused, practical guide to Python visualization sufficient for exploratory analysis and communicating findings. Emphasis on choosing the right chart, not on visual decoration.

*Note: Visualization has been introduced incrementally in Chapters 10–13. This chapter consolidates and extends those skills into a complete reference and workflow guide.*

#### 14.1 The Matplotlib Architecture
- Figure and Axes: the two-level object model
- `plt.subplots()`: creating single and multi-panel figures
- The object-oriented API vs. the `plt.` functional API — when to use each
- Saving figures: `plt.savefig()`, format and resolution options

#### 14.2 Customizing Plots
- Titles, axis labels, and tick formatting
- Color: named colors, hex codes, Seaborn palettes
- Legends: placement, labels, and when to omit them
- Annotating specific data points
- Figure size and layout: `figsize`, `plt.tight_layout()`

#### 14.3 Chart Types and When to Use Each
- **Distribution:** histogram, KDE, box plot, violin plot, ECDF
- **Comparison:** bar chart, grouped bar chart, dot plot
- **Relationship:** scatter plot, regression plot, pair plot, heatmap
- **Composition:** stacked bar, pie chart (and when to avoid it)
- **Time series:** line chart, area chart (brief introduction — full coverage in Section 4)
- Decision guide: a flowchart for choosing a chart type based on data type and question

#### 14.4 Seaborn's Statistical Plotting Layer
- How Seaborn relates to Matplotlib: built on top, not a replacement
- `hue`, `size`, and `style` parameters: encoding additional variables
- `FacetGrid`: small multiples — the same chart for each subgroup
- `seaborn.pairplot()` revisited: full customization
- Example: a complete exploratory visualization report for a multi-variable dataset

#### 14.5 Visualization Best Practices for Analysts
- The data-ink ratio: remove everything that is not carrying information
- Choosing scales: when to use log scale, when to start axes at zero
- Color for meaning vs. color for decoration
- Accessibility: colorblind-safe palettes (`seaborn.color_palette("colorblind")`)
- Titles that state the finding, not just the content
- Example: before-and-after improvement of a poorly designed chart

> **Forward link:** Visualization skills developed here are used directly in model evaluation in Section 5 — ROC curves, learning curves, feature importance plots, and residual plots are all Matplotlib/Seaborn outputs built on the foundations of this chapter.

---

## Section 2 Capstone Project

**"From Data to Insight: A Complete Statistical Analysis"**

Students receive a moderately complex real-world dataset (provided — approximately 500–1,000 rows, 8–12 variables, a mix of numeric and categorical). The dataset has realistic data quality issues and a clear analytical question.

Working in a Jupyter Notebook that meets the professional standards of Chapter 7, students will:

1. **Load and inspect** the dataset using Pandas, documenting their initial observations in Markdown
2. **Descriptive statistics** — compute and interpret all relevant summary measures for both numeric and categorical variables
3. **Distribution analysis** — visualize the distribution of at least four variables, choosing appropriate chart types and interpreting each in prose
4. **Outlier analysis** — identify outliers, document their discovery, and make and justify a handling decision
5. **Correlation analysis** — compute a correlation matrix, visualize it as a heatmap, and identify the three strongest relationships with plain-language interpretations
6. **Hypothesis test** — formulate a testable question from the data, conduct the appropriate test (t-test, chi-square, or ANOVA), report the result correctly, and interpret both the statistical significance and the practical significance
7. **Simple regression** — identify the strongest linear relationship, fit a simple linear regression, check assumptions visually, and report R² and the slope with a plain-language interpretation
8. **Conclusions** — a Markdown summary of five key findings, written for a non-technical audience

**Deliverable:** A Jupyter Notebook following Chapter 7 standards, run clean from top to bottom.

**Assessment focus:** Correct interpretation of results, not just correct computation. Students who compute a p-value of 0.03 and say "the null hypothesis is proved false" will be marked down even if the computation is correct.

---

## Section 2 at a Glance

| Chapter | Core Topic | Key Tools | Forward Link to ML |
|---|---|---|---|
| 8 | NumPy arrays | `np.array`, ufuncs, broadcasting | Feature matrices (X) in scikit-learn |
| 9 | Pandas DataFrames | `read_csv`, indexing, groupby | Data loading and feature engineering |
| 10 | Descriptive statistics | `.describe()`, Seaborn distributions | EDA before modeling; outlier handling |
| 11 | Probability | `scipy.stats` distributions, CLT | Model outputs are probabilities |
| 12 | Inferential statistics | t-tests, chi-square, ANOVA | Feature selection, A/B testing, model comparison |
| 13 | Correlation and regression | `.corr()`, `linregress`, R² | Linear models, feature importance, OLS |
| 14 | Visualization | Matplotlib, Seaborn | Model evaluation plots |

---

## Appendix B: Statistical Tables and Reference Formulas

*Added to the appendix list — covers critical values for t, chi-square, and F distributions for reference when working without software. Also includes a formula reference sheet for all statistics introduced in this section.*

---

*Next: Section 3 — Introduction to Data Wrangling*
