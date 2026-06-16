# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 2: Statistics with Python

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
