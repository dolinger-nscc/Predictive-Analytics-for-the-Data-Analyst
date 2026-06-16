# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 2: Statistics with Python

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
