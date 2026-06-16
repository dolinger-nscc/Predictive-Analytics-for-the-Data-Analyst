# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 2: Statistics with Python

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
