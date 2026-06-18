<a name="section-5"></a>

# Section 5: Predictive Modeling with Scikit-learn

*Chapters 27–36 · Appendix F: scikit-learn API Quick Reference*

**[← Back to Index](README.md)**

*© Patrick Scott Dolinger, 2025 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [patrick.dolinger@nscc.ca](mailto:patrick.dolinger@nscc.ca) · [dolinger.ca](https://dolinger.ca)*

---


## Chapter 27: Machine Learning Concepts — The Analyst's Framework

### Learning Objectives

By the end of this chapter, you will be able to:

1. Distinguish between supervised, unsupervised, and reinforcement learning and explain the scope of this section
2. Define the core vocabulary of supervised learning: features, target, training set, test set, generalization
3. Explain the three phases of the scikit-learn workflow: fit, predict, score
4. Connect the regression model from Chapter 13 to the scikit-learn `LinearRegression` API
5. Explain the bias-variance tradeoff using plain language and a visual demonstration
6. Identify underfitting and overfitting from training and test error patterns
7. Explain why generalization — not training accuracy — is the measure of a useful model

---

### Introduction

You have spent four sections of this book building toward this moment: Python fluency, statistical foundations, clean data, and an engineered feature matrix. Everything now converges in a single question: given what we know about our customers — their purchase history, tenure, region, activity patterns, and product mix — can we predict which ones are about to churn?

This is a machine learning problem. More specifically, it is a **supervised learning** problem: we have historical examples of customers who churned and customers who did not, and we want to learn from those examples to predict future behavior.

Before writing a single line of scikit-learn code, this chapter establishes the conceptual framework that makes the code meaningful. Technical fluency without conceptual clarity produces models that are fitted correctly but interpreted wrongly, tuned for the wrong objective, and evaluated with misleading metrics. The concepts in this chapter are the foundation that prevents all three.

A key commitment of this chapter: wherever possible, every new ML concept is anchored to something you already know from Sections 2 through 4. Cross-validation is not a new idea — it is the sampling distribution concept from Chapter 11, applied differently. The bias-variance tradeoff is not abstract — it is the precision-recall tradeoff from Chapter 12, reframed. The test set is the held-out population estimate you already understand from hypothesis testing. Machine learning is statistics at scale, and the statistical intuition you have built is directly transferable.

---

### 27.1 What Is Machine Learning?

#### The Three Types of Machine Learning

Machine learning is the discipline of building systems that learn patterns from data rather than being explicitly programmed with rules. There are three broad categories:

**Supervised learning** is the focus of this entire section. In supervised learning, every training example has both an input (the features, X) and a known output (the target, y). The model learns the relationship between X and y from the training examples, then predicts y for new examples where only X is available.

Examples of supervised learning problems:
- Predicting whether a customer will churn (yes/no) — classification
- Predicting a customer's next month revenue ($) — regression
- Predicting which product a customer will purchase next — multi-class classification

**Unsupervised learning** operates on data with no labels — no y. The goal is to discover structure in the data itself: clusters of similar customers, dimensions that capture most of the variation, anomalies that differ from the norm. Common methods include k-means clustering, principal component analysis (PCA), and autoencoders. This section mentions unsupervised methods where relevant but does not build models from scratch — that is a subject for an advanced ML course.

**Reinforcement learning** involves an agent that learns to take actions in an environment to maximize a cumulative reward signal. It is the technology behind game-playing AI (AlphaGo, game-playing agents) and robotics. It has limited direct application to the tabular data problems this book addresses.

This section's focus: **supervised learning on tabular data** — the most common ML problem in business analytics, and the one for which scikit-learn provides the most complete toolkit.

#### Machine Learning vs. Traditional Statistics

Students who have completed Section 2 will notice familiar territory as they enter machine learning. The connections are real — machine learning and statistics are deeply related disciplines — but their emphases differ in important ways:

| Dimension | Traditional Statistics (Section 2) | Machine Learning (Section 5) |
|---|---|---|
| Primary goal | Inference: understand the data-generating process | Prediction: make accurate predictions on new data |
| Key question | "Is this effect real? What is its magnitude?" | "How accurately can we predict on unseen data?" |
| Evaluation | In-sample fit, p-values, confidence intervals | Out-of-sample performance: cross-validation, test set |
| Model complexity | Typically constrained for interpretability | Can be very complex if it generalizes well |
| Assumptions | Explicit (normality, independence, linearity) | Often implicit; checked through validation |
| Output | Estimates with uncertainty | Predictions with performance metrics |

Neither is superior — they address different questions. When you want to know whether advertising spend has a statistically significant effect on revenue, use the tools from Chapter 12. When you want to build a system that predicts next month's revenue for each customer as accurately as possible, use the tools from Section 5.

In analytical practice, you often need both: statistical inference to understand relationships, machine learning to deploy predictions at scale.

#### Why Machine Learning Now?

Machine learning has existed as a mathematical discipline since the 1950s. Its current dominance in data science is driven by three conditions that have aligned in the past decade:

**Data.** Modern businesses generate vast amounts of structured event data — every transaction, every click, every customer interaction. The feature matrix from Chapter 26 has hundreds of thousands of observations. Early ML research was constrained by tiny datasets; today's analyst has the opposite problem.

**Compute.** The operations that underlie machine learning — matrix multiplication, gradient computation — run on modern CPUs and GPUs at speeds that were unimaginable twenty years ago. A Random Forest with 500 trees that would have taken hours to train in 2000 trains in seconds today.

**Libraries.** scikit-learn, PyTorch, TensorFlow, and their ecosystem have made ML implementation accessible to analysts without a computer science background. The code you write in this section would have required a research team to implement from scratch a decade ago.

For the data analyst, the practical consequence is clear: ML is no longer a specialist skill. It is an expected part of the analytical toolkit, alongside SQL, Pandas, and statistics.

---

### 27.2 The Vocabulary of Supervised Learning

Every field has its own vocabulary, and getting the terminology right prevents a significant amount of confusion when reading documentation, papers, and tutorials. Here are the core terms with precise definitions and connections to what you already know.

#### Features, Target, and Observations

**Features** (also called predictors, independent variables, inputs, or attributes) are the columns of your data that you use to make predictions. In the Chapter 26 customer feature matrix, these include `recency_days`, `frequency`, `monetary`, `tenure_days`, `rev_30d`, and all the product category and temporal features. Features are collected into a **feature matrix** X with shape (n_samples, n_features).

**Target** (also called the response, dependent variable, label, or outcome) is the column you are trying to predict. For the churn prediction problem, the target is a binary indicator: did the customer churn (1) or not (0)? The target is a **target vector** y with shape (n_samples,).

**Observations** (also called samples, instances, or examples) are the rows — one per customer in our case.

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# Simulate the Chapter 26 customer feature matrix
n_customers = 500

feature_matrix = pd.DataFrame({
    "recency_days":     rng.integers(1, 365, n_customers),
    "frequency":        rng.integers(1, 50, n_customers),
    "monetary":         rng.lognormal(8.5, 0.6, n_customers),
    "tenure_days":      rng.integers(30, 1825, n_customers),
    "rev_30d":          rng.lognormal(7.0, 0.8, n_customers),
    "rev_90d":          rng.lognormal(7.8, 0.7, n_customers),
    "n_products":       rng.integers(1, 8, n_customers),
    "pct_weekend":      rng.uniform(0, 0.5, n_customers),
    "is_active":        rng.choice([True, False], n_customers, p=[0.75, 0.25]),
    "region_East":      rng.integers(0, 2, n_customers),
    "region_West":      rng.integers(0, 2, n_customers),
    "region_North":     rng.integers(0, 2, n_customers),
})

# Binary churn target — constructed so high recency and low frequency → churn
churn_prob = 1 / (1 + np.exp(
    -(0.005 * feature_matrix["recency_days"]
      - 0.03  * feature_matrix["frequency"]
      - 0.000001 * feature_matrix["monetary"]
      + rng.normal(0, 0.5, n_customers))
))
feature_matrix["churned"] = (churn_prob > 0.5).astype(int)

# Extract X and y
X = feature_matrix.drop(columns=["churned"])
y = feature_matrix["churned"]

print(f"Feature matrix X: {X.shape}  (n_samples={X.shape[0]}, n_features={X.shape[1]})")
print(f"Target vector y:  {y.shape}  (class balance: {y.mean():.1%} churned)")
print(f"\nFeature columns: {list(X.columns)}")
```

#### Training Set, Test Set, and Validation Set

The most fundamental discipline in machine learning is the separation of data into distinct sets that serve distinct purposes:

**Training set:** The data the model learns from. The model sees both X and y, and adjusts its parameters to fit the relationship between them. A model's performance on its own training set is always optimistic — it has seen this data before.

**Test set:** Data held back from the model during training and used only at the very end to estimate how the model performs on genuinely new data. The test set is used exactly once. Using it more than once — to compare models, to tune hyperparameters, to make any decision that might improve the model — converts it from a test set into a validation set, destroying its validity as an unbiased performance estimate.

**Validation set:** Data used during the model development process to guide decisions that cannot be made using the training set alone — primarily hyperparameter selection. In practice, validation is usually done through cross-validation rather than a fixed held-out validation set, which is why cross-validation is the primary evaluation framework in this section.

```python
# The train-test split — the foundational data management decision
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size   = 0.20,     # Reserve 20% for the final test evaluation
    random_state = 42,      # Reproducibility
    stratify    = y         # Preserve class proportions in both sets
)

print(f"Training set:  {X_train.shape[0]:,} samples ({X_train.shape[0]/len(X):.0%})")
print(f"Test set:      {X_test.shape[0]:,}  samples ({X_test.shape[0]/len(X):.0%})")
print(f"\nClass balance:")
print(f"  Training: {y_train.mean():.1%} churned")
print(f"  Test:     {y_test.mean():.1%} churned")
print(f"\nstratify=y ensures class proportions are preserved in both sets ✓")
```

The `stratify=y` parameter is critical for classification problems. Without it, a random split might put most of the churned customers in one set, making the training distribution unrepresentative of the test distribution.

#### Model, Estimator, and Predictor

In scikit-learn's vocabulary:

- **Estimator:** Any object that learns from data — classifiers, regressors, preprocessors, and clustering algorithms are all estimators. Every estimator has a `.fit()` method.
- **Predictor:** An estimator that can also make predictions — has `.predict()` in addition to `.fit()`.
- **Model:** Loosely, any learned mapping from X to y — often used interchangeably with "estimator" in casual use.

The terminology is consistent across the entire scikit-learn ecosystem, which is why the same Pipeline and cross-validation code works regardless of which specific estimator you use.

#### Generalization: The Actual Goal

The most important concept in machine learning is one that is not about any specific algorithm:

**The goal of machine learning is not to fit the training data well. The goal is to generalize — to make accurate predictions on data the model has never seen.**

A model that memorizes the training data perfectly but fails on new data is useless for any practical purpose. A simpler model that captures the essential pattern and generalizes reliably is far more valuable.

This distinction drives every decision in the chapters that follow: why we use cross-validation instead of training accuracy, why we regularize to prevent overfitting, why we tune on validation data not test data, and why we evaluate once on the held-out test set at the very end. All of it serves the single purpose of estimating and maximizing generalization.

---

### 27.3 Connecting ML to Section 2 Statistics

If you have completed Section 2, you have already built significant ML intuition — you just did not call it that. Here are the explicit connections.

#### The Regression Model as the Simplest ML Model

In Chapter 13, you fitted a simple linear regression using `scipy.stats.linregress()`:

$$\hat{y} = \hat{\beta}_0 + \hat{\beta}_1 x$$

This is a machine learning model. The coefficients $\hat{\beta}_0$ and $\hat{\beta}_1$ are **parameters learned from training data**. Given a new value of x, the model produces a **prediction** $\hat{y}$. R² measured on held-out data is a **generalization metric**.

```python
from sklearn.linear_model import LinearRegression
from scipy import stats

# The same regression, two APIs
X_single = X_train[["recency_days"]].values
y_cont   = (X_train["monetary"] / 1000).values    # Use continuous revenue as target

# scipy.stats approach (Chapter 13)
slope, intercept, r, p, se = stats.linregress(X_single.ravel(), y_cont)
print(f"scipy.stats.linregress: slope={slope:.4f}, intercept={intercept:.4f}")

# scikit-learn approach (this section)
lr = LinearRegression()
lr.fit(X_single, y_cont)
print(f"sklearn LinearRegression: coef={lr.coef_[0]:.4f}, intercept={lr.intercept_:.4f}")
print("\nIdentical coefficients: the same OLS computation, different API ✓")

# The difference: sklearn's API plugs into Pipeline, cross-validation, GridSearchCV
# scipy's API provides p-values and standard errors for inference
print("\nKey difference:")
print("  scipy.stats.linregress → inference (p-values, confidence intervals)")
print("  sklearn LinearRegression → prediction (Pipeline, CV, GridSearchCV)")
```

#### Cross-Validation as the Sampling Distribution

In Chapter 11, you simulated the **sampling distribution of the mean** by repeatedly drawing samples from a population and computing the sample mean each time. The distribution of those sample means told you how much the estimate varied across samples.

Cross-validation does exactly the same thing for model performance. Instead of sampling from a population and computing a mean, you sample training/test splits from your dataset and compute model performance on each:

```python
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression

# Cross-validation: the sampling distribution of model performance
model = LogisticRegression(max_iter=1000, random_state=42)

cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")

print(f"5-fold cross-validation AUC scores:")
for i, score in enumerate(cv_scores, 1):
    print(f"  Fold {i}: {score:.4f}")

print(f"\nMean:   {cv_scores.mean():.4f}  ← our best estimate of true performance")
print(f"Std:    {cv_scores.std():.4f}  ← uncertainty in that estimate")
print(f"95% CI: [{cv_scores.mean() - 1.96*cv_scores.std():.4f}, "
      f"{cv_scores.mean() + 1.96*cv_scores.std():.4f}]")
print(f"\nThis is the sampling distribution concept from Chapter 11,")
print(f"applied to model performance instead of the sample mean.")
```

The mean of the cross-validation scores is our point estimate of generalization performance. The standard deviation is the standard error of that estimate — it quantifies how much the score varies across different training/test splits. A high standard deviation signals that the model is sensitive to which data it trains on — a sign of high variance.

#### Overfitting as a Statistical Concept

In Chapter 12, section 12.9, you learned about **p-hacking**: running many analyses and reporting only the ones that produce p < 0.05. The problem is that with enough random variation, some result will look significant purely by chance — and if you keep looking until you find one, you will report a false positive.

Overfitting is the ML equivalent. A model with enough parameters can "find" patterns in the training data that are pure noise — coincidental correlations that will not hold on new data. Reporting the training accuracy of such a model is like reporting a p-hacked result: it looks great on the data you used to find it, and it fails on any new data.

#### The Test Set as an Unbiased Estimate

In Chapter 12, you learned about holding out data for hypothesis testing: you set the significance threshold before looking at the data, run the test, and report the result. Using the same data to both discover a hypothesis and test it produces circular, invalid inference.

The machine learning equivalent is the test set rule: train on training data, tune on validation data (cross-validation), and evaluate on the test set **once**, at the very end. Any deviation from this rule — looking at test set performance to guide a modeling decision — converts the test set into a validation set and invalidates it as an unbiased estimator of generalization.

#### Regularization as Complexity Penalty

In Chapter 12 section 12.9, you saw that with enough tests, some result will be significant by chance — and Bonferroni correction addresses this by penalizing for the number of tests. Regularization in ML does the same thing for model parameters: it adds a penalty term to the loss function that discourages large parameter values, preventing the model from fitting noise.

```
Standard OLS:        minimize   Σ(y - ŷ)²
Ridge (L2):          minimize   Σ(y - ŷ)² + α Σβ²
Lasso (L1):          minimize   Σ(y - ŷ)² + α Σ|β|
```

The regularization strength α is the penalty: larger α means stronger penalty means simpler model. This is not a heuristic — it is a principled tool for controlling the bias-variance tradeoff (Chapter 31).

---

### 27.4 The scikit-learn API: Fit, Predict, Score

#### The Estimator Interface

The single most important design decision in scikit-learn is its consistent interface: **every estimator supports the same three methods**.

- `.fit(X, y)` — learn from labelled data (supervised) or from data alone (unsupervised)
- `.predict(X)` — apply the learned model to produce predictions
- `.score(X, y)` — evaluate the model's predictions against true labels

This consistency is not cosmetic. It is what makes `Pipeline`, `cross_val_score`, `GridSearchCV`, and every other model-agnostic tool in scikit-learn possible. A Pipeline does not care whether its final estimator is a LinearRegression or a GradientBoostingClassifier — it calls `.fit()`, `.predict()`, and `.score()` the same way.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# The three-method interface — identical for every estimator
model = LogisticRegression(max_iter=1000, random_state=42)

# Step 1: Fit — learn from training data
model.fit(X_train, y_train)
print(f"Fitted: {model.__class__.__name__}")
print(f"  Learned coefficients: {model.coef_.shape}")
print(f"  Intercept: {model.intercept_[0]:.4f}")

# Step 2: Predict — apply to new data
y_pred = model.predict(X_test)
print(f"\nPredictions on test set: {y_pred.shape}")
print(f"  Predicted 0 (no churn): {(y_pred == 0).sum()}")
print(f"  Predicted 1 (churn):    {(y_pred == 1).sum()}")

# Step 3: Score — evaluate
train_accuracy = model.score(X_train, y_train)
test_accuracy  = model.score(X_test, y_test)
print(f"\nAccuracy:")
print(f"  Training: {train_accuracy:.4f}")
print(f"  Test:     {test_accuracy:.4f}")
print(f"  Gap:      {train_accuracy - test_accuracy:.4f}")
```

#### Predict vs. Predict_proba

For classification models, scikit-learn provides two prediction methods:

```python
# .predict() returns hard class labels (0 or 1)
y_pred_labels = model.predict(X_test)
print(f"predict() output type:   {type(y_pred_labels)}, dtype: {y_pred_labels.dtype}")
print(f"First 10 labels:         {y_pred_labels[:10]}")

# .predict_proba() returns probability estimates for each class
y_pred_proba = model.predict_proba(X_test)
print(f"\npredict_proba() shape:   {y_pred_proba.shape}  (samples × classes)")
print(f"Columns:                 [P(no churn), P(churn)]")
print(f"First 5 rows:")
for i in range(5):
    print(f"  Sample {i}: P(no churn)={y_pred_proba[i, 0]:.3f}, "
          f"P(churn)={y_pred_proba[i, 1]:.3f}")

# The churn probability — what most business decisions use
churn_probability = y_pred_proba[:, 1]
print(f"\nChurn probability statistics:")
print(f"  Mean:    {churn_probability.mean():.3f}")
print(f"  Median:  {np.median(churn_probability):.3f}")
print(f"  > 0.5:   {(churn_probability > 0.5).sum()} customers")
```

The distinction matters enormously for business use: `.predict()` gives a binary classification, but `.predict_proba()` gives the confidence of that classification. A customer with churn probability 0.51 and a customer with probability 0.95 are both predicted to churn — but the business response should be very different. High-probability churners get immediate intervention; borderline cases get monitoring.

#### A First Complete Example

```python
from sklearn.metrics import roc_auc_score, classification_report

# The complete three-step workflow
print("First Complete ML Example:")
print("=" * 55)

# 1. Fit
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)
print(f"1. Fitted on {len(X_train):,} training samples")

# 2. Predict
y_pred        = model.predict(X_test)
y_pred_proba  = model.predict_proba(X_test)[:, 1]
print(f"2. Predicted {len(X_test):,} test samples")

# 3. Evaluate
train_acc = model.score(X_train, y_train)
test_acc  = model.score(X_test,  y_test)
test_auc  = roc_auc_score(y_test, y_pred_proba)

print(f"3. Evaluated:")
print(f"   Training accuracy: {train_acc:.4f}")
print(f"   Test accuracy:     {test_acc:.4f}")
print(f"   Test AUC-ROC:      {test_auc:.4f}")
print()
print(classification_report(y_test, y_pred,
                              target_names=["Not Churned","Churned"]))
```

This is the complete ML workflow in eight lines of code. Everything in the chapters that follow is either a refinement of the preprocessing step (Chapters 28, 31–33), a refinement of the evaluation step (Chapters 29, 34), or a refinement of the model selection step (Chapters 30, 32–33). The fundamental three-step structure never changes.

---

### 27.5 The Bias-Variance Tradeoff: An Analyst's Intuition

The bias-variance tradeoff is the central concept in supervised machine learning. Every decision about model complexity, regularization strength, training set size, and feature selection is ultimately a decision about where to position a model on the bias-variance spectrum.

#### Definitions

**Bias** is the systematic error of a model — the error that persists across all training datasets, reflecting the model's inability to capture the true pattern in the data. A linear model fitted to non-linear data has high bias: no matter how much data you give it, it will consistently make predictions that are off in the same direction.

**Variance** is the sensitivity of a model to the specific training data it was given. A high-variance model — like an unpruned decision tree — changes dramatically when trained on different samples of the data. Fitted to one training set, it memorizes the noise in that set. Fitted to a different training set, it memorizes different noise.

**Irreducible error** is the noise that is inherent in the data — measurement error, unmeasured variables, fundamental randomness — that no model can eliminate.

The expected test error of any model decomposes as:

$$\text{Expected Test Error} = \text{Bias}^2 + \text{Variance} + \text{Irreducible Error}$$

This is not a metaphor — it is a mathematical theorem. The tradeoff between bias and variance is real: methods that reduce bias (more complex models, more features) tend to increase variance, and vice versa.

#### Visual Demonstration

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

rng_demo = np.random.default_rng(42)

# True function: a sinusoidal relationship
def true_function(x):
    return np.sin(1.5 * np.pi * x)

# Generate training and test data with noise
n_train = 25
x_train = rng_demo.uniform(0, 1, n_train)
y_train_noise = true_function(x_train) + rng_demo.normal(0, 0.2, n_train)

x_test  = np.linspace(0, 1, 200)
y_test  = true_function(x_test)

# Fit polynomial models of increasing degree
degrees = [1, 3, 9, 15]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for ax, degree in zip(axes.flat, degrees):
    pipeline = Pipeline([
        ("poly",  PolynomialFeatures(degree=degree, include_bias=False)),
        ("model", LinearRegression())
    ])
    pipeline.fit(x_train.reshape(-1, 1), y_train_noise)

    y_train_pred = pipeline.predict(x_train.reshape(-1, 1))
    y_test_pred  = pipeline.predict(x_test.reshape(-1, 1))

    train_mse = mean_squared_error(y_train_noise, y_train_pred)
    test_mse  = mean_squared_error(y_test,        y_test_pred)

    # Determine status
    if degree == 1:
        status = "UNDERFITTING\n(High Bias, Low Variance)"
        color  = "tomato"
    elif degree == 3:
        status = "GOOD FIT\n(Balanced Bias-Variance)"
        color  = "mediumseagreen"
    else:
        status = "OVERFITTING\n(Low Bias, High Variance)"
        color  = "steelblue"

    # Plot
    ax.scatter(x_train, y_train_noise, color="grey", alpha=0.7,
               s=40, label="Training data", zorder=5)
    ax.plot(x_test, y_test, color="black", linewidth=2,
            linestyle="--", label="True function", zorder=4)
    ax.plot(x_test, y_test_pred, color=color, linewidth=2.5,
            label=f"Degree {degree} polynomial", zorder=3)

    ax.set_title(f"Degree {degree} — {status}\n"
                 f"Train MSE: {train_mse:.4f}  |  Test MSE: {test_mse:.4f}",
                 fontsize=11)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(fontsize=9)
    ax.set_ylim(-2, 2)

plt.suptitle("Bias-Variance Tradeoff: Polynomial Regression with Increasing Degree",
             fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("outputs/bias_variance_demonstration.png", dpi=150, bbox_inches="tight")
plt.show()
```

**Reading the four panels:**

- **Degree 1 (underfitting, high bias):** The model cannot capture the sinusoidal shape. Training error is high; test error is high. Both tell the same story: the model is too simple.

- **Degree 3 (good fit, balanced):** The model captures the essential shape without memorizing the noise. Training error is moderate; test error is similar. This is the goal.

- **Degree 9 (overfitting, high variance):** The model has memorized the training noise perfectly. Training error is very low; test error is much higher. The gap between training and test error is the diagnostic signal.

- **Degree 15 (severe overfitting):** The model is wildly oscillating between training points — it has memorized every noise fluctuation. Practically useless for prediction.

#### Diagnosing From Error Patterns

```python
# Quantify the bias-variance tradeoff across polynomial degrees
from sklearn.model_selection import cross_val_score

degrees = range(1, 16)
train_errors = []
cv_errors    = []

X_demo = x_train.reshape(-1, 1)

for degree in degrees:
    pipe = Pipeline([
        ("poly",  PolynomialFeatures(degree=degree, include_bias=False)),
        ("model", LinearRegression())
    ])

    # Training error (in-sample — optimistic)
    pipe.fit(X_demo, y_train_noise)
    train_pred   = pipe.predict(X_demo)
    train_mse    = mean_squared_error(y_train_noise, train_pred)
    train_errors.append(train_mse)

    # CV error (out-of-sample — honest estimate of generalization)
    cv_mse = -cross_val_score(pipe, X_demo, y_train_noise,
                               cv=5, scoring="neg_mean_squared_error").mean()
    cv_errors.append(cv_mse)

# Plot the bias-variance diagnostic chart
fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(list(degrees), train_errors, "o-",
        color="steelblue", linewidth=2, markersize=7, label="Training error")
ax.plot(list(degrees), cv_errors, "s-",
        color="tomato",    linewidth=2, markersize=7, label="CV error (test proxy)")

# Annotate the regions
ax.axvspan(0.5, 2.5, alpha=0.08, color="tomato",
           label="Underfitting zone (high bias)")
ax.axvspan(2.5, 5.5, alpha=0.08, color="mediumseagreen",
           label="Sweet spot")
ax.axvspan(5.5, 15.5, alpha=0.08, color="steelblue",
           label="Overfitting zone (high variance)")

ax.axvline(3, color="mediumseagreen", linestyle="--",
           linewidth=1.5, label="Optimal degree (≈3)")

ax.set_xlabel("Polynomial Degree", fontsize=12)
ax.set_ylabel("Mean Squared Error", fontsize=12)
ax.set_title("Bias-Variance Tradeoff Diagnostic Chart\n"
             "Training error decreases monotonically; CV error has a minimum",
             fontsize=12)
ax.legend(loc="upper right", fontsize=9)
ax.set_xlim(0.5, 15.5)
ax.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig("outputs/bias_variance_diagnostic.png", dpi=150, bbox_inches="tight")
plt.show()

print("Key diagnostic patterns:")
print(f"  Degree  1: Train MSE={train_errors[0]:.3f}, CV MSE={cv_errors[0]:.3f}"
      f"  → Both high → UNDERFITTING")
print(f"  Degree  3: Train MSE={train_errors[2]:.3f}, CV MSE={cv_errors[2]:.3f}"
      f"  → Both low  → GOOD FIT")
print(f"  Degree  9: Train MSE={train_errors[8]:.3f}, CV MSE={cv_errors[8]:.3f}"
      f"  → Large gap → OVERFITTING")
```

The diagnostic chart reveals the central pattern of supervised machine learning:

- **Training error decreases monotonically** as model complexity increases — a more complex model can always fit the training data better
- **Cross-validation error has a minimum** — at some complexity, the model starts memorizing training noise and generalizes worse
- **The optimal model** is at the bottom of the CV error curve, not at the bottom of the training error curve

The gap between training error and CV error is the **variance signal**: large gap means overfitting; small gap means either good generalization or underfitting (check whether CV error itself is low or high).

#### The Analyst's Decision Heuristic

Given the bias-variance tradeoff, how should an analyst approach model selection in practice? Here is the guiding principle:

**Start with the simplest model that could plausibly capture the pattern. Add complexity only when validation error justifies it.**

```
Observed pattern                          Action
─────────────────────────────────────────────────────────────
Both training and CV error are high        Increase model complexity
                                           Add features
                                           Engineer new features

Training error is low,                    Regularize (Chapter 30-31)
CV error is high (large gap)              Reduce model complexity
                                           Get more training data
                                           Remove noisy features

Both training and CV error are low        You are done
(and close to each other)

Both training and CV error are            Nothing can help —
close but irreducibly high                the signal is not in the features
```

This heuristic will guide every modeling decision in Chapters 29 through 33.

---

### Chapter Summary

This chapter has established the conceptual foundation for everything that follows in Section 5:

- **Machine learning** is the discipline of learning patterns from data. Supervised learning — the focus of this section — uses labelled training examples (X, y pairs) to learn a function that predicts y from X on new data.
- **The goal is generalization**, not training fit. A model that memorizes training data but fails on new data is useless. Every design decision in ML serves the goal of generalizing well to unseen examples.
- **The vocabulary of supervised learning** — features, target, training set, test set, estimator, fit, predict, score — is precise and consistent in scikit-learn. Using the terms correctly prevents a significant amount of confusion.
- **The connections to Section 2** are direct: the regression model from Chapter 13 is a scikit-learn estimator; cross-validation is the sampling distribution applied to model performance; overfitting is statistical p-hacking; regularization is complexity penalization.
- **The scikit-learn API** has three methods on every estimator: `.fit()`, `.predict()`, `.score()`. This consistency enables composability through Pipeline, cross-validation, and hyperparameter search.
- **The bias-variance tradeoff** is the fundamental constraint of supervised learning. Complex models have low bias but high variance (overfitting). Simple models have high bias but low variance (underfitting). The sweet spot is the model complexity that minimizes cross-validation error.
- **The diagnostic pattern** — training error decreases monotonically; CV error has a minimum — is the compass for every modeling decision in this section.

---

### Key Terms

**Supervised learning** — ML where every training example has a known label (y). The model learns the mapping from X to y from labelled examples.

**Features (X)** — The input columns used to make predictions. Arranged as a matrix of shape (n_samples, n_features).

**Target (y)** — The column being predicted. A vector of shape (n_samples,). For regression: continuous. For classification: discrete classes.

**Training set** — The labelled data the model learns from. Performance on the training set is always optimistic.

**Test set** — Held-out data used exactly once to evaluate final model performance. Provides an unbiased estimate of generalization.

**Generalization** — The ability to make accurate predictions on data not seen during training. The actual goal of supervised learning.

**Estimator** — Any scikit-learn object that learns from data via `.fit()`.

**Predictor** — An estimator that also produces predictions via `.predict()`.

**`.fit(X_train, y_train)`** — Learns model parameters from training data.

**`.predict(X_test)`** — Applies the learned model to produce predictions on new data.

**`.score(X_test, y_test)`** — Computes the default evaluation metric.

**`.predict_proba(X_test)`** — Returns probability estimates for each class (classification only).

**Bias** — Systematic error — the error that persists regardless of training set size. Caused by a model that is too simple to capture the true pattern.

**Variance** — Sensitivity to the training data — how much the model changes when trained on different samples. Caused by a model that is too complex.

**Bias-variance tradeoff** — The fundamental tension: reducing bias tends to increase variance and vice versa. The goal is the model complexity that minimizes total test error.

**Underfitting** — High bias, low variance. Both training and validation errors are high. The model is too simple.

**Overfitting** — Low bias, high variance. Training error is low; validation error is much higher. The model has memorized training noise.

**Irreducible error** — The noise inherent in the data that no model can remove. The floor on test error.

---

### Review Questions

1. What is the difference between supervised and unsupervised learning? Give one example of each that is relevant to a business analytics context.
2. Why is training accuracy an unreliable measure of model quality? What should be used instead, and why?
3. A student builds a logistic regression model that achieves 97% accuracy on training data and 61% accuracy on test data. What does this pattern indicate, and what are three possible remedies?
4. Explain the relationship between the sampling distribution of the mean (Chapter 11) and cross-validation scores. What does the standard deviation of CV scores tell you?
5. You fit a degree-1 polynomial and a degree-12 polynomial to the same dataset. The degree-12 model has much lower training error. Does this mean it is a better model? Explain using the bias-variance tradeoff.
6. `model.predict()` and `model.predict_proba()` are both available for a logistic regression classifier. A marketing team wants to prioritize customers for a retention call based on churn risk. Which output would you provide them, and why?

---

### Exercises

**Exercise 27.1 — Vocabulary in Context**

Using the Chapter 26 feature matrix (or the simulated version from this chapter):
1. Identify X (features) and y (target) and print their shapes
2. Perform a stratified 80/20 train-test split
3. Verify that the class proportions in training and test sets match the overall proportions (within 1%)
4. Write a three-sentence Markdown description of what the training set, validation set, and test set are each used for in this project

**Exercise 27.2 — The Three-Method Interface**

Fit three different classifiers to the training data: `LogisticRegression`, `DecisionTreeClassifier`, and a `DummyClassifier(strategy="most_frequent")`. For each:
1. Call `.fit(X_train, y_train)`
2. Call `.predict(X_test)` and count the predictions for each class
3. Call `.score(X_test, y_test)` and report the result
4. Call `.predict_proba(X_test)[:, 1]` and report the mean predicted churn probability

Write a Markdown paragraph noting: which model has the largest training/test accuracy gap? What does that suggest?

**Exercise 27.3 — Bias-Variance Visualization**

Reproduce the polynomial regression bias-variance demonstration from section 27.5 on a different synthetic dataset of your own creation (use a different true function — try a quadratic, exponential, or step function). Identify: at what polynomial degree is the CV error minimized? Does the optimal degree change when you change the noise level (try σ = 0.05 vs. σ = 0.5)?

**Exercise 27.4 — The Diagnostic Chart**

Extend the diagnostic chart from section 27.5 to show:
1. CV error with error bars (mean ± 1 std across folds)
2. A vertical line at the optimal degree (lowest CV error)
3. Annotation text labeling the underfitting, sweet spot, and overfitting zones

**Exercise 27.5 — Statistics-to-ML Translation**

For each of the following statistical concepts from Section 2, write two to three sentences explaining its direct equivalent in machine learning:
1. The sampling distribution of the mean (Chapter 11)
2. The held-out test set in hypothesis testing (Chapter 12, section 12.1)
3. The p-hacking problem (Chapter 12, section 12.9)
4. The R² coefficient of determination (Chapter 13)
5. The log-transformation for skewed features (Chapter 10)

---

### Challenge Problem

**Exercise 27.6 — Simulating the Bias-Variance Decomposition**

The bias-variance decomposition states that Expected Test MSE = Bias² + Variance + Irreducible Error. This can be demonstrated numerically through simulation.

Write a function `bias_variance_decomposition(degree, n_simulations=200, n_train=25, noise_level=0.2)` that:

1. Draws `n_simulations` different training datasets of size `n_train` from the same true function (with Gaussian noise of `noise_level`)
2. Fits a polynomial of the specified `degree` to each training dataset
3. For a fixed set of test points, computes the prediction from each fitted model
4. Computes:
   - **Bias²:** the squared difference between the average prediction and the true function value, averaged over test points
   - **Variance:** the variance of predictions across all trained models, averaged over test points
   - **Noise:** estimated as the average squared noise (`noise_level²`)
   - **Total expected error:** Bias² + Variance + Noise
   - **Empirical average test MSE:** computed directly from the simulation

5. Returns all five quantities and verifies that `Bias² + Variance + Noise ≈ Empirical MSE`

Apply your function to degrees 1 through 12. Plot Bias², Variance, and their sum (Bias² + Variance) against degree. Mark the degree with the minimum total error.

*This exercise turns the bias-variance tradeoff from a concept into a number you can compute. Few ML textbooks include a numerical demonstration of the decomposition at this level — understanding it deeply is a genuine differentiator for an analyst working with complex models.*

---

> **Looking Ahead:** Chapter 28 takes the conceptual framework from this chapter and builds the complete scikit-learn Pipeline — the infrastructure that connects data preprocessing to model fitting to evaluation in a single, composable, leakage-proof object. The `ColumnTransformer` handles different types of features differently; the `Pipeline` chains preprocessing and modeling into one reusable unit. These are the tools that make everything in Chapters 29–36 possible.

---

*Chapter 27 of 36 — Section 5: Predictive Modeling with Scikit-learn*
*Next: Chapter 28 — The Predictive Modeling Pipeline*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-5)**</sub>

---


## Chapter 28: The Predictive Modeling Pipeline

### Learning Objectives

By the end of this chapter, you will be able to:

1. Extract a feature matrix X and target vector y from a Pandas DataFrame correctly
2. Perform a stratified train-test split and explain the `stratify` parameter
3. Explain data leakage — what it is, how it occurs, and why it invalidates model evaluation
4. Apply `StandardScaler`, `MinMaxScaler`, `RobustScaler`, and `PowerTransformer` to numeric features, choosing based on the feature's distribution and the model type
5. Apply `OrdinalEncoder` and `OneHotEncoder` to categorical features
6. Build a `ColumnTransformer` that applies different preprocessing to different column types simultaneously
7. Assemble a complete `Pipeline` combining `ColumnTransformer` and a model estimator
8. Fit a pipeline, make predictions, and evaluate — all through the single pipeline object
9. Access fitted pipeline components via `named_steps` to inspect learned parameters

---

### Introduction

Chapter 27 established the conceptual framework: supervised learning, the three-phase workflow (fit, predict, score), the bias-variance tradeoff, and the critical distinction between training performance and generalization. This chapter builds the technical infrastructure that makes that framework work reliably in practice.

The central problem this chapter solves is **data leakage** — the silent contamination of model evaluation that occurs when information from the test set bleeds into training. It is the most common and most damaging mistake in applied machine learning, and it is caused by preprocessing.

Here is the scenario that creates leakage: you have a DataFrame with missing values. You impute the missing values using the column median — computed across the entire dataset. Then you split into train and test. The test set's missing values were imputed using a median that included the test set's own data. When you evaluate the model on the test set, you are evaluating it on data that was partially involved in the preprocessing decisions. The evaluation is optimistic by an unknown amount.

The `Pipeline` object in scikit-learn exists specifically to prevent this. When preprocessing steps are inside a Pipeline, scikit-learn fits all preprocessing on the training data alone and applies the fitted transformations to the test data. The test set never touches the preprocessing fit — it is the holdout it is supposed to be.

Every model you build from this chapter forward will be built inside a Pipeline. This is not a style preference — it is the only way to guarantee that your model evaluations are honest.

---

### 28.1 The Feature Matrix and Target Vector

#### Extracting X and y

scikit-learn works with arrays, not DataFrames — though it accepts DataFrames as input for most operations. The convention is:

- **X** (capital): the feature matrix, shape `(n_samples, n_features)` — a 2D array or DataFrame
- **y** (lowercase): the target vector, shape `(n_samples,)` — a 1D array or Series

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# ── Reconstruct the Chapter 26 customer feature matrix ──────────
n = 500

feature_matrix = pd.DataFrame({
    # Numeric features
    "recency_days":     rng.integers(1, 365, n).astype(float),
    "frequency":        rng.integers(1, 50, n).astype(float),
    "monetary":         rng.lognormal(8.5, 0.7, n),
    "tenure_days":      rng.integers(30, 1825, n).astype(float),
    "rev_30d":          rng.lognormal(7.0, 0.8, n),
    "rev_90d":          rng.lognormal(7.8, 0.6, n),
    "n_products":       rng.integers(1, 8, n).astype(float),
    "pct_weekend":      rng.uniform(0, 0.5, n),
    "purchase_rate":    rng.lognormal(-1.5, 0.8, n),
    # Categorical features
    "region":           rng.choice(["East","West","North","South"], n),
    "tier":             rng.choice(["Bronze","Silver","Gold","Platinum"], n,
                                    p=[0.45, 0.30, 0.18, 0.07]),
    # Boolean feature
    "is_active":        rng.choice([0, 1], n, p=[0.25, 0.75]),
})

# Inject some realistic missing values
for col in ["rev_30d", "n_products", "pct_weekend"]:
    missing_idx = rng.choice(n, size=int(n * 0.05), replace=False)
    feature_matrix.loc[missing_idx, col] = np.nan

# Construct churn target
churn_logit = (
      0.005 * feature_matrix["recency_days"]
    - 0.04  * feature_matrix["frequency"]
    - 0.000001 * feature_matrix["monetary"]
    + 0.8   * (feature_matrix["tier"] == "Bronze").astype(float)
    - 0.5   * feature_matrix["is_active"]
    + rng.normal(0, 0.8, n)
)
churn_prob = 1 / (1 + np.exp(-churn_logit))
feature_matrix["churned"] = (churn_prob > 0.45).astype(int)

print(f"Feature matrix: {feature_matrix.shape}")
print(f"Churn rate: {feature_matrix['churned'].mean():.1%}")
print(f"\nColumn dtypes:")
print(feature_matrix.dtypes.to_string())
```

#### Separating Features from Target

```python
# Define feature groups — critical for the ColumnTransformer later
TARGET_COL  = "churned"

NUMERIC_COLS = [
    "recency_days", "frequency", "monetary", "tenure_days",
    "rev_30d", "rev_90d", "n_products", "pct_weekend", "purchase_rate"
]
CATEGORICAL_COLS = ["region", "tier"]
BOOLEAN_COLS     = ["is_active"]

FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS + BOOLEAN_COLS

# Extract X and y
X = feature_matrix[FEATURE_COLS]
y = feature_matrix[TARGET_COL]

print(f"X shape: {X.shape}  (n_samples={X.shape[0]}, n_features={X.shape[1]})")
print(f"y shape: {y.shape}")
print(f"\nX dtypes:\n{X.dtypes.to_string()}")
print(f"\nMissing values in X:")
missing = X.isnull().sum()
print(missing[missing > 0].to_string())
```

#### Why scikit-learn Requires Numeric Input

scikit-learn algorithms operate on numerical arrays. A string value like `"East"` cannot be added, subtracted, or multiplied — the mathematical operations that underlie every ML algorithm require numbers. This is why:

- String categorical columns must be encoded before model fitting
- Boolean columns stored as Python `bool` must be cast to integer
- Datetime columns must be converted to numeric representations (days since reference, cyclical encodings)

The type conversion work from Chapter 17 and the encoding work in sections 28.3–28.4 are what bridge the gap between your Pandas DataFrame and scikit-learn's numerical requirements.

---

### 28.2 Train-Test Split

#### The Basic Split

```python
# Stratified 80/20 split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size    = 0.20,
    random_state = 42,
    stratify     = y       # Preserve class proportions
)

print(f"Split results:")
print(f"  Training:   {X_train.shape[0]:,} samples  ({X_train.shape[0]/len(X):.0%})")
print(f"  Test:       {X_test.shape[0]:,}  samples  ({X_test.shape[0]/len(X):.0%})")
print(f"\nChurn rate preservation (stratify=y):")
print(f"  Full dataset: {y.mean():.3f}")
print(f"  Training:     {y_train.mean():.3f}")
print(f"  Test:         {y_test.mean():.3f}")
```

#### Why `stratify` Matters

Without stratification, a random split might place an unrepresentative proportion of churned customers in the test set purely by chance. For a dataset with 30% churn, you might get 20% in one set and 40% in another. The model trains on data with one class distribution and is tested on data with a different distribution — the evaluation reflects this mismatch, not model quality.

`stratify=y` guarantees that both sets have approximately the same class proportions as the full dataset, making the comparison fair.

```python
# Demonstrate the risk without stratify
np.random.seed(99)
splits = []
for _ in range(1000):
    _, _, y_tr, y_te = train_test_split(X, y, test_size=0.20)
    splits.append({"train_rate": y_tr.mean(), "test_rate": y_te.mean()})
splits_df = pd.DataFrame(splits)

print("Without stratify (1000 random splits):")
print(f"  Test churn rate: {splits_df['test_rate'].min():.3f} to "
      f"{splits_df['test_rate'].max():.3f}")
print(f"  Std of test rate: {splits_df['test_rate'].std():.4f}")
print(f"\nWith stratify=y: always ≈ {y.mean():.3f} (guaranteed)")
```

#### Data Leakage: The Core Problem

Data leakage is the introduction of information from outside the training set into the model training process. It is the most common cause of the following frustrating pattern: a model achieves excellent performance during development but performs poorly when deployed. The gap exists because the training/evaluation process was inadvertently optimistic.

**How preprocessing causes leakage:**

```python
# ── WRONG: This is data leakage ──────────────────────────────────

# Fitting the scaler on the FULL dataset (including test set)
scaler_wrong = StandardScaler()
X_scaled_wrong = scaler_wrong.fit_transform(X)    # Sees all data including test

# Splitting after scaling
X_tr_wrong, X_te_wrong, y_tr, y_te = train_test_split(
    X_scaled_wrong[NUMERIC_COLS], y, test_size=0.20, random_state=42
)

# The scaler learned the mean and std from the full dataset,
# including the 100 test observations.
# The test set has been "peeked at" — its statistics influenced the scaling.

# ── CORRECT: No leakage ──────────────────────────────────────────

# Split first, then fit scaler ONLY on training data
X_num_train = X_train[NUMERIC_COLS]
X_num_test  = X_test[NUMERIC_COLS]

scaler_correct = StandardScaler()
scaler_correct.fit(X_num_train)           # Learn mean/std from training only
X_num_train_scaled = scaler_correct.transform(X_num_train)   # Apply to train
X_num_test_scaled  = scaler_correct.transform(X_num_test)    # Apply to test

print("Leakage-free scaling:")
print(f"  Scaler learned from: {len(X_num_train):,} training samples only")
print(f"  Mean learned: {scaler_correct.mean_[:3].round(2)}  (first 3 features)")
print(f"  Applied to test set: {len(X_num_test):,} samples")
```

The numbers look similar — the leakage effect is usually small, especially with large datasets. But it is systematically optimistic, and it grows larger as:
- The dataset gets smaller (more influence of each test observation on statistics)
- The preprocessing becomes more sophisticated (imputation, target encoding)
- More models are compared against the same "contaminated" test set

The `Pipeline` object eliminates this entire class of errors automatically.

#### The Golden Rule

> **Fit preprocessing on training data. Transform both training and test data using that fit. Never fit on test data.**

This rule is so important that scikit-learn's Pipeline is specifically designed to enforce it automatically. When you call `pipeline.fit(X_train, y_train)`, every transformer in the Pipeline is fitted on `X_train`. When you call `pipeline.predict(X_test)` or `pipeline.score(X_test, y_test)`, each transformer applies its training-data fit to transform `X_test`. The test set never contaminates the fit.

---

### 28.3 Preprocessing Numerical Features

Numerical preprocessing transforms raw feature values into a form that machine learning algorithms can work with effectively. The choice of preprocessing depends on both the feature's distribution and the model type.

#### StandardScaler: Z-Score Normalization

`StandardScaler` subtracts the mean and divides by the standard deviation, producing features with mean 0 and standard deviation 1 — the z-score transformation from Chapter 11:

$$z = \frac{x - \bar{x}}{s}$$

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.preprocessing import PowerTransformer
import matplotlib.ticker as ticker

# Demonstrate the effect of each scaler on a skewed feature (monetary)
monetary_train = X_train[["monetary"]].copy()

scalers = {
    "StandardScaler\n(z-score)":     StandardScaler(),
    "MinMaxScaler\n([0, 1])":        MinMaxScaler(),
    "RobustScaler\n(IQR-based)":     RobustScaler(),
    "PowerTransformer\n(Yeo-Johnson)": PowerTransformer(method="yeo-johnson"),
}

fig, axes = plt.subplots(2, 4, figsize=(18, 8))

# Original distribution
for ax in axes[:, 0]:
    ax.hist(monetary_train["monetary"], bins=40,
            color="grey", alpha=0.7, edgecolor="white")
axes[0, 0].set_title("Original\n(monetary — right-skewed)", fontsize=10)
axes[1, 0].set_visible(False)

# Each scaler
for col_idx, (name, scaler) in enumerate(scalers.items(), start=1):
    scaled = scaler.fit_transform(monetary_train)

    # Histogram
    axes[0, col_idx].hist(scaled, bins=40,
                           color="steelblue", alpha=0.75, edgecolor="white")
    axes[0, col_idx].set_title(name, fontsize=10)
    axes[0, col_idx].set_xlabel("Scaled value")

    # Statistics
    stats_text = (f"Mean:  {scaled.mean():.3f}\n"
                  f"Std:   {scaled.std():.3f}\n"
                  f"Min:   {scaled.min():.3f}\n"
                  f"Max:   {scaled.max():.3f}")
    axes[1, col_idx].text(0.1, 0.5, stats_text, transform=axes[1, col_idx].transAxes,
                           fontsize=10, family="monospace", va="center")
    axes[1, col_idx].axis("off")

axes[0, 0].set_xlabel("Raw value ($)")
axes[0, 0].set_ylabel("Count")

plt.suptitle("Numerical Preprocessing: Four Scalers on the Same Feature",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/scaler_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### When to Use Each Scaler

| Scaler | Formula | Use when |
|---|---|---|
| `StandardScaler` | $(x - \mu) / \sigma$ | Default for linear models and neural networks; assumes roughly normal distribution |
| `MinMaxScaler` | $(x - x_{min}) / (x_{max} - x_{min})$ | When you need values in [0, 1]; sensitive to outliers |
| `RobustScaler` | $(x - Q_2) / IQR$ | When outliers are present; uses median and IQR instead of mean and std |
| `PowerTransformer` | Box-Cox or Yeo-Johnson | When features are severely skewed; makes distributions more normal |

```python
# Practical rule: which models need scaling?
print("Does this model type require feature scaling?\n")
print(f"{'Model type':<30} {'Requires scaling?':<20} {'Why'}")
print("-" * 90)
models_scaling = [
    ("Linear/Logistic Regression",   "YES",  "Coefficients are on different scales without it"),
    ("Ridge / Lasso",                "YES",  "Regularization penalty is scale-dependent"),
    ("Support Vector Machine",       "YES",  "Distance-based; scale distorts margins"),
    ("K-Nearest Neighbors",          "YES",  "Distance-based; large-scale features dominate"),
    ("Neural Networks",              "YES",  "Gradient descent converges much faster"),
    ("Decision Tree",                "NO",   "Split thresholds are scale-invariant"),
    ("Random Forest",                "NO",   "Tree-based; scale doesn't affect splits"),
    ("Gradient Boosting",            "NO",   "Tree-based; scale doesn't affect splits"),
    ("Naive Bayes",                  "NO",   "Probability-based; scale doesn't affect probabilities"),
]
for model, required, reason in models_scaling:
    print(f"  {model:<30} {required:<20} {reason}")
```

#### The Fit-Then-Transform Pattern

The critical implementation discipline — fitting only on training data:

```python
# Always: fit on train, transform both
scaler = StandardScaler()
scaler.fit(X_train[NUMERIC_COLS])          # Learn parameters from training data

# Store what was learned
print(f"Learned from {len(X_train):,} training samples:")
for col, mean, std in zip(NUMERIC_COLS[:4],
                           scaler.mean_[:4],
                           scaler.scale_[:4]):
    print(f"  {col:<20} mean={mean:>10.2f}  std={std:>10.2f}")

# Apply to train (in-sample)
X_num_train_sc = scaler.transform(X_train[NUMERIC_COLS])

# Apply to test (out-of-sample) — using parameters learned from training only
X_num_test_sc  = scaler.transform(X_test[NUMERIC_COLS])

# Verify: the scaler's learned mean is not the same as the test set mean
print(f"\nScaler learned mean of 'recency_days':  {scaler.mean_[0]:.2f}")
print(f"Actual test set mean of 'recency_days':  "
      f"{X_test['recency_days'].mean():.2f}")
print(f"(These differ because the scaler was fit on training data only)")
```

#### Handling Missing Values Before Scaling

scikit-learn scalers cannot handle `NaN` values. Missing values must be imputed first:

```python
from sklearn.impute import SimpleImputer

# Check what's missing
print("Missing values in numeric training features:")
print(X_train[NUMERIC_COLS].isnull().sum()[lambda x: x > 0].to_string())

# Strategy: impute median (robust to skew), then scale
imputer = SimpleImputer(strategy="median")
imputer.fit(X_train[NUMERIC_COLS])

X_num_train_imp = imputer.transform(X_train[NUMERIC_COLS])
X_num_test_imp  = imputer.transform(X_test[NUMERIC_COLS])

print(f"\nAfter imputation — missing values: "
      f"{np.isnan(X_num_train_imp).sum()}")
print(f"Imputed medians (first 3): {imputer.statistics_[:3].round(2)}")
```

---

### 28.4 Preprocessing Categorical Features

Categorical features require encoding — translation from category labels to numbers — before any ML algorithm can use them.

#### OrdinalEncoder: For Ordered Categories

`OrdinalEncoder` converts each category to an integer, preserving the ordering when specified. Use for genuinely ordinal variables:

```python
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

# Tier has a meaningful ordering: Bronze < Silver < Gold < Platinum
tier_encoder = OrdinalEncoder(
    categories=[["Bronze", "Silver", "Gold", "Platinum"]]
)
tier_encoder.fit(X_train[["tier"]])

tier_train_enc = tier_encoder.transform(X_train[["tier"]])
print("OrdinalEncoder output (first 10):")
for raw, enc in zip(X_train["tier"].head(10), tier_train_enc[:10]):
    print(f"  {raw:<10} → {int(enc[0])}")
```

**When OrdinalEncoder is appropriate:** Customer tier, satisfaction ratings, education level, frequency labels (Low/Medium/High), any variable where the ordering carries analytical meaning.

**When it is NOT appropriate:** Region, product category, color, any nominal variable where the integers would imply a false ordering. `region` encoded as East=0, West=1, North=2, South=3 implies that North is "between" West and South — a meaningless assertion.

#### OneHotEncoder: For Nominal Categories

`OneHotEncoder` creates one binary column per category — the dummy variable encoding from Chapter 13's Challenge Problem:

```python
# Region has no meaningful ordering — use one-hot encoding
region_encoder = OneHotEncoder(
    handle_unknown = "ignore",   # Unknown categories at predict time → all zeros
    sparse_output  = False,      # Return dense array (simpler for exploration)
    drop           = "first"     # Drop first category to avoid multicollinearity
)
region_encoder.fit(X_train[["region"]])

print("OneHotEncoder categories:", region_encoder.categories_)
print("Feature names out:", region_encoder.get_feature_names_out())

region_train_enc = region_encoder.transform(X_train[["region"]])
print(f"\nEncoded shape: {region_train_enc.shape}")
print(f"(dropped 'East' as reference category)")
print("\nSample encoding (first 5 rows):")
enc_df = pd.DataFrame(region_train_enc,
                       columns=region_encoder.get_feature_names_out())
print(pd.concat([X_train["region"].reset_index(drop=True).head(5),
                  enc_df.head(5)], axis=1).to_string())
```

#### `handle_unknown="ignore"`

What happens when the model is deployed and encounters a category it never saw during training? A customer in a new region, a product in a new tier. Without handling: the encoder raises a `ValueError` and the prediction fails. With `handle_unknown="ignore"`: the unknown category produces a row of zeros — the most neutral possible representation.

```python
# Demonstrate handle_unknown
test_with_new_region = pd.DataFrame({"region": ["East", "Pacific_Northwest"]})
# "Pacific_Northwest" was never in training data

encoded_with_unknown = region_encoder.transform(test_with_new_region)
print("Encoding with a previously unseen category:")
print(pd.DataFrame(encoded_with_unknown,
                    columns=region_encoder.get_feature_names_out()).to_string())
print("'Pacific_Northwest' → all zeros (ignored gracefully)")
```

#### High-Cardinality Columns

When a categorical column has hundreds of unique values, one-hot encoding creates hundreds of new features — most of which will appear in only a handful of training rows. This causes severe overfitting.

Alternatives for high-cardinality columns:

```python
# Strategy options for high-cardinality categoricals
print("Strategies for high-cardinality categorical features:\n")
strategies = [
    ("OHE with min_frequency", "OneHotEncoder(min_frequency=50)",
     "Rare categories (<50 occurrences) grouped into 'infrequent_sklearn'"),
    ("Target Encoding",         "TargetEncoder() [sklearn 1.3+]",
     "Encode with mean target value per category; requires cross-fitting to prevent leakage"),
    ("Frequency Encoding",      "Manual: category → count",
     "Replace category with its frequency in training data; simple and effective"),
    ("Group & encode",          "Manual: group rare categories to 'Other'",
     "Cap cardinality before encoding; transparent and interpretable"),
]
for name, code, note in strategies:
    print(f"  {name}:")
    print(f"    Code: {code}")
    print(f"    Note: {note}\n")
```

---

### 28.5 The scikit-learn Pipeline

The `Pipeline` object chains preprocessing steps and a model estimator into a single object. This is the solution to data leakage — and it also makes the entire workflow dramatically cleaner.

#### Building a ColumnTransformer

`ColumnTransformer` applies different transformers to different columns simultaneously:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ── Numeric preprocessing: impute median → standard scale ────────
numeric_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])

# ── Categorical preprocessing for ordinal: ordinal encode ────────
ordinal_preprocessor = OrdinalEncoder(
    categories = [["Bronze","Silver","Gold","Platinum"]],
    handle_unknown = "use_encoded_value",
    unknown_value  = -1,
)

# ── Categorical preprocessing for nominal: one-hot encode ─────────
nominal_preprocessor = OneHotEncoder(
    handle_unknown = "ignore",
    sparse_output  = False,
    drop           = "if_binary",
)

# ── Assemble the ColumnTransformer ────────────────────────────────
preprocessor = ColumnTransformer(
    transformers = [
        ("num",     numeric_preprocessor,  NUMERIC_COLS),
        ("ord",     ordinal_preprocessor,  ["tier"]),
        ("nom",     nominal_preprocessor,  ["region"]),
        ("bool",    "passthrough",         BOOLEAN_COLS),
    ],
    remainder = "drop",    # Drop any columns not explicitly handled
    verbose_feature_names_out = False,
)

print("ColumnTransformer defined:")
print(f"  Numeric columns ({len(NUMERIC_COLS)}):     {NUMERIC_COLS[:3]}... ")
print(f"  Ordinal columns (1):      ['tier']")
print(f"  Nominal columns (1):      ['region']")
print(f"  Passthrough columns (1):  {BOOLEAN_COLS}")
```

#### The Complete Pipeline

```python
# ── Build the full Pipeline: preprocessor + model ─────────────────
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model",        LogisticRegression(max_iter=1000, random_state=42)),
])

print("Pipeline structure:")
print(pipeline)
```

#### Visualizing the Pipeline in Jupyter

```python
from sklearn import set_config

# Enable diagram display
set_config(display="diagram")
pipeline   # In Jupyter: renders as an interactive diagram
```

This renders a clickable diagram in Jupyter where you can expand each step and see its parameters. It is one of the most useful debugging tools for complex pipelines.

#### Fitting and Evaluating the Pipeline

```python
set_config(display="text")    # Back to text mode for print output

# ── Single .fit() call does everything ────────────────────────────
pipeline.fit(X_train, y_train)

print("Pipeline fitted successfully.")
print(f"\nWhat happened during .fit():")
print(f"  1. ColumnTransformer fitted on X_train ({len(X_train):,} samples):")
print(f"     - Imputer learned medians from training data")
print(f"     - StandardScaler learned mean/std from training data")
print(f"     - OrdinalEncoder learned tier categories")
print(f"     - OneHotEncoder learned region categories")
print(f"  2. LogisticRegression fitted on the preprocessed training data")

# ── Predict and evaluate ───────────────────────────────────────────
y_pred       = pipeline.predict(X_test)
y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

train_score  = pipeline.score(X_train, y_train)
test_score   = pipeline.score(X_test,  y_test)
test_auc     = roc_auc_score(y_test, y_pred_proba)

print(f"\nEvaluation:")
print(f"  Training accuracy: {train_score:.4f}")
print(f"  Test accuracy:     {test_score:.4f}")
print(f"  Test AUC-ROC:      {test_auc:.4f}")
print(f"  Training/test gap: {train_score - test_score:+.4f}")

print(f"\nClassification report:")
print(classification_report(y_test, y_pred,
                              target_names=["Not Churned", "Churned"]))
```

#### Why the Pipeline Prevents Leakage

```python
# Demonstrate that the pipeline correctly uses training-only statistics
print("Leakage prevention verification:")
print()

# The scaler inside the pipeline
scaler_in_pipeline = pipeline.named_steps["preprocessor"].named_transformers_["num"]
scaler_object = scaler_in_pipeline.named_steps["scaler"]

print(f"Mean of 'recency_days' learned by pipeline scaler:")
print(f"  {scaler_object.mean_[0]:.4f}")
print(f"Actual mean in training set:")
print(f"  {X_train['recency_days'].mean():.4f}")
print(f"Actual mean in full dataset (train + test):")
print(f"  {X['recency_days'].mean():.4f}")
print(f"\nThe pipeline learned from training data only ✓")
print(f"The test set did not influence the scaler's parameters ✓")
```

---

### 28.6 Inspecting and Extending the Pipeline

#### Accessing Fitted Components via `named_steps`

After fitting, you can access each component of the pipeline to inspect what was learned:

```python
# Access the fitted preprocessor
fitted_preprocessor = pipeline.named_steps["preprocessor"]

# Access the fitted model
fitted_model = pipeline.named_steps["model"]

# Inspect logistic regression coefficients
feature_names = fitted_preprocessor.get_feature_names_out()
coefficients  = fitted_model.coef_[0]

coef_df = pd.DataFrame({
    "feature":     feature_names,
    "coefficient": coefficients,
}).sort_values("coefficient", key=abs, ascending=False)

print("Top 10 logistic regression coefficients (by absolute magnitude):")
print(coef_df.head(10).to_string(index=False))
print()
print("Interpretation: coefficient > 0 → higher value increases P(churn)")
print("                coefficient < 0 → higher value decreases P(churn)")
```

#### Getting Feature Names from the Pipeline

```python
# The ColumnTransformer produces new feature names after encoding
print("Feature names after preprocessing:")
for i, name in enumerate(feature_names):
    print(f"  {i:2}: {name}")
```

#### Comparing a Raw Model vs. a Pipelined Model

This comparison demonstrates concretely why Pipelines matter:

```python
from sklearn.model_selection import cross_val_score

# Method 1: Incorrect — scale then split (leakage)
scaler_leak = StandardScaler()
X_num = X[NUMERIC_COLS].fillna(X[NUMERIC_COLS].median())
X_scaled_leak = scaler_leak.fit_transform(X_num)   # Sees all data!

X_tr_leak, X_te_leak, y_tr_leak, y_te_leak = train_test_split(
    X_scaled_leak, y, test_size=0.20, random_state=42
)
model_leak = LogisticRegression(max_iter=1000, random_state=42)
model_leak.fit(X_tr_leak, y_tr_leak)
leaked_score = model_leak.score(X_te_leak, y_te_leak)

# Method 2: Correct — Pipeline prevents leakage
pipeline_correct = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
    ("model",   LogisticRegression(max_iter=1000, random_state=42)),
])
# Use only numeric cols for this comparison
cv_scores = cross_val_score(
    pipeline_correct,
    X[NUMERIC_COLS], y,
    cv=5, scoring="accuracy"
)

print("Leakage comparison (numeric features only):")
print(f"  With leakage (scale then split): {leaked_score:.4f}")
print(f"  Without leakage (Pipeline + CV): {cv_scores.mean():.4f} "
      f"± {cv_scores.std():.4f}")
print()
print("The gap between these scores is the optimistic bias introduced by leakage.")
print("For this example it may be small; with smaller datasets it grows substantially.")
```

#### Making Predictions on New Data

In production, the Pipeline's single `predict()` call applies the complete preprocessing chain to new data:

```python
# Simulate 5 new customers arriving for scoring
new_customers = pd.DataFrame({
    "recency_days":  [12.0, 245.0, 89.0, 5.0, 310.0],
    "frequency":     [35.0, 4.0,   18.0, 48.0, 2.0],
    "monetary":      [45000.0, 8200.0, 22000.0, 65000.0, 3800.0],
    "tenure_days":   [720.0, 120.0, 365.0, 1800.0, 45.0],
    "rev_30d":       [4200.0, np.nan, 1800.0, 5100.0, 320.0],  # One missing!
    "rev_90d":       [12000.0, 900.0, 5400.0, 15000.0, 950.0],
    "n_products":    [4.0, 1.0, 2.0, 5.0, np.nan],              # One missing!
    "pct_weekend":   [0.28, 0.41, 0.18, 0.35, 0.50],
    "purchase_rate": [2.1, 0.3, 0.9, 3.2, 0.1],
    "region":        ["East", "West", "North", "East", "South"],
    "tier":          ["Gold", "Bronze", "Silver", "Platinum", "Bronze"],
    "is_active":     [1, 0, 1, 1, 0],
})[FEATURE_COLS]

# Single .predict_proba() call handles all preprocessing automatically
churn_probabilities = pipeline.predict_proba(new_customers)[:, 1]
churn_predictions   = pipeline.predict(new_customers)

print("New customer churn predictions:")
print(f"{'Customer':<12} {'Churn Prob':>12} {'Predicted':>12} {'Priority':>12}")
print("-" * 50)
for i, (prob, pred) in enumerate(zip(churn_probabilities, churn_predictions), 1):
    priority = "HIGH" if prob > 0.7 else ("MEDIUM" if prob > 0.4 else "LOW")
    print(f"  Customer {i}  {prob:>10.3f}  {'Churn' if pred else 'Stay':>12}  "
          f"{priority:>12}")

print("\nNote: Customer 2 (missing rev_30d) and Customer 5 (missing n_products)")
print("were handled automatically by the imputer inside the Pipeline.")
```

This is the operational value of the Pipeline: the same object that was fitted on training data can be called with `predict()` on new data — missing values, categorical strings, and all — and it handles every preprocessing step automatically. A deployed model is just `pipeline.predict(X_new)`.

---

### The Chapter 26 Feature Matrix: Full Pipeline

Bringing everything together in the complete pipeline for the customer churn prediction problem:

```python
# ── Complete pipeline definition ──────────────────────────────────

# Numeric: impute median, then power-transform (handles skew), then scale
numeric_pipe = Pipeline([
    ("imputer",    SimpleImputer(strategy="median")),
    ("transformer",PowerTransformer(method="yeo-johnson")),
    ("scaler",     StandardScaler()),
])

# Ordinal: tier has a meaningful ordering
ordinal_pipe = OrdinalEncoder(
    categories      = [["Bronze", "Silver", "Gold", "Platinum"]],
    handle_unknown  = "use_encoded_value",
    unknown_value   = -1,
)

# Nominal: region has no meaningful ordering
nominal_pipe = OneHotEncoder(
    handle_unknown = "ignore",
    sparse_output  = False,
    drop           = "if_binary",
)

# Assemble ColumnTransformer
full_preprocessor = ColumnTransformer(
    transformers = [
        ("num",  numeric_pipe,  NUMERIC_COLS),
        ("ord",  ordinal_pipe,  ["tier"]),
        ("nom",  nominal_pipe,  ["region"]),
        ("bool", "passthrough", BOOLEAN_COLS),
    ],
    remainder                 = "drop",
    verbose_feature_names_out = False,
)

# Full pipeline with logistic regression baseline
churn_pipeline = Pipeline([
    ("preprocessor", full_preprocessor),
    ("model",        LogisticRegression(C=1.0, max_iter=1000,
                                         class_weight="balanced",
                                         random_state=42)),
])

# Fit and evaluate
churn_pipeline.fit(X_train, y_train)
y_pred_final     = churn_pipeline.predict(X_test)
y_proba_final    = churn_pipeline.predict_proba(X_test)[:, 1]

from sklearn.metrics import roc_auc_score, balanced_accuracy_score

print("Customer Churn Baseline Pipeline — Final Evaluation:")
print("=" * 55)
print(f"  Model:              Logistic Regression (C=1.0, balanced)")
print(f"  Training accuracy:  {churn_pipeline.score(X_train, y_train):.4f}")
print(f"  Test accuracy:      {churn_pipeline.score(X_test,  y_test):.4f}")
print(f"  Balanced accuracy:  {balanced_accuracy_score(y_test, y_pred_final):.4f}")
print(f"  Test AUC-ROC:       {roc_auc_score(y_test, y_proba_final):.4f}")
print()
print(classification_report(y_test, y_pred_final,
                              target_names=["Not Churned","Churned"]))
print()
print("This is the baseline. Chapters 29–33 improve on it through:")
print("  - Better evaluation (cross-validation, Chapter 29)")
print("  - Hyperparameter tuning (Chapter 30)")
print("  - More powerful model families (Chapters 31–33)")
```

---

### Chapter Summary

This chapter built the complete scikit-learn pipeline infrastructure:

- **The feature matrix X and target vector y** are extracted from a Pandas DataFrame before any ML operation. Column types determine which preprocessing each column needs.
- **Stratified train-test split** with `stratify=y` preserves class proportions in both sets. The test set is held out completely until final evaluation.
- **Data leakage** occurs when information from the test set influences any preprocessing step. The golden rule: fit preprocessing on training data, transform both train and test using that fit. Never fit on test data.
- **Numerical preprocessing:** `StandardScaler` (z-score, default for linear models), `MinMaxScaler` ([0,1] range), `RobustScaler` (IQR-based, outlier-robust), `PowerTransformer` (corrects skewness). Tree-based models do not require scaling.
- **Categorical preprocessing:** `OrdinalEncoder` for ordered categories (preserves ranking); `OneHotEncoder` for nominal categories (creates binary columns). Always set `handle_unknown="ignore"` for deployment safety.
- **`ColumnTransformer`** applies different transformers to different column groups simultaneously, handling all column types in one step.
- **`Pipeline`** chains `ColumnTransformer` with a model estimator. A single `.fit(X_train, y_train)` trains all preprocessing and the model together. `.predict(X_test)` applies the full chain automatically, handling missing values and categorical encoding without any additional code.
- **`named_steps`** provides access to fitted pipeline components for inspection and interpretation.

---

### Key Terms

**Feature matrix (X)** — The 2D array of shape (n_samples, n_features) containing all input features. Passed to `.fit()`, `.predict()`, and `.score()`.

**Target vector (y)** — The 1D array of shape (n_samples,) containing the values to be predicted. Passed to `.fit()` and `.score()`.

**Data leakage** — The contamination of model evaluation by allowing information from the test set to influence preprocessing steps. Produces optimistically biased performance estimates.

**`train_test_split(stratify=y)`** — Splits data into train and test sets while preserving class proportions in each set.

**`StandardScaler`** — Scales features to zero mean and unit variance (z-score normalization). Required for linear models and KNN.

**`RobustScaler`** — Scales features using the median and IQR rather than mean and standard deviation. Robust to outliers.

**`PowerTransformer`** — Applies Box-Cox or Yeo-Johnson transformation to make feature distributions more normal.

**`OrdinalEncoder`** — Encodes ordered categorical variables as integers 0, 1, 2,... Preserves the ranking.

**`OneHotEncoder`** — Encodes nominal categorical variables as binary dummy columns. One column per category.

**`handle_unknown="ignore"`** — `OneHotEncoder` parameter that returns all-zero encoding for categories not seen during training.

**`ColumnTransformer`** — Applies different transformers to different column groups simultaneously. The standard way to preprocess mixed-type data.

**`Pipeline`** — Chains transformers and a final estimator. All transformers are fitted on training data during `.fit()`. Prevents data leakage and simplifies deployment.

**`named_steps`** — Dictionary-like attribute of a fitted Pipeline that provides access to individual step objects by name.

**`class_weight="balanced"`** — Classifier parameter that automatically adjusts class weights inversely proportional to class frequencies. Improves performance on imbalanced datasets.

---

### Review Questions

1. You have a dataset with 10,000 rows. You impute missing values using the column mean, then split 80/20 into train and test, then fit and evaluate a model. What is wrong with this procedure, and how would you fix it?
2. A `StandardScaler` is fitted on the training set. The training set has a mean monthly revenue of $4,200 and standard deviation of $1,800. A test observation has monthly revenue of $7,500. What is its scaled value?
3. You have a "color" column with values Red, Blue, Green, Yellow. Why is `OrdinalEncoder` inappropriate for this column? What should you use instead?
4. Your `OneHotEncoder` was fitted on training data containing regions: East, West, North, South. At prediction time, a new record arrives with region "Pacific". What does `handle_unknown="ignore"` produce, and why is this the correct behavior?
5. Why does a `Pipeline` prevent data leakage while applying preprocessing manually (outside a Pipeline) does not?
6. After fitting `pipeline.fit(X_train, y_train)`, you call `pipeline.predict(X_new)` on data that has missing values in two columns. How does the Pipeline handle these — do you need to impute them before calling predict?

---

### Exercises

**Exercise 28.1 — Scaler Selection**

Using the Chapter 26 feature matrix, select three numeric features with clearly different distributions (one roughly normal, one right-skewed, one with outliers). For each feature:
1. Plot the raw distribution
2. Apply all four scalers (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `PowerTransformer`)
3. Plot the scaled distributions in a 4-panel figure
4. Write a one-sentence justification for which scaler you would choose for each feature if the downstream model is logistic regression

**Exercise 28.2 — Encoding Comparisons**

Create a DataFrame with two categorical columns: one ordinal (satisfaction rating: Very Low, Low, Medium, High, Very High) and one nominal (department: Sales, Engineering, Marketing, HR). Apply the correct encoder to each. Verify:
1. The ordinal encoder preserves the ordering
2. The one-hot encoder creates the correct number of binary columns
3. Both encoders handle an unseen category gracefully

**Exercise 28.3 — The Leakage Experiment**

Using the customer churn dataset, deliberately build the leaky pipeline: scale then split. Build the correct pipeline: split then scale inside a Pipeline. Compare their cross-validated AUC scores (5-fold). Is the leakage detectable? Try with only 100 training samples — does the leakage effect grow?

**Exercise 28.4 — The Complete Pipeline**

Build the complete `ColumnTransformer` + `Pipeline` for the Chapter 26 feature matrix using the column definitions from this chapter. Fit it on the training set. Then:
1. Print `pipeline.get_feature_names_out()` — how many features does the preprocessor produce?
2. Inspect the learned imputer medians for the three columns that had missing values
3. Print the learned StandardScaler mean and std for `recency_days`
4. Predict churn probability for five new hypothetical customers (define your own)

**Exercise 28.5 — Pipeline for a Regression Target**

Modify the pipeline to predict `monetary` (total revenue) as a continuous regression target instead of `churned`. You will need to:
1. Change the model from `LogisticRegression` to `Ridge`
2. Change the evaluation metric from AUC to RMSE
3. Evaluate on the test set using both RMSE and R²
4. Plot predicted vs. actual values for the test set

---

### Challenge Problem

**Exercise 28.6 — A Custom Transformer**

scikit-learn allows you to create custom preprocessing steps that integrate seamlessly with `Pipeline` and `ColumnTransformer`. Create a `FrequencyEncoder` transformer that encodes each categorical value as its frequency (proportion) in the training data:

```python
from sklearn.base import BaseEstimator, TransformerMixin

class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode categorical values as their frequency in the training data."""

    def fit(self, X, y=None):
        # Learn frequency of each category from X
        ...

    def transform(self, X):
        # Replace each category with its learned frequency
        # Unknown categories → 0.0
        ...
```

Requirements:
- The transformer must work inside a `Pipeline` (inherit from `BaseEstimator` and `TransformerMixin`)
- `fit()` must learn frequencies from training data only
- `transform()` must return a numeric array
- Unknown categories (not seen during training) must be handled without raising an error
- Demonstrate that `FrequencyEncoder` works inside a `ColumnTransformer` alongside `StandardScaler` and `OrdinalEncoder`

Compare the AUC of a logistic regression pipeline using `FrequencyEncoder` for the region column vs. `OneHotEncoder`. Which performs better on this dataset?

*Frequency encoding is a commonly used alternative to one-hot encoding for high-cardinality categorical features — it captures the relative prevalence of each category as a single numeric feature rather than creating one binary column per category. Building it as a custom transformer teaches the full scikit-learn transformer interface, which is the foundation for production ML engineering.*

---

> **Looking Ahead:** Chapter 29 addresses a problem hidden in plain sight: the single train-test split you have used so far is a noisy estimate of generalization performance. A different random seed produces a different test score. Cross-validation replaces this single noisy estimate with the average across many splits — giving you a more reliable performance estimate along with a measure of how much it varies. It also provides the diagnostic tools — validation curves and learning curves — that tell you whether your model is underfitting, overfitting, or well-calibrated.

---

*Chapter 28 of 36 — Section 5: Predictive Modeling with Scikit-learn*
*Next: Chapter 29 — Selecting the Best Model*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-5)**</sub>

---


## Chapter 29: Selecting the Best Model

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain why a single train-test split produces a noisy and potentially optimistic estimate of model performance
2. Describe the k-fold cross-validation procedure and implement it using `cross_val_score()` and `cross_validate()`
3. Use `StratifiedKFold` for classification to preserve class proportions across folds
4. Interpret both the mean and standard deviation of cross-validation scores
5. Diagnose underfitting and overfitting from training vs. validation score patterns
6. Produce and interpret a validation curve to select a hyperparameter value
7. Produce and interpret a learning curve to determine whether more data would help
8. Apply the null model (DummyClassifier / DummyRegressor) as the performance baseline
9. Make an evidence-based model selection decision from cross-validation results

---

### Introduction

At the end of Chapter 28, the baseline logistic regression pipeline scored a test AUC of approximately 0.75. That number looks reasonable — but how trustworthy is it? It came from a single random 80/20 split. A different split — achieved by changing `random_state=42` to `random_state=99` — would produce a different number. The difference might be 0.01, or it might be 0.06. We have no way to know from a single split.

This is the fundamental limitation of the train-test split as an evaluation tool: it is a single sample from a distribution of possible split-specific performances. Like any single sample, it is subject to sampling variance. Some splits happen to put "easy" examples in the test set, producing an optimistically high score. Others put "hard" examples there, producing an unrealistically low one.

Cross-validation replaces the single noisy estimate with the average across many splits — and, crucially, also tells you the standard deviation of those estimates. A model with a mean AUC of 0.76 across five folds is more trustworthy than a model with a test AUC of 0.78 from one split, because you can see both the central estimate and its uncertainty.

But cross-validation is more than an evaluation tool. It is also the diagnostic engine that reveals *why* a model performs the way it does: whether it is fitting the training data too closely (overfitting), failing to capture the signal at all (underfitting), or whether collecting more data would improve performance. The tools in this chapter — validation curves and learning curves — give you the evidence to make these determinations and take targeted action.

---

### 29.1 Why Train-Test Split Is Not Enough

#### The Single-Split Problem

Consider evaluating a model by trying five different values of a hyperparameter and picking the one that produces the best test AUC:

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import (
    train_test_split, cross_val_score, cross_validate,
    StratifiedKFold, validation_curve, learning_curve
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# ── Reconstruct the Chapter 26 feature matrix ───────────────────
n = 500

feature_matrix = pd.DataFrame({
    "recency_days":  rng.integers(1, 365, n).astype(float),
    "frequency":     rng.integers(1, 50, n).astype(float),
    "monetary":      rng.lognormal(8.5, 0.7, n),
    "tenure_days":   rng.integers(30, 1825, n).astype(float),
    "rev_30d":       rng.lognormal(7.0, 0.8, n),
    "rev_90d":       rng.lognormal(7.8, 0.6, n),
    "n_products":    rng.integers(1, 8, n).astype(float),
    "pct_weekend":   rng.uniform(0, 0.5, n),
    "purchase_rate": rng.lognormal(-1.5, 0.8, n),
    "region":        rng.choice(["East","West","North","South"], n),
    "tier":          rng.choice(["Bronze","Silver","Gold","Platinum"], n,
                                 p=[0.45,0.30,0.18,0.07]),
    "is_active":     rng.choice([0, 1], n, p=[0.25, 0.75]),
})

for col in ["rev_30d", "n_products", "pct_weekend"]:
    idx = rng.choice(n, size=int(n * 0.05), replace=False)
    feature_matrix.loc[idx, col] = np.nan

churn_logit = (
      0.005  * feature_matrix["recency_days"]
    - 0.04   * feature_matrix["frequency"]
    - 0.000001 * feature_matrix["monetary"]
    + 0.8    * (feature_matrix["tier"] == "Bronze").astype(float)
    - 0.5    * feature_matrix["is_active"]
    + rng.normal(0, 0.8, n)
)
feature_matrix["churned"] = (1 / (1 + np.exp(-churn_logit)) > 0.45).astype(int)

NUMERIC_COLS     = ["recency_days","frequency","monetary","tenure_days",
                     "rev_30d","rev_90d","n_products","pct_weekend","purchase_rate"]
CATEGORICAL_COLS = ["region","tier"]
BOOLEAN_COLS     = ["is_active"]
FEATURE_COLS     = NUMERIC_COLS + CATEGORICAL_COLS + BOOLEAN_COLS
TARGET_COL       = "churned"

X = feature_matrix[FEATURE_COLS]
y = feature_matrix[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── The Pipeline from Chapter 28 ─────────────────────────────────
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

numeric_pipe = Pipeline([
    ("imputer",     SimpleImputer(strategy="median")),
    ("transformer", PowerTransformer(method="yeo-johnson")),
    ("scaler",      StandardScaler()),
])
preprocessor = ColumnTransformer([
    ("num",  numeric_pipe,                               NUMERIC_COLS),
    ("ord",  OrdinalEncoder(categories=[["Bronze","Silver","Gold","Platinum"]],
                             handle_unknown="use_encoded_value",
                             unknown_value=-1),           ["tier"]),
    ("nom",  OneHotEncoder(handle_unknown="ignore",
                            sparse_output=False,
                            drop="if_binary"),            ["region"]),
    ("bool", "passthrough",                              BOOLEAN_COLS),
], verbose_feature_names_out=False)

def make_pipeline(C=1.0):
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(C=C, max_iter=1000,
                                      class_weight="balanced",
                                      random_state=42)),
    ])
```

Now the single-split problem:

```python
# Evaluate 5 C values using the test set
C_values    = [0.01, 0.1, 1.0, 10.0, 100.0]
test_scores = []

for C in C_values:
    pipe = make_pipeline(C)
    pipe.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    test_scores.append(auc)
    print(f"  C={C:>6}: Test AUC = {auc:.4f}")

best_C = C_values[np.argmax(test_scores)]
print(f"\n  'Best' C from test set: {best_C}")
print(f"  'Best' test AUC:        {max(test_scores):.4f}")
```

The problem: by evaluating five configurations on the test set and picking the best, you have converted the test set into a **selection set**. The "best" score is now optimistically biased — just as running five tests and reporting only the one that hits p < 0.05 inflates the false positive rate (Chapter 12), evaluating five models on the test set and reporting the best inflates the estimated AUC.

The more models you compare on the test set, the worse the inflation. With 50 randomly configured models, the best-performing one on the test set will look excellent purely by chance — even if all 50 are identical in true generalization ability.

#### How Many Evaluations Before the Test Set Is Compromised?

```python
# Simulation: how many random models before the "best" looks unrealistically good?
from sklearn.dummy import DummyClassifier

np.random.seed(42)
n_trials      = 100
trial_scores  = []

for _ in range(n_trials):
    # A truly random model with no signal — should score ~0.50 AUC
    random_C = 10 ** np.random.uniform(-3, 2)
    pipe = make_pipeline(random_C)
    pipe.fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    trial_scores.append(auc)

trial_scores = np.array(trial_scores)
running_best = np.maximum.accumulate(trial_scores)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Score distribution
axes[0].hist(trial_scores, bins=25, color="steelblue", alpha=0.75, edgecolor="white")
axes[0].axvline(trial_scores.mean(), color="tomato", linewidth=2,
                label=f"Mean: {trial_scores.mean():.3f}")
axes[0].axvline(trial_scores.max(), color="navy", linewidth=2, linestyle="--",
                label=f"Best seen: {trial_scores.max():.3f}")
axes[0].set_title("Distribution of Scores\nfrom 100 Random C Values")
axes[0].set_xlabel("Test AUC")
axes[0].set_ylabel("Count")
axes[0].legend()

# Running best
axes[1].plot(range(1, n_trials+1), running_best,
             color="tomato", linewidth=2, label="Best score seen so far")
axes[1].axhline(trial_scores.mean(), color="steelblue", linewidth=1.5,
                linestyle="--", label=f"True mean: {trial_scores.mean():.3f}")
axes[1].set_xlabel("Number of models evaluated on test set")
axes[1].set_ylabel("Best AUC reported")
axes[1].set_title("Reported Best Score Inflates\nAs More Models Are Compared")
axes[1].legend()

plt.suptitle("Why Using the Test Set for Model Selection Is Invalid",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/test_set_contamination.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"After {n_trials} comparisons on the test set:")
print(f"  True mean test AUC (honest estimate):   {trial_scores.mean():.4f}")
print(f"  Best observed test AUC (selection bias): {trial_scores.max():.4f}")
print(f"  Inflation from model selection:          "
      f"+{trial_scores.max() - trial_scores.mean():.4f}")
```

The running best chart makes the problem vivid: each additional model evaluated on the test set pushes the reported best score higher, purely through selection. Cross-validation prevents this by keeping the test set completely out of all model selection decisions.

---

### 29.2 K-Fold Cross-Validation

#### The k-Fold Procedure

K-fold cross-validation divides the training set into k equally-sized non-overlapping subsets called **folds**. It then:

1. Holds out fold 1 as the validation set; trains on folds 2–k; evaluates on fold 1
2. Holds out fold 2; trains on folds 1, 3–k; evaluates on fold 2
3. Continues until each fold has been the validation set exactly once
4. Reports the mean and standard deviation of the k evaluation scores

```python
# Visual: how 5-fold CV works
fig, axes = plt.subplots(5, 1, figsize=(12, 5))
n_folds = 5
fold_colors = {"train": "steelblue", "val": "tomato"}

for fold in range(n_folds):
    ax = axes[fold]
    for i in range(n_folds):
        color = fold_colors["val"] if i == fold else fold_colors["train"]
        ax.barh(0, 1, left=i, color=color, alpha=0.8, height=0.5)
        ax.text(i + 0.5, 0, f"Fold {i+1}",
                ha="center", va="center", fontsize=9, color="white", fontweight="bold")
    ax.set_xlim(0, 5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_ylabel(f"Iter {fold+1}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[["top","right","bottom","left"]].set_visible(False)

axes[0].set_title("5-Fold Cross-Validation: Each Fold Is the Validation Set Once\n"
                   "■ Training   ■ Validation", fontsize=11)
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="steelblue", alpha=0.8, label="Training"),
                   Patch(facecolor="tomato",    alpha=0.8, label="Validation")]
axes[0].legend(handles=legend_elements, loc="upper right", fontsize=9)
plt.tight_layout()
plt.savefig("outputs/kfold_diagram.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### `cross_val_score()`: The Simplest API

```python
# 5-fold cross-validated AUC
pipeline = make_pipeline(C=1.0)

cv_scores = cross_val_score(
    pipeline,
    X_train, y_train,
    cv      = 5,
    scoring = "roc_auc",
    n_jobs  = -1,     # Use all available CPU cores
)

print("5-fold cross-validation AUC scores:")
for i, score in enumerate(cv_scores, 1):
    bar = "█" * int(score * 40)
    print(f"  Fold {i}: {score:.4f}  {bar}")

print(f"\n  Mean:          {cv_scores.mean():.4f}")
print(f"  Std:           {cv_scores.std():.4f}")
print(f"  95% CI:        [{cv_scores.mean() - 2*cv_scores.std():.4f}, "
      f"{cv_scores.mean() + 2*cv_scores.std():.4f}]")
print(f"\nInterpretation: we estimate true AUC ≈ {cv_scores.mean():.3f} ± "
      f"{cv_scores.std():.3f}")
```

The standard deviation tells you how **stable** the model is across different data slices. A model with AUC 0.76 ± 0.02 (stable) is more trustworthy than one with AUC 0.78 ± 0.10 (unstable) — the second model's apparent advantage could easily evaporate on a different draw of data.

#### `cross_validate()`: Multiple Metrics and Timing

```python
# cross_validate returns more detail: multiple metrics, fit/score times
from sklearn.metrics import make_scorer, f1_score

cv_results = cross_validate(
    pipeline,
    X_train, y_train,
    cv = 5,
    scoring = {
        "auc":               "roc_auc",
        "balanced_accuracy": "balanced_accuracy",
        "f1":                make_scorer(f1_score, pos_label=1),
    },
    return_train_score = True,   # Also compute training scores
    n_jobs = -1,
)

print("Multi-metric cross-validation results:")
print(f"{'Metric':<22} {'Train':>8} {'Std':>8} {'Val':>8} {'Std':>8} {'Gap':>8}")
print("-" * 65)

for metric in ["auc", "balanced_accuracy", "f1"]:
    train_mean = cv_results[f"train_{metric}"].mean()
    train_std  = cv_results[f"train_{metric}"].std()
    val_mean   = cv_results[f"test_{metric}"].mean()
    val_std    = cv_results[f"test_{metric}"].std()
    gap        = train_mean - val_mean

    print(f"  {metric:<20} {train_mean:>8.4f} {train_std:>8.4f} "
          f"{val_mean:>8.4f} {val_std:>8.4f} {gap:>+8.4f}")

print(f"\nFit time:   {cv_results['fit_time'].mean():.3f}s ± "
      f"{cv_results['fit_time'].std():.3f}s")
print(f"Score time: {cv_results['score_time'].mean():.3f}s ± "
      f"{cv_results['score_time'].std():.3f}s")
```

The `return_train_score=True` parameter is essential for diagnosing overfitting. The gap between `train_auc` and `test_auc` (validation AUC) reveals whether the model is memorizing training data.

#### `StratifiedKFold` for Classification

Standard k-fold assigns rows sequentially to folds, which can produce folds with very different class proportions if the data is ordered by class. `StratifiedKFold` preserves the class proportion in each fold:

```python
from sklearn.model_selection import StratifiedKFold, KFold

# Compare standard vs. stratified CV
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
kf  = KFold(n_splits=5, shuffle=True, random_state=42)

print("Churn rate by fold:\n")
print(f"{'Fold':<6} {'StandardKFold':>16} {'StratifiedKFold':>18}")
print("-" * 42)

for fold, ((_, te_kf), (_, te_skf)) in enumerate(
        zip(kf.split(X_train, y_train),
            skf.split(X_train, y_train)), 1):
    kf_rate  = y_train.iloc[te_kf].mean()
    skf_rate = y_train.iloc[te_skf].mean()
    print(f"  {fold}      {kf_rate:>14.3f}      {skf_rate:>16.3f}")

print(f"\n  Overall churn rate: {y_train.mean():.3f}")
print(f"\nStratifiedKFold keeps each fold at {y_train.mean():.3f} — same as overall ✓")
print(f"StandardKFold allows folds to vary — adds unnecessary noise to CV scores")
```

Always use `StratifiedKFold` (or pass `stratify=y` via `cross_val_score`'s `cv` parameter) for classification. For regression, standard `KFold` is appropriate.

#### Choosing k: The k Tradeoff

```python
# How k affects the bias-variance tradeoff in CV itself
k_values   = [3, 5, 10, 20, len(X_train)]    # Last = Leave-One-Out
cv_means   = []
cv_stds    = []

# Skip LOO for speed (it would require n_train fits)
for k in k_values[:-1]:
    scores = cross_val_score(
        make_pipeline(C=1.0), X_train, y_train,
        cv      = StratifiedKFold(k, shuffle=True, random_state=42),
        scoring = "roc_auc",
        n_jobs  = -1,
    )
    cv_means.append(scores.mean())
    cv_stds.append(scores.std())

print("Effect of k on CV estimate:")
print(f"{'k':>5} {'Mean AUC':>12} {'Std':>8} {'Interpretation'}")
print("-" * 65)
for k, mean, std in zip(k_values[:-1], cv_means, cv_stds):
    if std < 0.02:
        interp = "Low variance estimate"
    elif std < 0.05:
        interp = "Moderate variance"
    else:
        interp = "High variance — unstable"
    print(f"  {k:>3}    {mean:>10.4f}  {std:>8.4f}  {interp}")

print(f"\nRecommendation: k=5 or k=10 are the standard choices.")
print(f"  k=5:  Less computation, slightly higher bias")
print(f"  k=10: More computation, lower bias, widely used in literature")
print(f"  LOO:  Maximum bias reduction, computationally expensive, rarely necessary")
```

The tradeoff: larger k means each fold trains on more data (lower bias in the estimate) but produces more folds whose results are more correlated (higher variance in the estimate). For most practical purposes, k=5 provides an excellent balance.

---

### 29.3 Overfitting and Underfitting: Diagnosis

The cross-validation framework with `return_train_score=True` exposes the training/validation gap that diagnoses model quality.

#### The Three Patterns

```python
# Simulate three models with different bias-variance profiles
from sklearn.tree import DecisionTreeClassifier

models = {
    "Underfitting\n(DummyClassifier)": DummyClassifier(strategy="most_frequent"),
    "Good Fit\n(Logistic Regression, C=1)":   make_pipeline(C=1.0),
    "Overfitting\n(Deep Decision Tree)": Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(max_depth=None, random_state=42)),
    ]),
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

for ax, (name, model) in zip(axes, models.items()):
    results = cross_validate(
        model, X_train, y_train,
        cv                 = StratifiedKFold(5, shuffle=True, random_state=42),
        scoring            = "roc_auc",
        return_train_score = True,
        n_jobs             = -1,
    )

    train_scores = results["train_score"]
    val_scores   = results["test_score"]

    # Grouped bars: train vs. validation for each fold
    x     = np.arange(5)
    width = 0.35

    ax.bar(x - width/2, train_scores, width, color="steelblue",
           alpha=0.85, label="Training")
    ax.bar(x + width/2, val_scores,   width, color="tomato",
           alpha=0.85, label="Validation")

    ax.axhline(train_scores.mean(), color="steelblue", linestyle="--",
               linewidth=1.5, alpha=0.7)
    ax.axhline(val_scores.mean(), color="tomato", linestyle="--",
               linewidth=1.5, alpha=0.7)

    gap = train_scores.mean() - val_scores.mean()
    ax.set_title(f"{name}\n"
                 f"Train: {train_scores.mean():.3f} | Val: {val_scores.mean():.3f} | "
                 f"Gap: {gap:+.3f}",
                 fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {i+1}" for i in range(5)], fontsize=8)
    ax.set_ylabel("AUC-ROC")
    if ax == axes[0]:
        ax.legend(fontsize=9)

axes[0].set_ylim(0.4, 1.05)
plt.suptitle("Diagnosing Underfitting, Good Fit, and Overfitting\nfrom Training vs. Validation Scores",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/underfitting_goodfit_overfitting.png", dpi=150, bbox_inches="tight")
plt.show()
```

Reading the patterns:

**Underfitting (DummyClassifier):**
- Train ≈ Val, but both are low (≈ 0.50 for AUC — no better than random)
- Gap ≈ 0 (no overfitting, but no learning either)
- The model is too simple — it has not captured any signal
- Fix: use a more powerful model, add informative features

**Good fit (Logistic Regression, C=1):**
- Train and Val are both moderate to high
- Gap is small (≈ 0.02–0.05)
- The model has captured the signal without memorizing noise
- This is the target pattern

**Overfitting (Unpruned Decision Tree):**
- Train ≈ 1.0 (memorized every training example)
- Val significantly lower (≈ 0.65–0.70)
- Gap is large (≈ 0.30)
- The model is too complex — it has fitted the training noise
- Fix: regularize (reduce max_depth, increase min_samples_leaf), get more data

#### The Decision Table

```python
print("Diagnosis and Action Table:\n")
print(f"{'Pattern':<35} {'Diagnosis':<20} {'Actions'}")
print("─" * 95)
diagnostics = [
    ("Train LOW,  Val LOW,  Gap SMALL",  "Underfitting",
     "More complex model; add features; reduce regularization"),
    ("Train HIGH, Val HIGH, Gap SMALL",  "Good fit",
     "Proceed; maybe try more complex model for marginal gains"),
    ("Train HIGH, Val LOW,  Gap LARGE",  "Overfitting",
     "Regularize; prune/constrain model; more training data; remove noisy features"),
    ("Train HIGH, Val MED,  Gap MED",    "Mild overfitting",
     "Light regularization; small architecture reduction"),
    ("Val HIGH but HIGH variance",        "Unstable",
     "More data; simpler model; or ensemble to reduce variance"),
]
for pattern, diagnosis, actions in diagnostics:
    print(f"  {pattern:<33} {diagnosis:<20} {actions}")
```

---

### 29.4 Validation Curves

A **validation curve** varies one hyperparameter across a range of values and plots the training and validation score for each value. It shows exactly where the model transitions from underfitting through good fit to overfitting — and identifies the optimal hyperparameter value.

```python
from sklearn.model_selection import validation_curve

# ── Example 1: Logistic Regression C parameter ───────────────────
C_range = np.logspace(-3, 3, 15)   # 0.001 to 1000, log-spaced

train_scores, val_scores = validation_curve(
    make_pipeline(C=1.0),    # The pipeline template
    X_train, y_train,
    param_name   = "model__C",     # Pipeline step name __ parameter name
    param_range  = C_range,
    cv           = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring      = "roc_auc",
    n_jobs       = -1,
)

# Plot
fig, ax = plt.subplots(figsize=(11, 6))

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)

ax.semilogx(C_range, train_mean, "o-", color="steelblue",
            linewidth=2, markersize=7, label="Training score")
ax.fill_between(C_range, train_mean - train_std,
                train_mean + train_std, alpha=0.15, color="steelblue")

ax.semilogx(C_range, val_mean, "s-", color="tomato",
            linewidth=2, markersize=7, label="Cross-validation score")
ax.fill_between(C_range, val_mean - val_std,
                val_mean + val_std, alpha=0.15, color="tomato")

# Mark optimal
best_idx = np.argmax(val_mean)
best_C   = C_range[best_idx]
ax.axvline(best_C, color="mediumseagreen", linestyle="--",
           linewidth=2, label=f"Optimal C = {best_C:.3f}")

# Annotate regions
ax.axvspan(C_range[0], C_range[2],    alpha=0.07, color="tomato")
ax.axvspan(C_range[2], C_range[7],    alpha=0.07, color="mediumseagreen")
ax.axvspan(C_range[7], C_range[-1],   alpha=0.07, color="steelblue")

ax.text(C_range[1],    0.55, "Under-\nfitting",  ha="center", fontsize=9,  color="tomato")
ax.text(C_range[4],    0.55, "Sweet\nSpot",       ha="center", fontsize=9, color="mediumseagreen")
ax.text(C_range[11],   0.55, "Over-\nfitting",    ha="center", fontsize=9, color="steelblue")

ax.set_xlabel("C (Regularization Strength — higher C = less regularization)", fontsize=11)
ax.set_ylabel("AUC-ROC", fontsize=11)
ax.set_title("Validation Curve: LogisticRegression C Parameter\n"
             "Shaded bands show ±1 standard deviation across 5 folds",
             fontsize=12)
ax.legend(fontsize=10)
ax.set_ylim(0.50, 1.02)

plt.tight_layout()
plt.savefig("outputs/validation_curve_C.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"Optimal C: {best_C:.4f}")
print(f"Best CV AUC: {val_mean[best_idx]:.4f} ± {val_std[best_idx]:.4f}")
```

#### Reading a Validation Curve

The validation curve tells a story about the regularization-complexity tradeoff:

**Left side (small C = strong regularization):** The model is heavily constrained — high bias, low variance. Both training and validation scores are low. The model is underfitting.

**Middle (optimal C):** Training and validation scores are both high and close together. The model has found the right complexity for this dataset.

**Right side (large C = weak regularization):** The training score is very high but the validation score drops or plateaus. The model is overfitting — it is learning training-set noise rather than generalizable patterns.

```python
# ── Example 2: Decision Tree max_depth ───────────────────────────
from sklearn.tree import DecisionTreeClassifier

depth_range = range(1, 20)

tree_pipe = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeClassifier(random_state=42)),
])

train_scores_dt, val_scores_dt = validation_curve(
    tree_pipe,
    X_train, y_train,
    param_name  = "model__max_depth",
    param_range = depth_range,
    cv          = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring     = "roc_auc",
    n_jobs      = -1,
)

fig, ax = plt.subplots(figsize=(11, 6))

train_m = train_scores_dt.mean(axis=1)
train_s = train_scores_dt.std(axis=1)
val_m   = val_scores_dt.mean(axis=1)
val_s   = val_scores_dt.std(axis=1)

ax.plot(list(depth_range), train_m, "o-", color="steelblue",
        linewidth=2, markersize=7, label="Training score")
ax.fill_between(list(depth_range), train_m-train_s, train_m+train_s,
                alpha=0.15, color="steelblue")
ax.plot(list(depth_range), val_m, "s-", color="tomato",
        linewidth=2, markersize=7, label="CV score")
ax.fill_between(list(depth_range), val_m-val_s, val_m+val_s,
                alpha=0.15, color="tomato")

best_depth = list(depth_range)[np.argmax(val_m)]
ax.axvline(best_depth, color="mediumseagreen", linestyle="--",
           linewidth=2, label=f"Optimal depth = {best_depth}")

ax.set_xlabel("max_depth", fontsize=11)
ax.set_ylabel("AUC-ROC", fontsize=11)
ax.set_title("Validation Curve: Decision Tree max_depth\n"
             "Training score monotonically increases; CV score has a maximum",
             fontsize=12)
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig("outputs/validation_curve_depth.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"Optimal max_depth: {best_depth}")
print(f"Best CV AUC: {val_m[np.argmax(val_m)]:.4f}")
```

The decision tree validation curve shows a pattern seen in virtually every tree-based model: training score reaches 1.0 for any depth ≥ some moderate value (the tree memorizes every training example), while the validation score rises to a maximum and then falls or plateaus. The maximum of the validation curve identifies the depth at which the tree captures signal without memorizing noise.

---

### 29.5 Learning Curves

A **learning curve** varies the training set size and plots both training and validation score for each size. It answers the question: *would collecting more data improve this model?*

```python
from sklearn.model_selection import learning_curve

# Learning curve for the logistic regression pipeline
train_sizes, train_scores_lc, val_scores_lc = learning_curve(
    make_pipeline(C=best_C),
    X_train, y_train,
    train_sizes = np.linspace(0.10, 1.0, 10),
    cv          = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring     = "roc_auc",
    n_jobs      = -1,
)

# For a decision tree (likely overfitting) — for comparison
train_sizes_dt, train_scores_lc_dt, val_scores_lc_dt = learning_curve(
    Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(max_depth=None, random_state=42)),
    ]),
    X_train, y_train,
    train_sizes = np.linspace(0.10, 1.0, 10),
    cv          = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring     = "roc_auc",
    n_jobs      = -1,
)

fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

def plot_learning_curve(ax, sizes, train_sc, val_sc, title):
    t_m = train_sc.mean(axis=1)
    t_s = train_sc.std(axis=1)
    v_m = val_sc.mean(axis=1)
    v_s = val_sc.std(axis=1)

    ax.plot(sizes, t_m, "o-", color="steelblue", linewidth=2,
            markersize=7, label="Training score")
    ax.fill_between(sizes, t_m-t_s, t_m+t_s, alpha=0.15, color="steelblue")

    ax.plot(sizes, v_m, "s-", color="tomato", linewidth=2,
            markersize=7, label="Cross-validation score")
    ax.fill_between(sizes, v_m-v_s, v_m+v_s, alpha=0.15, color="tomato")

    # Annotate convergence gap
    final_gap = t_m[-1] - v_m[-1]
    ax.annotate(f"Gap: {final_gap:.3f}",
                xy=(sizes[-1], (t_m[-1]+v_m[-1])/2),
                xytext=(sizes[-2], (t_m[-1]+v_m[-1])/2 + 0.05),
                arrowprops=dict(arrowstyle="->", color="grey"),
                fontsize=10, color="grey")

    ax.set_xlabel("Training set size", fontsize=11)
    ax.set_ylabel("AUC-ROC", fontsize=11)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9)
    ax.set_ylim(0.40, 1.05)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x)}"))


plot_learning_curve(
    axes[0], train_sizes, train_scores_lc, val_scores_lc,
    f"Logistic Regression (C={best_C:.3f})\nConverging — gap closing with more data"
)
plot_learning_curve(
    axes[1], train_sizes_dt, train_scores_lc_dt, val_scores_lc_dt,
    "Unpruned Decision Tree\nOverfitting — gap persistent regardless of data size"
)

plt.suptitle("Learning Curves: Does More Data Help?", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/learning_curves.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Reading a Learning Curve

**Pattern 1: Converging scores (logistic regression)**
- Training score starts high but decreases as more data is added (harder to memorize larger datasets)
- Validation score starts low but increases as more data is added (more training examples → better generalization)
- The two curves converge — the gap closes
- **Interpretation:** This model would benefit from more data. More training examples should further improve validation score.
- **Action:** If validation score is still unsatisfactory after collecting more data, the model has high bias — use a more complex model.

**Pattern 2: Persistent gap (unpruned decision tree)**
- Training score stays very high regardless of data size (the tree memorizes everything)
- Validation score improves slightly but the gap never closes
- Adding more data will not close an overfitting gap for a high-variance model
- **Interpretation:** This model is overfitting. More data alone will not fix it.
- **Action:** Regularize (reduce depth, increase min_samples_leaf), or switch to an ensemble method.

#### The Decision Table for Learning Curves

```python
print("Learning Curve Interpretation Guide:\n")
print(f"{'Observation':<45} {'Diagnosis':<20} {'Action'}")
print("─" * 100)
interpretations = [
    ("Large gap, gap shrinking as N increases",
     "High variance, fixable",
     "Collect more data"),
    ("Large gap, gap NOT shrinking as N increases",
     "High variance, unfixable by data",
     "Regularize; use different model"),
    ("Small gap, both scores improving",
     "High bias",
     "More complex model; add features"),
    ("Small gap, both scores converged but low",
     "High bias, near ceiling",
     "Better features; different approach"),
    ("Small gap, both scores high, converged",
     "Good fit",
     "Done — deploy this model"),
]
for obs, diag, action in interpretations:
    print(f"  {obs:<43} {diag:<20} {action}")
```

---

### 29.6 The Bias-Variance Tradeoff in Practice

#### The Null Model: Your True Baseline

Before claiming any model "works," you must demonstrate that it outperforms the simplest possible model — one that makes predictions without using any features at all. This is the **null model** (or **dummy model**).

```python
from sklearn.dummy import DummyClassifier

# Null model 1: always predict the majority class
dummy_majority = DummyClassifier(strategy="most_frequent")

# Null model 2: predict class probabilities proportional to training set
dummy_stratified = DummyClassifier(strategy="stratified", random_state=42)

# Null model 3: always predict class proportions (best dummy for AUC)
dummy_prior = DummyClassifier(strategy="prior")

print("Null model cross-validated AUC (5-fold):\n")
for name, dummy in [("Most frequent class", dummy_majority),
                     ("Stratified random",   dummy_stratified),
                     ("Prior probability",   dummy_prior)]:
    scores = cross_val_score(
        dummy, X_train, y_train,
        cv      = StratifiedKFold(5, shuffle=True, random_state=42),
        scoring = "roc_auc",
        n_jobs  = -1,
    )
    print(f"  {name:<25}: {scores.mean():.4f} ± {scores.std():.4f}")

print()
print(f"  Logistic Regression  (C={best_C:.3f}): "
      f"{cross_val_score(make_pipeline(best_C), X_train, y_train, cv=5, scoring='roc_auc', n_jobs=-1).mean():.4f}")
```

The null model for AUC should score approximately 0.50 — random ranking. A model with AUC 0.75 is genuinely useful because it ranks 75% of churners above non-churners — far better than random. A model with AUC 0.52 is barely better than random — it is not useful regardless of what its training accuracy shows.

**The null model rule:** Never report model performance without comparing to a null model. If your model does not outperform the null, either the features carry no predictive signal, or there is a bug in the pipeline.

#### Comparing Models Statistically

When two models have similar cross-validation scores, how do you know whether the difference is real or just sampling noise?

```python
from scipy import stats

# Compare logistic regression to a more complex model
from sklearn.ensemble import RandomForestClassifier

lr_scores = cross_val_score(
    make_pipeline(C=best_C),
    X_train, y_train,
    cv      = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring = "roc_auc",
    n_jobs  = -1,
)

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
])
rf_scores = cross_val_score(
    rf_pipeline,
    X_train, y_train,
    cv      = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring = "roc_auc",
    n_jobs  = -1,
)

# Paired t-test: are the score differences statistically significant?
t_stat, p_val = stats.ttest_rel(rf_scores, lr_scores)
diff          = rf_scores - lr_scores

print("Model Comparison: Random Forest vs. Logistic Regression\n")
print(f"{'Model':<30} {'Mean AUC':>10} {'Std':>8}")
print("-" * 50)
print(f"  Logistic Regression   {lr_scores.mean():>10.4f} {lr_scores.std():>8.4f}")
print(f"  Random Forest         {rf_scores.mean():>10.4f} {rf_scores.std():>8.4f}")
print(f"\nDifference (RF - LR):")
print(f"  Mean: {diff.mean():+.4f}")
print(f"  Std:  {diff.std():.4f}")
print(f"\nPaired t-test:")
print(f"  t-statistic: {t_stat:.4f}")
print(f"  p-value:     {p_val:.4f}")

if p_val < 0.05:
    winner = "Random Forest" if diff.mean() > 0 else "Logistic Regression"
    print(f"  Conclusion: {winner} is significantly better (p < 0.05)")
else:
    print(f"  Conclusion: No statistically significant difference (p = {p_val:.3f})")
    print(f"  With only 5 folds, the test has low power — prefer the simpler model")

print(f"\nBusiness implication: even a 0.03 AUC improvement may not justify")
print(f"the added complexity of Random Forest over Logistic Regression,")
print(f"given that Logistic Regression coefficients are directly interpretable.")
```

**A caution on 5-fold paired t-tests:** With only 5 paired observations, the test has very low statistical power. A difference that is real but small (AUC 0.74 vs. 0.76) will not reach significance. Use the paired t-test as one signal alongside practical significance (is the difference large enough to matter for the business decision?) rather than a definitive gate.

#### Final Model Selection Decision

```python
# Assemble the full model comparison
models_to_compare = {
    "Null (majority class)":     DummyClassifier(strategy="most_frequent"),
    "Logistic Regression (tuned)": make_pipeline(best_C),
    "Decision Tree (depth=5)":   Pipeline([("preprocessor", preprocessor),
                                             ("model", DecisionTreeClassifier(
                                                 max_depth=5, random_state=42))]),
    "Random Forest":             rf_pipeline,
}

print("Model Comparison — 5-Fold Stratified CV AUC:\n")
print(f"{'Model':<35} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
print("─" * 70)

comparison_rows = []
for name, model in models_to_compare.items():
    scores = cross_val_score(
        model, X_train, y_train,
        cv      = StratifiedKFold(5, shuffle=True, random_state=42),
        scoring = "roc_auc",
        n_jobs  = -1,
    )
    comparison_rows.append({
        "model": name, "mean": scores.mean(), "std": scores.std(),
        "min": scores.min(), "max": scores.max(),
    })
    print(f"  {name:<33} {scores.mean():>8.4f} {scores.std():>8.4f} "
          f"{scores.min():>8.4f} {scores.max():>8.4f}")

comp_df = pd.DataFrame(comparison_rows).sort_values("mean", ascending=False)

# Visualize
fig, ax = plt.subplots(figsize=(10, 5))
colors = ["tomato" if "Null" in m else
          "mediumseagreen" if "Logistic" in m else
          "steelblue"
          for m in comp_df["model"]]

bars = ax.barh(comp_df["model"], comp_df["mean"],
               xerr=comp_df["std"], color=colors,
               alpha=0.85, height=0.5,
               error_kw={"elinewidth": 2, "ecolor": "black", "capsize": 4})

# Annotate
for bar, (_, row) in zip(bars, comp_df.iterrows()):
    ax.text(row["mean"] + 0.003, bar.get_y() + bar.get_height()/2,
            f"{row['mean']:.3f} ± {row['std']:.3f}",
            va="center", fontsize=10)

ax.set_xlabel("Cross-Validated AUC-ROC", fontsize=11)
ax.set_title("Model Comparison — 5-Fold Stratified Cross-Validation\n"
             "Error bars = ±1 std across folds",
             fontsize=12)
ax.set_xlim(0.4, 1.05)
ax.axvline(0.5, color="grey", linestyle=":", linewidth=1, label="Random baseline")
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### Chapter Summary

This chapter established cross-validation as the foundation of honest model evaluation:

- **The single train-test split** is insufficient for model selection — evaluating multiple models on the test set inflates the apparent performance of the best one through selection bias. More models compared = more inflation.
- **K-fold cross-validation** splits the training set into k folds and trains/evaluates on each, reporting the mean and standard deviation across all k scores. The mean is the performance estimate; the standard deviation is its uncertainty.
- **`cross_val_score()`** provides the simple API; **`cross_validate()`** returns multiple metrics, training scores, and timing. **Always set `return_train_score=True`** to diagnose overfitting.
- **`StratifiedKFold`** preserves class proportions in each fold for classification problems. Always use it for classification.
- **Diagnosing underfitting and overfitting** from the training/validation gap: small gap + low scores = underfitting; large gap = overfitting; small gap + acceptable scores = good fit.
- **Validation curves** vary one hyperparameter and show where the model transitions from underfitting to good fit to overfitting. The maximum of the validation curve identifies the optimal hyperparameter value.
- **Learning curves** vary the training set size and show whether more data would help. Converging scores → more data helps. Persistent gap → overfitting, data won't fix it.
- **The null model** (`DummyClassifier`) is the mandatory baseline. A model that does not outperform the null model is not useful regardless of its training accuracy.

---

### Key Terms

**Cross-validation (CV)** — A resampling procedure that estimates model performance by training and evaluating on multiple train/validation splits of the data.

**K-fold cross-validation** — Divides data into k folds; trains on k-1 folds and evaluates on the held-out fold, repeating k times.

**`cross_val_score()`** — Returns an array of k scores, one per fold. Quick and simple.

**`cross_validate()`** — Returns a dict with test scores, optional training scores, fit time, and score time. More detailed than `cross_val_score`.

**`StratifiedKFold`** — K-fold cross-validator that preserves class proportions in each fold. Required for classification.

**Validation curve** — Plot of training and CV score vs. one hyperparameter value. Identifies underfitting, good fit, and overfitting regions.

**Learning curve** — Plot of training and CV score vs. training set size. Diagnoses whether more data would improve performance.

**Null model** — A model that ignores features entirely (e.g., `DummyClassifier(strategy="most_frequent")`). Sets the performance floor any useful model must exceed.

**Selection bias** — Optimistic inflation of model performance caused by evaluating multiple models on the same test set and reporting the best result.

**`return_train_score=True`** — `cross_validate` parameter that computes training scores alongside validation scores, enabling overfitting diagnosis.

**`param_name` in `validation_curve`** — Uses the `step__parameter` convention for parameters inside a Pipeline (e.g., `"model__C"` for the `C` parameter of the `"model"` step).

---

### Review Questions

1. You build ten logistic regression models with different C values, evaluate each on the same test set, and report the best. Why is this score optimistic, and how large might the inflation be?
2. A 5-fold CV produces scores [0.72, 0.81, 0.74, 0.78, 0.75]. What is the point estimate and what is its uncertainty? How would you report this to a stakeholder?
3. Your model produces training AUC 0.95 and CV AUC 0.72. Which diagnostic pattern does this match? Name two possible remedies.
4. A learning curve shows that training and validation scores converge at approximately 0.65 AUC, regardless of training set size. What does this tell you about the model's bias-variance profile, and what action would you take?
5. You compare two models: Model A has CV AUC 0.77 ± 0.08 and Model B has CV AUC 0.75 ± 0.02. A colleague says "A is clearly better." Do you agree? What additional information would help?
6. The null model (`DummyClassifier`) achieves AUC 0.50 and your logistic regression achieves AUC 0.53. Is the logistic regression model useful? What questions would you ask before concluding?

---

### Exercises

**Exercise 29.1 — CV vs. Train-Test Comparison**

Evaluate the Chapter 28 baseline pipeline using both methods:
1. Single 80/20 train-test split — report test AUC
2. 5-fold stratified CV on the same training data — report mean ± std AUC

Repeat the single split 20 times with different `random_state` values (0–19). Plot the distribution of the 20 test AUC values and mark the CV mean with a vertical line. How much does the single-split score vary? How does the CV mean compare to the distribution of single-split scores?

**Exercise 29.2 — Validation Curve Analysis**

Produce validation curves for:
1. Logistic Regression: vary `C` from 0.001 to 1000 (log scale)
2. Decision Tree: vary `max_depth` from 1 to 20

For each curve:
- Identify the underfitting, sweet spot, and overfitting regions
- Mark the optimal parameter value
- Report the best CV AUC and its standard deviation
- Write a two-sentence interpretation for each

**Exercise 29.3 — Learning Curve Interpretation**

Produce learning curves for both the logistic regression pipeline and an unpruned decision tree. For each:
1. At what training set size do the curves converge (or show the largest gap)?
2. Would adding 200 more training examples help the logistic regression? The decision tree?
3. Plot both curves on the same axes for direct comparison

**Exercise 29.4 — Model Comparison Dashboard**

Compare five models using consistent 5-fold stratified CV:
- `DummyClassifier(strategy="most_frequent")`
- `LogisticRegression` (with tuned C from Exercise 29.2)
- `DecisionTreeClassifier(max_depth=5)`
- `DecisionTreeClassifier(max_depth=None)` (unpruned)
- `RandomForestClassifier(n_estimators=100)`

For each model, report: mean AUC, std AUC, mean F1, training AUC. Plot a horizontal bar chart with error bars. Write a Markdown recommendation: which model would you select, and why?

**Exercise 29.5 — The Null Model Experiment**

Using the churn dataset, fit four null models:
- `strategy="most_frequent"`
- `strategy="prior"`
- `strategy="stratified"`
- `strategy="uniform"`

For each, compute 5-fold CV AUC, accuracy, and balanced accuracy. Then compute the same metrics for the logistic regression pipeline. Write a paragraph explaining why AUC ≈ 0.50 for all null models regardless of strategy, and why the logistic regression's AUC is a meaningful improvement.

---

### Challenge Problem

**Exercise 29.6 — Repeated K-Fold and Confidence Intervals**

Standard 5-fold CV uses a single partitioning of the data. **Repeated k-fold CV** repeats the entire k-fold procedure multiple times with different random seeds, providing a more reliable performance estimate by averaging over many possible partitionings.

1. Implement repeated stratified k-fold using `RepeatedStratifiedKFold(n_splits=5, n_repeats=10)` from sklearn. This gives 50 scores (5 folds × 10 repeats).

2. Compare the estimates from:
   - Single 5-fold CV: mean and std of 5 scores
   - Repeated 10×5-fold CV: mean and std of 50 scores

3. For the same logistic regression pipeline, compute:
   - The 95% confidence interval using the t-distribution (50 scores, df=49)
   - The bootstrap 95% CI by resampling the 50 CV scores 10,000 times

4. Plot a distribution of the 50 repeated CV scores with the mean and 95% CI annotated.

5. Write a paragraph explaining: when is repeated CV worth the extra computation time, and when is single 5-fold sufficient?

*Repeated k-fold is the gold standard for model evaluation in research settings where you need tight confidence intervals on performance estimates. Production ML teams typically use it for final model validation before deployment. Understanding when it matters — and when 5-fold is sufficient — is the sign of a mature ML practitioner.*

---

> **Looking Ahead:** Chapter 30 takes the cross-validation framework from this chapter and uses it to systematically search for the best hyperparameter configuration — `GridSearchCV` for exhaustive search over small grids, and `RandomizedSearchCV` for efficient sampling over large spaces. Critically, it also introduces nested cross-validation: the technique that ensures the hyperparameter tuning procedure itself is evaluated honestly, not just the individual model configurations.

---

*Chapter 29 of 36 — Section 5: Predictive Modeling with Scikit-learn*
*Next: Chapter 30 — Hyperparameter Tuning*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-5)**</sub>

---


## Chapter 30: Hyperparameter Tuning

### Learning Objectives

By the end of this chapter, you will be able to:

1. Distinguish parameters from hyperparameters and explain why hyperparameters cannot be learned from data
2. Access and set hyperparameters of a Pipeline using `get_params()` and `set_params()`
3. Build and run a `GridSearchCV` over a defined hyperparameter grid with a Pipeline
4. Interpret `cv_results_`, `best_params_`, and `best_score_` from a completed grid search
5. Use `RandomizedSearchCV` with distribution objects to explore continuous parameter spaces efficiently
6. Explain the double-dipping problem and implement nested cross-validation to avoid it
7. Apply a practical tuning strategy: coarse grid → refine → budget-aware
8. Decide when hyperparameter tuning adds value and when it does not

---

### Introduction

The cross-validation framework from Chapter 29 provides honest estimates of model performance. But what it cannot answer on its own is: **is this the best configuration of the model we have chosen?**

Every machine learning model has **hyperparameters** — settings that control the model's behavior but cannot be learned from the training data. The regularization strength C in logistic regression. The maximum tree depth in a decision tree. The number of trees in a random forest. These parameters must be chosen by the analyst, and the choice has a large effect on model quality.

The naïve approach — try a few values manually, pick the one with the best test score — suffers from exactly the problem Chapter 29 identified: it converts the test set into a selection set and inflates reported performance. The principled approach is **cross-validated hyperparameter search**: try many configurations, evaluate each using cross-validation (not the test set), and select the configuration with the best cross-validation score. The test set is reserved for the final, post-selection evaluation.

This chapter covers three increasingly sophisticated implementations of this idea: `GridSearchCV` (exhaustive search), `RandomizedSearchCV` (budget-efficient sampling), and nested cross-validation (the full methodologically rigorous approach for performance estimation alongside tuning).

---

### 30.1 What Is a Hyperparameter?

#### Parameters vs. Hyperparameters

**Parameters** are learned from training data by the fitting algorithm. You do not choose them — the model finds the values that minimize the training loss. Examples: the coefficients β in linear regression, the split thresholds in a decision tree, the weights in a neural network.

**Hyperparameters** are set before training. The fitting algorithm does not adjust them — they control how the fitting algorithm works. Examples: the regularization strength, the tree depth limit, the number of trees in an ensemble, the learning rate. Because they are not learned from data, they cannot be optimized by training on the training set. Choosing them requires an external evaluation loop.

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV,
    RandomizedSearchCV, cross_val_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import (StandardScaler, PowerTransformer,
                                    OrdinalEncoder, OneHotEncoder)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import loguniform, randint
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# ── Reconstruct working dataset ──────────────────────────────────
n = 500

df = pd.DataFrame({
    "recency_days":  rng.integers(1, 365, n).astype(float),
    "frequency":     rng.integers(1, 50, n).astype(float),
    "monetary":      rng.lognormal(8.5, 0.7, n),
    "tenure_days":   rng.integers(30, 1825, n).astype(float),
    "rev_30d":       rng.lognormal(7.0, 0.8, n),
    "rev_90d":       rng.lognormal(7.8, 0.6, n),
    "n_products":    rng.integers(1, 8, n).astype(float),
    "pct_weekend":   rng.uniform(0, 0.5, n),
    "purchase_rate": rng.lognormal(-1.5, 0.8, n),
    "region":        rng.choice(["East","West","North","South"], n),
    "tier":          rng.choice(["Bronze","Silver","Gold","Platinum"], n,
                                 p=[0.45,0.30,0.18,0.07]),
    "is_active":     rng.choice([0, 1], n, p=[0.25, 0.75]),
})
for col in ["rev_30d","n_products","pct_weekend"]:
    df.loc[rng.choice(n, int(n*0.05), replace=False), col] = np.nan

churn_logit = (0.005*df["recency_days"] - 0.04*df["frequency"]
               - 0.000001*df["monetary"]
               + 0.8*(df["tier"]=="Bronze").astype(float)
               - 0.5*df["is_active"]
               + rng.normal(0, 0.8, n))
df["churned"] = (1/(1+np.exp(-churn_logit)) > 0.45).astype(int)

NUMERIC_COLS     = ["recency_days","frequency","monetary","tenure_days",
                     "rev_30d","rev_90d","n_products","pct_weekend","purchase_rate"]
CATEGORICAL_COLS = ["region","tier"]
BOOLEAN_COLS     = ["is_active"]
FEATURE_COLS     = NUMERIC_COLS + CATEGORICAL_COLS + BOOLEAN_COLS

X = df[FEATURE_COLS]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── Standard preprocessor ────────────────────────────────────────
numeric_pipe = Pipeline([
    ("imputer",     SimpleImputer(strategy="median")),
    ("transformer", PowerTransformer(method="yeo-johnson")),
    ("scaler",      StandardScaler()),
])
preprocessor = ColumnTransformer([
    ("num",  numeric_pipe,
     NUMERIC_COLS),
    ("ord",  OrdinalEncoder(categories=[["Bronze","Silver","Gold","Platinum"]],
                             handle_unknown="use_encoded_value", unknown_value=-1),
     ["tier"]),
    ("nom",  OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary"),
     ["region"]),
    ("bool", "passthrough", BOOLEAN_COLS),
], verbose_feature_names_out=False)
```

#### Accessing Hyperparameters with `get_params()`

```python
# Build a pipeline and inspect ALL its settable parameters
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])

# get_params() shows every parameter of every step
all_params = pipeline.get_params()

print("Pipeline parameters (subset — those most relevant to tune):\n")
tunable = {k: v for k, v in all_params.items()
           if any(k.startswith(p) for p in
                  ["model__C", "model__penalty", "model__solver",
                   "preprocessor__num__imputer__strategy",
                   "preprocessor__num__transformer"])}
for k, v in sorted(tunable.items()):
    print(f"  {k:<60} = {v}")
```

The `__` separator is the naming convention for accessing nested parameters in a Pipeline: `"model__C"` means the `C` parameter of the step named `"model"`. For a nested pipeline like `preprocessor__num__imputer__strategy`, each `__` descends one level deeper.

#### Setting Hyperparameters with `set_params()`

```python
# set_params() allows changing any parameter without rebuilding the pipeline
pipeline.set_params(model__C=0.1)
print(f"After set_params: model__C = {pipeline.get_params()['model__C']}")

pipeline.set_params(model__C=1.0)  # Reset to original
```

---

### 30.2 Grid Search Cross-Validation

`GridSearchCV` evaluates every combination of specified parameter values using cross-validation and selects the configuration with the best mean validation score.

#### Defining the Parameter Grid

```python
# Parameter grid: every combination of these values will be tried
param_grid = {
    "model__C":       [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
    "model__penalty": ["l1", "l2"],    # Two regularization types
    "model__solver":  ["liblinear"],   # Only solver that supports both l1 and l2
}

# Number of combinations: 6 × 2 × 1 = 12
# Number of model fits: 12 combinations × 5 folds = 60 fits
n_combinations = len(param_grid["model__C"]) * len(param_grid["model__penalty"])
n_fits         = n_combinations * 5
print(f"Grid search: {n_combinations} combinations × 5 folds = {n_fits} total fits")
```

#### Running `GridSearchCV`

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator  = pipeline,
    param_grid = param_grid,
    cv         = cv,
    scoring    = "roc_auc",
    refit      = True,      # Refit best model on all training data (default)
    n_jobs     = -1,
    verbose    = 0,
)

grid_search.fit(X_train, y_train)

print("Grid search complete.")
print(f"\nBest parameters:   {grid_search.best_params_}")
print(f"Best CV AUC:       {grid_search.best_score_:.4f}")
```

When `refit=True` (the default), scikit-learn automatically retrains the best configuration on the **entire** training set after the search. `grid_search` itself becomes the deployable model — you call `grid_search.predict()` and `grid_search.predict_proba()` directly on it.

#### Inspecting `cv_results_`

```python
# cv_results_ contains detailed results for every configuration
results_df = pd.DataFrame(grid_search.cv_results_)

# Select the most useful columns for display
display_cols = [
    "param_model__C", "param_model__penalty",
    "mean_test_score", "std_test_score",
    "mean_fit_time", "rank_test_score",
]
results_display = (
    results_df[display_cols]
    .sort_values("rank_test_score")
    .rename(columns={
        "param_model__C":       "C",
        "param_model__penalty": "penalty",
        "mean_test_score":      "mean_AUC",
        "std_test_score":       "std_AUC",
        "mean_fit_time":        "fit_time_s",
        "rank_test_score":      "rank",
    })
)

print("Grid Search Results (sorted by rank):\n")
print(results_display.round(4).to_string(index=False))
```

#### Visualizing the Grid Search

```python
# Heatmap of mean CV AUC across the parameter grid
pivot = (results_df
         .assign(C=results_df["param_model__C"].astype(float),
                 penalty=results_df["param_model__penalty"])
         .pivot(index="penalty", columns="C", values="mean_test_score"))

fig, ax = plt.subplots(figsize=(10, 4))
sns.heatmap(pivot, annot=True, fmt=".4f", cmap="RdYlGn",
            vmin=0.6, vmax=0.9, linewidths=0.5,
            cbar_kws={"label": "Mean CV AUC"}, ax=ax)
ax.set_title("Grid Search Results: Mean CV AUC by C and Penalty\n"
             "★ marks the best configuration", fontsize=12)

# Mark best cell
best_row = results_df.loc[results_df["rank_test_score"]==1]
best_C_pos = list(pivot.columns).index(float(best_row["param_model__C"].values[0]))
best_pen_pos = list(pivot.index).index(best_row["param_model__penalty"].values[0])
ax.text(best_C_pos + 0.5, best_pen_pos + 0.5, "★",
        ha="center", va="center", fontsize=18, color="navy")

plt.tight_layout()
plt.savefig("outputs/grid_search_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Predicting with the Best Estimator

```python
# After refit=True, grid_search IS the best pipeline — predict directly
y_pred_gs    = grid_search.predict(X_test)
y_proba_gs   = grid_search.predict_proba(X_test)[:, 1]
test_auc_gs  = roc_auc_score(y_test, y_proba_gs)

print(f"Best model from grid search:")
print(f"  C = {grid_search.best_params_['model__C']}")
print(f"  penalty = {grid_search.best_params_['model__penalty']}")
print(f"  Best CV AUC:  {grid_search.best_score_:.4f}")
print(f"  Test AUC:     {test_auc_gs:.4f}")
print(f"\nNote: test AUC is evaluated ONCE here, at the end.")
print(f"It was not used to guide any selection during the search.")
```

#### The Curse of Dimensionality in Grid Search

```python
# How grid search cost grows with parameter count
print("Grid search computational cost:\n")
print(f"{'Parameters':<12} {'Values each':>14} {'Combinations':>14} {'Fits (5-fold)':>15}")
print("─" * 60)
for n_params, n_vals in [(1,6),(2,6),(3,6),(4,6),(5,6)]:
    combos = n_vals ** n_params
    fits   = combos * 5
    print(f"  {n_params:>10}   {n_vals:>14}   {combos:>14,}   {fits:>15,}")

print("\nWith 5 parameters of 6 values each: 7,776 combinations × 5 folds = 38,880 fits")
print("This quickly becomes computationally prohibitive.")
print("→ Use RandomizedSearchCV for large parameter spaces (section 30.3)")
```

---

### 30.3 Randomized Search

`RandomizedSearchCV` samples `n_iter` configurations at random from the specified parameter distributions, rather than exhaustively evaluating all combinations. For large parameter spaces, this is far more efficient — and empirically, random search often finds configurations as good as or better than grid search with a fraction of the evaluations.

#### Distribution Objects for Continuous Parameters

```python
from scipy.stats import loguniform, randint, uniform

# loguniform: samples from [a, b] on a log scale
# Perfect for parameters like C or alpha that span multiple orders of magnitude
C_dist    = loguniform(1e-3, 1e3)     # Equivalent to 10^[-3, 3]

# randint: samples integers from [a, b)
depth_dist = randint(3, 20)           # max_depth from 3 to 19

# uniform: samples from [a, a+b] on a linear scale
lr_dist    = uniform(0.01, 0.49)     # learning_rate from 0.01 to 0.50

# Preview the sampling behavior
samples_C     = C_dist.rvs(10000)
samples_depth = depth_dist.rvs(10000)
samples_lr    = lr_dist.rvs(10000)

fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].hist(np.log10(samples_C), bins=40, color="steelblue",
             alpha=0.75, edgecolor="white")
axes[0].set_title("loguniform(1e-3, 1e3)\nlog₁₀(C) is uniformly distributed")
axes[0].set_xlabel("log₁₀(C)")

axes[1].hist(samples_depth, bins=range(3,20), color="tomato",
             alpha=0.75, edgecolor="white", align="left")
axes[1].set_title("randint(3, 20)\nInteger max_depth")
axes[1].set_xlabel("max_depth")

axes[2].hist(samples_lr, bins=40, color="mediumseagreen",
             alpha=0.75, edgecolor="white")
axes[2].set_title("uniform(0.01, 0.50)\nlearning_rate (linear scale)")
axes[2].set_xlabel("learning_rate")

plt.suptitle("Distribution Objects for RandomizedSearchCV", fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig("outputs/search_distributions.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Running `RandomizedSearchCV`

```python
# RandomizedSearch on a Random Forest — 6 hyperparameters
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42, n_jobs=-1)),
])

param_distributions = {
    "model__n_estimators":     randint(50, 500),
    "model__max_depth":        [None, 3, 5, 7, 10, 15],
    "model__min_samples_leaf": randint(1, 30),
    "model__max_features":     ["sqrt", "log2", 0.3, 0.5, 0.7],
    "model__min_samples_split":randint(2, 20),
    "model__class_weight":     ["balanced", None],
}

# With 6 parameters and mixed types, grid search would be infeasible
# RandomizedSearch evaluates only n_iter=50 configurations
random_search = RandomizedSearchCV(
    estimator            = rf_pipeline,
    param_distributions  = param_distributions,
    n_iter               = 50,        # Evaluate 50 random configurations
    cv                   = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring              = "roc_auc",
    refit                = True,
    random_state         = 42,
    n_jobs               = -1,
    verbose              = 0,
)

random_search.fit(X_train, y_train)

print(f"RandomizedSearchCV complete (50 configurations × 5 folds = 250 fits)")
print(f"\nBest configuration:")
for param, value in random_search.best_params_.items():
    print(f"  {param.replace('model__',''):<25} = {value}")
print(f"\nBest CV AUC: {random_search.best_score_:.4f}")
```

#### Visualizing the Search Results

A **parallel coordinates plot** shows every evaluated configuration as a line spanning all parameter axes, colored by validation score. Configurations that cluster in certain regions visually identify where good configurations live:

```python
import matplotlib.cm as cm
from matplotlib.colors import Normalize

rf_results = pd.DataFrame(random_search.cv_results_)

# Select numeric parameter columns for plotting
param_cols = ["param_model__n_estimators", "param_model__min_samples_leaf",
              "param_model__min_samples_split"]
plot_df = rf_results[param_cols + ["mean_test_score"]].copy()
for col in param_cols:
    plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
plot_df = plot_df.dropna()

# Normalize for parallel coords
norm_df = (plot_df[param_cols] - plot_df[param_cols].min()) / \
          (plot_df[param_cols].max() - plot_df[param_cols].min())

fig, ax = plt.subplots(figsize=(12, 6))
cmap = cm.RdYlGn
norm = Normalize(vmin=plot_df["mean_test_score"].min(),
                 vmax=plot_df["mean_test_score"].max())

for _, row in norm_df.iterrows():
    score  = plot_df.loc[row.name, "mean_test_score"]
    color  = cmap(norm(score))
    values = [row[c] for c in param_cols]
    ax.plot(range(len(param_cols)), values, color=color, alpha=0.5, linewidth=1.2)

ax.set_xticks(range(len(param_cols)))
ax.set_xticklabels([c.replace("param_model__","") for c in param_cols], fontsize=10)
ax.set_ylabel("Normalized parameter value")
ax.set_title("Parallel Coordinates: 50 Random Configurations\n"
             "Green = higher AUC  |  Red = lower AUC", fontsize=12)

sm = cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
plt.colorbar(sm, ax=ax, label="Mean CV AUC")
plt.tight_layout()
plt.savefig("outputs/parallel_coords_search.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 30.4 Nested Cross-Validation

#### The Double-Dipping Problem

When you use cross-validation to select the best hyperparameters and then report the best CV score as the model's estimated performance, you are **double-dipping**: the same CV splits are used both to guide the selection and to estimate how good the selection is. The reported score is optimistic — it has been selected from among many scores rather than computed independently.

This is subtle. Each individual CV score is computed on a held-out fold — so far, so good. But when you report the *best* mean CV score across all hyperparameter configurations, you have effectively used those folds to select the best configuration. The folds that happened to produce good results contributed to the selection.

**Nested cross-validation** separates these two tasks into two distinct loops:

- **Inner loop:** hyperparameter selection (standard GridSearchCV or RandomizedSearchCV)
- **Outer loop:** evaluation of the selection procedure on folds that were not involved in selection

```python
# The nested CV pattern
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Inner: the tuning procedure
inner_search = GridSearchCV(
    estimator  = pipeline,
    param_grid = {"model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                  "model__solver": ["liblinear"]},
    cv         = inner_cv,
    scoring    = "roc_auc",
    refit      = True,
    n_jobs     = -1,
)

# Outer: evaluate the tuning procedure on held-out outer folds
# cross_val_score receives the GridSearchCV as the estimator
# For each outer fold: GridSearchCV is fitted (inner CV) on the outer training fold
#                      then evaluated on the outer test fold
nested_scores = cross_val_score(
    inner_search,     # The tuning procedure IS the estimator
    X_train, y_train,
    cv      = outer_cv,
    scoring = "roc_auc",
    n_jobs  = -1,
)

print("Nested Cross-Validation Results:")
print(f"  Outer fold scores: {nested_scores.round(4)}")
print(f"  Mean:              {nested_scores.mean():.4f}")
print(f"  Std:               {nested_scores.std():.4f}")
print()

# Compare to non-nested (optimistic) estimate
non_nested_scores = cross_val_score(
    pipeline,
    X_train, y_train,
    cv      = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring = "roc_auc",
    n_jobs  = -1,
)

print("Comparison:")
print(f"  Non-nested CV (just logistic regression, C=1.0):  "
      f"{non_nested_scores.mean():.4f} ± {non_nested_scores.std():.4f}")
print(f"  Nested CV (tuning procedure evaluated honestly):   "
      f"{nested_scores.mean():.4f} ± {nested_scores.std():.4f}")
print()
print("Nested CV is more pessimistic — and more honest.")
print("It answers: 'how well does my tuning procedure generalize?'")
print("Not: 'how well does my best-so-far configuration perform on the folds I used to select it?'")
```

#### What Each Evaluation Answers

```python
print("What each approach answers:\n")
qa = [
    ("pipeline.score(X_test, y_test)",
     "How does C=1.0 perform on this specific test split?",
     "Uses test set — one shot, potentially noisy"),

    ("cross_val_score(pipeline, ...)",
     "How does C=1.0 generalize on average?",
     "Does not tune — uses fixed C"),

    ("grid_search.best_score_",
     "What's the best CV score achievable by tuning C?",
     "Optimistic — selected from many CV evaluations"),

    ("cross_val_score(GridSearchCV(...), ...)",
     "How well does the tuning procedure generalize?",
     "Honest — tuning and evaluation are fully separated"),
]
for code, question, caveat in qa:
    print(f"  {code}")
    print(f"    Answers: {question}")
    print(f"    Caveat:  {caveat}")
    print()
```

---

### 30.5 Practical Hyperparameter Tuning Strategy

#### Step 1: Coarse Grid, Then Refine

```python
# ── Stage 1: Coarse grid — identify the right order of magnitude ──
stage1_grid = {"model__C": np.logspace(-3, 3, 7)}   # 7 values over 6 orders of magnitude

stage1 = GridSearchCV(
    pipeline,
    param_grid = stage1_grid,
    cv         = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring    = "roc_auc",
    n_jobs     = -1,
)
stage1.fit(X_train, y_train)
best_C_coarse = stage1.best_params_["model__C"]
best_AUC_coarse = stage1.best_score_

print(f"Stage 1 (coarse): Best C = {best_C_coarse:.4f}, AUC = {best_AUC_coarse:.4f}")

# ── Stage 2: Fine grid — zoom into the best region ────────────────
# Search ±1 order of magnitude around the best coarse value
C_fine_range = np.logspace(
    np.log10(best_C_coarse) - 1,
    np.log10(best_C_coarse) + 1,
    15
)

stage2 = GridSearchCV(
    pipeline,
    param_grid = {"model__C": C_fine_range},
    cv         = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring    = "roc_auc",
    n_jobs     = -1,
)
stage2.fit(X_train, y_train)
best_C_fine = stage2.best_params_["model__C"]
best_AUC_fine = stage2.best_score_

print(f"Stage 2 (fine):   Best C = {best_C_fine:.4f}, AUC = {best_AUC_fine:.4f}")
print(f"Improvement:      {best_AUC_fine - best_AUC_coarse:+.4f}")
```

#### Budget-Aware Planning

```python
print("Hyperparameter tuning budget planning:\n")
print(f"{'Configuration':<45} {'Fits':>8} {'Est. time':>12}")
print("─" * 70)

scenarios = [
    ("Grid: 6×2 params, 5-fold CV",             6*2*5,       0.5),
    ("Grid: 6×2×3 params, 5-fold CV",            6*2*3*5,     0.5),
    ("Grid: 6×2×3×4 params, 5-fold CV",          6*2*3*4*5,   0.5),
    ("Random: 50 iterations, 5-fold CV",          50*5,        0.5),
    ("Random: 100 iterations, 10-fold CV",        100*10,      2.0),
    ("Nested: outer 5, inner 3×10 configs",       5*3*10,      2.0),
    ("Gradient Boosting, 100 configs, 5-fold CV", 100*5,       5.0),
]

for name, n_fits, secs_per_fit in scenarios:
    total_secs = n_fits * secs_per_fit
    total_time = f"{total_secs:.0f}s" if total_secs < 60 else f"{total_secs/60:.0f}m"
    print(f"  {name:<43} {n_fits:>8,}   {total_time:>12}")
```

#### When Not to Tune

```python
# Quantify the gain from tuning for this dataset
baseline_cv = cross_val_score(pipeline, X_train, y_train,
                               cv=StratifiedKFold(5, shuffle=True, random_state=42),
                               scoring="roc_auc", n_jobs=-1)
tuned_cv    = np.array([stage2.best_score_])    # Best from fine grid

print("Is hyperparameter tuning worth it here?\n")
print(f"  Baseline (C=1.0):    {baseline_cv.mean():.4f} ± {baseline_cv.std():.4f}")
print(f"  Tuned (C={best_C_fine:.3f}):  {best_AUC_fine:.4f}")
print(f"  Improvement:         {best_AUC_fine - baseline_cv.mean():+.4f}")
print()
print("When NOT to tune:")
print("  - When baseline CV std > tuning improvement (noise dominates)")
print("  - When the model family is wrong (more data or better features needed)")
print("  - When the dataset is too small for reliable CV (< 200 rows)")
print("  - When interpretability of a fixed-parameter model is required")
```

#### The Final Tuned Pipeline

```python
# Assemble the final tuned pipeline for use in subsequent chapters
best_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(
        C            = best_C_fine,
        penalty      = grid_search.best_params_.get("model__penalty", "l2"),
        solver       = "liblinear",
        max_iter     = 1000,
        class_weight = "balanced",
        random_state = 42,
    )),
])
best_pipeline.fit(X_train, y_train)

test_auc_final = roc_auc_score(
    y_test, best_pipeline.predict_proba(X_test)[:, 1]
)

print("Final tuned pipeline — test set evaluation:")
print(f"  Best C:            {best_C_fine:.4f}")
print(f"  CV AUC (estimate): {best_AUC_fine:.4f}")
print(f"  Test AUC (actual): {test_auc_final:.4f}")
print(f"\nThis pipeline is used as the baseline for Chapters 31–36.")
```

---

### Chapter Summary

This chapter established the principled framework for hyperparameter optimization:

- **Hyperparameters** control the learning algorithm but cannot be learned from data. They require an external evaluation loop — cross-validation — to select.
- **`GridSearchCV`** evaluates every combination in a defined grid using cross-validation. `best_params_`, `best_score_`, and `cv_results_` provide full transparency. With `refit=True`, the result is a deployable model.
- **`RandomizedSearchCV`** samples `n_iter` configurations from distributions. It is the tool of choice for large parameter spaces (4+ hyperparameters) — it often matches grid search quality at 10–20% of the computation.
- **The double-dipping problem:** reporting the best CV score from a search as the model's performance estimate is optimistic, because those CV folds were used to make the selection. Nested cross-validation (outer `cross_val_score` wrapping inner `GridSearchCV`) provides an honest estimate of the tuning procedure's generalization.
- **Practical strategy:** coarse grid → refine → respect the computational budget. Know when tuning is not worth the cost.

---

### Key Terms

**Hyperparameter** — A model configuration setting that is specified before training and cannot be learned from the data.

**Parameter** — A model variable that is learned from the training data (e.g., regression coefficients, decision tree split thresholds).

**`get_params()` / `set_params()`** — Methods on any scikit-learn estimator that expose and modify hyperparameter values. Use the `step__param` notation for Pipeline parameters.

**`GridSearchCV`** — Exhaustive hyperparameter search: evaluates every combination in the specified grid using cross-validation.

**`param_grid`** — Dictionary mapping parameter names (using `step__param` notation) to lists of values to try.

**`cv_results_`** — Attribute of a fitted search object containing detailed per-configuration results: mean score, std score, fit time, rank.

**`best_params_`** — Dictionary of the hyperparameter values that produced the best CV score.

**`best_score_`** — The mean CV score of the best configuration.

**`refit=True`** — Default behavior that retrains the best configuration on the full training set after search completes.

**`RandomizedSearchCV`** — Hyperparameter search that samples `n_iter` random configurations from specified distributions.

**`loguniform(a, b)`** — A distribution that samples uniformly on the log scale between a and b. Appropriate for regularization parameters that span orders of magnitude.

**Nested cross-validation** — An evaluation framework with two loops: inner loop selects the best hyperparameters; outer loop evaluates how well that selection procedure generalizes.

**Double-dipping** — Reporting the best CV score from hyperparameter search as the model's performance estimate. Optimistic because selection and evaluation use the same folds.

**Coarse-to-fine grid search** — A two-stage strategy: first a coarse grid identifies the right order of magnitude; then a fine grid searches within that region.

---

### Review Questions

1. What is the difference between a parameter and a hyperparameter? Give two examples of each in the context of logistic regression and random forest.
2. You run a `GridSearchCV` with 8 C values × 3 penalty types × 5-fold CV. How many model fits does this perform? If each fit takes 0.3 seconds, how long will the search take?
3. You report the `best_score_` from a `GridSearchCV` as your model's estimated AUC. A colleague says this is optimistic. Why, and what would give a more honest estimate?
4. Explain why `RandomizedSearchCV` often performs as well as `GridSearchCV` at a fraction of the computational cost, using the idea of an "importance" distribution over the parameter space.
5. You run nested cross-validation and find that the nested score (0.74) is lower than the best GridSearchCV score (0.79). Which is a more trustworthy estimate of how the model will perform on new data? Why?
6. A colleague argues that you should always use the largest grid you can afford to maximize the chance of finding the best configuration. What risks does this create, even within a cross-validation framework?

---

### Exercises

**Exercise 30.1 — Grid Search on the Logistic Regression Pipeline**

Using the Chapter 28 pipeline:
1. Define a grid with C (6 values, log-spaced) and penalty (l1, l2) — 12 configurations
2. Run `GridSearchCV` with 5-fold stratified CV, scoring on `roc_auc`
3. Print the full `cv_results_` as a sorted DataFrame
4. Plot the CV AUC for each C value as a grouped bar chart (one bar per penalty type per C value)
5. Report: best C, best penalty, best CV AUC, and test AUC using the refitted best estimator

**Exercise 30.2 — Randomized Search on Random Forest**

Using the `RandomForestClassifier` pipeline:
1. Define distributions for: `n_estimators` (randint 50–500), `max_depth` (None + randint 3–20), `min_samples_leaf` (randint 1–30), `max_features` (["sqrt","log2",0.5])
2. Run `RandomizedSearchCV` with n_iter=30 and 5-fold CV
3. Visualize search results with a parallel coordinates plot (use `pd.plotting.parallel_coordinates`)
4. Report: best configuration, best CV AUC, and test AUC

**Exercise 30.3 — Nested Cross-Validation**

Implement nested CV for the logistic regression pipeline:
1. Inner CV: `StratifiedKFold(n_splits=3)` inside `GridSearchCV(param_grid=...)`
2. Outer CV: `StratifiedKFold(n_splits=5)` in `cross_val_score`
3. Report the 5 outer fold scores, their mean, and their std
4. Compare to the non-nested best `GridSearchCV` score from Exercise 30.1
5. Write a Markdown cell explaining the difference and what each number represents

**Exercise 30.4 — Budget Planning**

You want to tune a `HistGradientBoostingClassifier` with parameters: `max_iter` (50–500), `learning_rate` (0.01–0.3), `max_depth` (3–10), `l2_regularization` (0–1), `min_samples_leaf` (10–50).
1. Compute the cost of a 5-value grid search on all 5 parameters (5-fold CV)
2. Compute the cost of `RandomizedSearchCV` with n_iter=50 (5-fold CV)
3. If each fit takes 3 seconds, how long does each approach take?
4. Which would you choose? Justify with a one-paragraph rationale.

---

### Challenge Problem

**Exercise 30.5 — Successive Halving**

scikit-learn 0.24+ provides `HalvingGridSearchCV` and `HalvingRandomSearchCV`, which implement **successive halving** — an algorithm that evaluates all configurations on a small budget of resources (e.g., 20% of training data), eliminates the worst half, doubles the resources, and repeats until one configuration remains.

1. Import `HalvingRandomSearchCV` from `sklearn.model_selection`
2. Apply it to the Random Forest pipeline with the same parameter distributions as Exercise 30.2
3. Set `factor=3` (eliminate 2/3 of configurations at each round) and `resource="n_samples"`
4. Compare: total fits, total computation time, and best CV AUC vs. the standard `RandomizedSearchCV(n_iter=30)` from Exercise 30.2
5. Plot the number of configurations surviving each round as a funnel chart

*Successive halving is the principled solution to the exploration-exploitation tradeoff in hyperparameter search: spend less time on clearly bad configurations and more time on promising ones. It is particularly valuable when model fitting is slow — gradient boosting on large datasets — because it never spends a full 5-fold budget on configurations that are eliminated in round 1.*

---

> **Looking Ahead:** Chapter 31 focuses on linear models — the most interpretable family, and the correct starting point for almost every new prediction problem. Ridge and Lasso add regularization that directly addresses the overfitting risk identified in this chapter's tuning work. Logistic regression generalizes linear regression to binary classification with a single change to the output function. And non-linear feature engineering — adding polynomial and interaction terms inside the Pipeline — extends linear models to handle curved relationships without switching to a tree-based model.

---

*Chapter 30 of 36 — Section 5: Predictive Modeling with Scikit-learn*
*Next: Chapter 31 — Linear Models*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-5)**</sub>

---


## Chapter 31: Linear Models

### Learning Objectives

By the end of this chapter, you will be able to:

1. Fit and interpret `LinearRegression` for multi-feature regression and connect it to Chapter 13
2. Apply Ridge (L2) and Lasso (L1) regularization, interpret their effects on coefficients, and use `RidgeCV`/`LassoCV` for efficient tuning
3. Fit and interpret `LogisticRegression` for classification, including `predict_proba()`
4. Apply polynomial feature engineering inside a Pipeline to extend linear models to non-linear relationships
5. Interpret standardized coefficients as feature importance measures
6. Explain why correlated features complicate coefficient interpretation

---

### Introduction

Linear models are the foundation of supervised machine learning — not because they are always the most accurate, but because they are the most interpretable, the fastest to train, and the most reliable starting point. A logistic regression with 12 features can be inspected coefficient by coefficient: this feature increases churn probability by 40%, that feature decreases it by 25%. No black-box model offers this clarity.

This chapter builds linear models for both regression and classification within the scikit-learn Pipeline framework, connects them to the statistical regression from Chapter 13, and shows how regularization and feature engineering extend their power.

---

### 31.1 Linear Regression in scikit-learn

#### OLS in the Pipeline

```python
import pandas as pd
import numpy as np
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet,
                                   RidgeCV, LassoCV, LogisticRegression)
from sklearn.preprocessing import (StandardScaler, PowerTransformer,
                                    PolynomialFeatures, OrdinalEncoder, OneHotEncoder)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (train_test_split, cross_val_score,
                                      StratifiedKFold, KFold)
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# Working dataset — predict monetary value (regression target)
n = 500
df = pd.DataFrame({
    "recency_days":  rng.integers(1, 365, n).astype(float),
    "frequency":     rng.integers(1, 50, n).astype(float),
    "tenure_days":   rng.integers(30, 1825, n).astype(float),
    "n_products":    rng.integers(1, 8, n).astype(float),
    "pct_weekend":   rng.uniform(0, 0.5, n),
    "purchase_rate": rng.lognormal(-1.5, 0.8, n),
    "is_active":     rng.choice([0, 1], n, p=[0.25, 0.75]),
    "tier":          rng.choice(["Bronze","Silver","Gold","Platinum"], n,
                                 p=[0.45,0.30,0.18,0.07]),
})
df["monetary"] = (
    500 * df["frequency"] + 200 * df["tenure_days"]/365 +
    1000 * df["n_products"] + rng.normal(0, 2000, n)
).clip(0)

# Also add churn for classification chapters
churn_logit = (0.005*df["recency_days"] - 0.04*df["frequency"]
               + 0.8*(df["tier"]=="Bronze").astype(float)
               - 0.5*df["is_active"]
               + rng.normal(0, 0.8, n))
df["churned"] = (1/(1+np.exp(-churn_logit)) > 0.45).astype(int)

NUMERIC_COLS = ["recency_days","frequency","tenure_days",
                 "n_products","pct_weekend","purchase_rate"]
BOOL_COLS    = ["is_active"]

X_reg = df[NUMERIC_COLS + BOOL_COLS]
y_reg = df["monetary"]
X_cls = df[NUMERIC_COLS + BOOL_COLS + ["tier"]]
y_cls = df["churned"]

X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg,
                                            test_size=0.20, random_state=42)
X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(X_cls, y_cls,
                                                     test_size=0.20, random_state=42,
                                                     stratify=y_cls)

# Regression pipeline: impute → scale → OLS
reg_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
    ("model",   LinearRegression()),
])
reg_pipeline.fit(X_tr, y_tr)

train_r2 = reg_pipeline.score(X_tr, y_tr)
test_r2  = reg_pipeline.score(X_te, y_te)
test_rmse = np.sqrt(mean_squared_error(y_te, reg_pipeline.predict(X_te)))

print("LinearRegression Results:")
print(f"  Training R²:  {train_r2:.4f}")
print(f"  Test R²:      {test_r2:.4f}")
print(f"  Test RMSE:    ${test_rmse:,.2f}")
```

#### Interpreting Multiple Regression Coefficients

```python
# Extract and interpret coefficients
scaler_step = reg_pipeline.named_steps["scaler"]
model_step  = reg_pipeline.named_steps["model"]
feature_names = X_reg.columns.tolist()

# Raw coefficients: one unit change in feature → β change in monetary ($)
raw_coefs = pd.DataFrame({
    "feature":    feature_names,
    "coef_raw":   model_step.coef_,
    "coef_std":   model_step.coef_ * scaler_step.scale_,  # Standardized = raw × std
}).sort_values("coef_std", key=abs, ascending=False)

print("Regression Coefficients:\n")
print(f"{'Feature':<20} {'Raw Coef':>12} {'Std Coef':>12}  Interpretation")
print("─" * 80)
for _, row in raw_coefs.iterrows():
    direction = "↑ increases" if row["coef_raw"] > 0 else "↓ decreases"
    print(f"  {row['feature']:<18} {row['coef_raw']:>12.2f} {row['coef_std']:>12.2f}  "
          f"  1-unit change {direction} monetary by ${abs(row['coef_raw']):,.2f}")

print(f"\nIntercept: ${model_step.intercept_:,.2f}")
print(f"\nImportant: coefficients are partial effects —")
print(f"the effect of one feature holding all others constant.")
print(f"With correlated features (frequency & purchase_rate), individual")
print(f"coefficients can be misleading — see section 31.5.")
```

---

### 31.2 Regularized Linear Regression

Regularization adds a penalty term to the loss function that shrinks coefficients toward zero, trading some bias for reduced variance. It is the direct implementation of the bias-variance tradeoff from Chapter 27.

```python
# Compare OLS, Ridge, and Lasso on a high-dimensional version
# Add noise features to amplify the regularization effect
rng2 = np.random.default_rng(99)
n_noise = 20
X_noisy = pd.concat([
    X_reg,
    pd.DataFrame(rng2.normal(0, 1, (len(X_reg), n_noise)),
                 columns=[f"noise_{i}" for i in range(n_noise)],
                 index=X_reg.index)
], axis=1)

X_noisy_tr, X_noisy_te, _, _ = train_test_split(
    X_noisy, y_reg, test_size=0.20, random_state=42)

models = {
    "OLS (no regularization)": LinearRegression(),
    "Ridge (L2, α=10)":        Ridge(alpha=10),
    "Lasso (L1, α=10)":        Lasso(alpha=10, max_iter=5000),
}

print("Effect of regularization on noisy features:\n")
print(f"{'Model':<30} {'Train R²':>10} {'Test R²':>10} {'Non-zero coefs':>15}")
print("─" * 70)

for name, model in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    pipe.fit(X_noisy_tr, _)  # _ is y_tr from the outer scope
    pipe.fit(X_noisy_tr, y_tr)
    train_r2_n = pipe.score(X_noisy_tr, y_tr)
    test_r2_n  = pipe.score(X_noisy_te, y_te)
    n_nonzero  = np.sum(np.abs(pipe.named_steps["model"].coef_) > 1e-6)
    print(f"  {name:<28}  {train_r2_n:>10.4f}  {test_r2_n:>10.4f}  {n_nonzero:>15}")

# Visualize the regularization path for Lasso
alphas = np.logspace(-1, 4, 80)
coef_paths = np.zeros((len(alphas), X_noisy_tr.shape[1]))

scaler_path = StandardScaler()
X_noisy_tr_sc = scaler_path.fit_transform(X_noisy_tr)

for i, alpha in enumerate(alphas):
    lasso = Lasso(alpha=alpha, max_iter=10000)
    lasso.fit(X_noisy_tr_sc, y_tr)
    coef_paths[i] = lasso.coef_

fig, ax = plt.subplots(figsize=(12, 6))
colors = sns.color_palette("colorblind", len(NUMERIC_COLS) + 1) + \
         [(.8,.8,.8)] * n_noise  # Grey for noise features
for j, col_name in enumerate(X_noisy.columns):
    is_noise = "noise" in col_name
    ax.plot(np.log10(alphas), coef_paths[:, j],
            color=colors[min(j, len(colors)-1)],
            alpha=0.4 if is_noise else 1.0,
            linewidth=0.8 if is_noise else 2.0,
            label=col_name if not is_noise else None)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel("log₁₀(α) — regularization strength →", fontsize=11)
ax.set_ylabel("Coefficient value", fontsize=11)
ax.set_title("Lasso Regularization Path\n"
             "As α increases, coefficients shrink to zero — noise features (grey) shrink first",
             fontsize=12)
ax.legend(fontsize=8, loc="upper right")
ax.invert_xaxis()  # Large α (strong regularization) on right
plt.tight_layout()
plt.savefig("outputs/lasso_regularization_path.png", dpi=150, bbox_inches="tight")
plt.show()
```

The regularization path reveals Lasso's feature selection property: as α increases (stronger regularization), coefficients shrink toward zero — but Lasso zeros out coefficients entirely rather than just shrinking them, automatically performing feature selection. The true signal features (frequency, tenure_days, n_products) survive longer than the noise features.

#### Efficient Tuning with `RidgeCV` and `LassoCV`

```python
# RidgeCV and LassoCV tune α internally — no GridSearchCV needed
ridge_cv = Pipeline([
    ("scaler", StandardScaler()),
    ("model",  RidgeCV(alphas=np.logspace(-2, 4, 50), cv=5)),
])
ridge_cv.fit(X_noisy_tr, y_tr)
print(f"RidgeCV best α: {ridge_cv.named_steps['model'].alpha_:.4f}")
print(f"RidgeCV test R²: {ridge_cv.score(X_noisy_te, y_te):.4f}")

lasso_cv = Pipeline([
    ("scaler", StandardScaler()),
    ("model",  LassoCV(alphas=np.logspace(-1, 4, 50), cv=5, max_iter=5000)),
])
lasso_cv.fit(X_noisy_tr, y_tr)
print(f"\nLassoCV best α: {lasso_cv.named_steps['model'].alpha_:.4f}")
print(f"LassoCV test R²: {lasso_cv.score(X_noisy_te, y_te):.4f}")
print(f"LassoCV non-zero coefs: "
      f"{np.sum(np.abs(lasso_cv.named_steps['model'].coef_) > 1e-6)}")
```

---

### 31.3 Logistic Regression for Classification

The logistic regression model replaces the linear output with a sigmoid function that constrains predictions to [0, 1], making them interpretable as probabilities:

$$P(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w} \cdot \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w} \cdot \mathbf{x} + b)}}$$

```python
# Classification pipeline with ordinal encoding for tier
from sklearn.preprocessing import OrdinalEncoder

cls_preprocessor = ColumnTransformer([
    ("num",  Pipeline([("imp", SimpleImputer(strategy="median")),
                       ("sc",  StandardScaler())]), NUMERIC_COLS),
    ("ord",  OrdinalEncoder(categories=[["Bronze","Silver","Gold","Platinum"]],
                             handle_unknown="use_encoded_value", unknown_value=-1),
             ["tier"]),
    ("bool", "passthrough", BOOL_COLS),
], verbose_feature_names_out=False)

lr_clf = Pipeline([
    ("preprocessor", cls_preprocessor),
    ("model", LogisticRegression(C=1.0, max_iter=1000,
                                  class_weight="balanced", random_state=42)),
])
lr_clf.fit(X_tr_c, y_tr_c)

# Coefficients interpreted as log-odds ratios
feature_names_cls = lr_clf.named_steps["preprocessor"].get_feature_names_out()
coefs_lr = lr_clf.named_steps["model"].coef_[0]

lr_coef_df = pd.DataFrame({
    "feature":      feature_names_cls,
    "log_odds":     coefs_lr,
    "odds_ratio":   np.exp(coefs_lr),
}).sort_values("log_odds", ascending=False)

print("Logistic Regression — Log-Odds Coefficients:\n")
print(f"{'Feature':<22} {'Log-odds':>10} {'Odds Ratio':>12} {'Direction'}")
print("─" * 65)
for _, row in lr_coef_df.iterrows():
    direction = ("↑ increases" if row["log_odds"] > 0 else "↓ decreases") + " P(churn)"
    print(f"  {row['feature']:<20} {row['log_odds']:>10.4f} {row['odds_ratio']:>12.4f}  {direction}")
```

**Interpreting logistic regression coefficients:** Each coefficient is a log-odds ratio. `exp(coef)` is the multiplicative change in the odds of churn for a one-unit increase in the feature. An odds ratio of 1.5 means the odds of churn are 50% higher for each unit increase.

---

### 31.4 Non-Linear Feature Engineering

Linear models can capture non-linear patterns by adding transformed features before fitting:

```python
# Polynomial features inside the pipeline
poly_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("poly",    PolynomialFeatures(degree=2, include_bias=False)),
    ("scaler",  StandardScaler()),
    ("model",   Ridge(alpha=1.0)),
])

cv_reg = KFold(5, shuffle=True, random_state=42)

base_scores = cross_val_score(reg_pipeline, X_tr, y_tr, cv=cv_reg,
                               scoring="r2", n_jobs=-1)
poly_scores = cross_val_score(poly_pipeline, X_tr, y_tr, cv=cv_reg,
                               scoring="r2", n_jobs=-1)

print("Polynomial Feature Engineering Impact:\n")
print(f"  Linear features ({X_reg.shape[1]}):   "
      f"R² = {base_scores.mean():.4f} ± {base_scores.std():.4f}")

n_poly_features = PolynomialFeatures(degree=2, include_bias=False).fit_transform(X_tr).shape[1]
print(f"  Polynomial features ({n_poly_features}): "
      f"R² = {poly_scores.mean():.4f} ± {poly_scores.std():.4f}")
print(f"\n  Note: Ridge regularization is essential with polynomial features —")
print(f"  adding {n_poly_features - X_reg.shape[1]} new features greatly increases overfitting risk.")
```

---

### Chapter Summary

Linear models are interpretable, fast, and a reliable starting point for every new prediction problem. `LinearRegression` is OLS; `Ridge` and `Lasso` add regularization that directly controls the bias-variance tradeoff; `LogisticRegression` models binary classification probability with a sigmoid function. Polynomial features extend linear models to non-linear relationships while keeping the linear framework intact. Standardized coefficients serve as the first feature importance tool — coefficient magnitude directly indicates a feature's predictive contribution after scaling.

---

## Chapter 32: Decision Tree Models

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain how decision trees make predictions through hierarchical binary splits
2. Interpret Gini impurity and information gain as split criteria
3. Fit `DecisionTreeClassifier` and `DecisionTreeRegressor` and visualize their structure
4. Use `validation_curve` to select `max_depth` and avoid overfitting
5. Explain the instability problem that motivates ensemble methods

---

### Introduction

Decision trees make predictions by partitioning the feature space into rectangular regions through a series of binary questions: "Is frequency > 12?" "Is recency_days < 45?" Each split divides the data to maximize homogeneity (in classification: purity of class labels; in regression: reduction in variance). The result is a tree structure that is genuinely interpretable — a human can follow the path from root to leaf and understand exactly why a prediction was made.

The core problem with single decision trees is **high variance**: small changes in the training data produce entirely different tree structures. This instability is not corrected by more data or better features — it is an inherent property of the greedy recursive splitting algorithm. Chapter 33 addresses it with ensemble methods.

---

### 32.1 How Decision Trees Work

```python
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree, export_text
from sklearn.model_selection import validation_curve
import matplotlib.pyplot as plt
import numpy as np

# Fit a deliberately shallow tree for interpretability
dt_shallow = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_shallow.fit(X_tr_c[NUMERIC_COLS + BOOL_COLS], y_tr_c)

# Text representation
print("Shallow Decision Tree (max_depth=3):\n")
print(export_text(dt_shallow, feature_names=list(NUMERIC_COLS + BOOL_COLS)))

# Visual representation
fig, ax = plt.subplots(figsize=(20, 8))
plot_tree(
    dt_shallow,
    feature_names    = list(NUMERIC_COLS + BOOL_COLS),
    class_names      = ["Not Churned", "Churned"],
    filled           = True,
    rounded          = True,
    fontsize         = 9,
    ax               = ax,
    impurity         = True,
    proportion       = False,
)
ax.set_title("Decision Tree (max_depth=3) — Churn Classification", fontsize=13)
plt.tight_layout()
plt.savefig("outputs/decision_tree_visualization.png", dpi=120, bbox_inches="tight")
plt.show()
```

#### Reading a Decision Tree Node

Each node shows:
- **The split condition** (e.g., `recency_days ≤ 45.5`)
- **Gini impurity** — 0 = pure (all one class), 0.5 = maximally mixed
- **Samples** — number of training examples reaching this node
- **Value** — [n_class_0, n_class_1] in each class
- **Class** — majority class at this node (the prediction if this were a leaf)

---

### 32.2 `DecisionTreeClassifier` and Overfitting

```python
# Without depth constraint: severe overfitting
dt_full  = DecisionTreeClassifier(max_depth=None, random_state=42)
dt_full.fit(X_tr_c[NUMERIC_COLS + BOOL_COLS], y_tr_c)

from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

dt_pipe_full = Pipeline([
    ("imp",   SimpleImputer(strategy="median")),
    ("model", DecisionTreeClassifier(max_depth=None, random_state=42))
])

cv_full = cross_val_score(dt_pipe_full, X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c,
                           cv=StratifiedKFold(5, shuffle=True, random_state=42),
                           scoring="roc_auc", return_train_score=False, n_jobs=-1)

# Training AUC
dt_pipe_full.fit(X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c)
train_auc = roc_auc_score(y_tr_c, dt_pipe_full.predict_proba(X_tr_c[NUMERIC_COLS+BOOL_COLS])[:,1])

print(f"Unpruned Decision Tree:")
print(f"  Tree depth:    {dt_full.get_depth()} levels")
print(f"  Leaf nodes:    {dt_full.get_n_leaves()}")
print(f"  Training AUC:  {train_auc:.4f}  (memorized every training example)")
print(f"  CV AUC:        {cv_full.mean():.4f} ± {cv_full.std():.4f}  (poor generalization)")
print(f"  Gap:           {train_auc - cv_full.mean():+.4f}")
```

#### Validation Curve for `max_depth`

```python
dt_pipe = Pipeline([
    ("imp",   SimpleImputer(strategy="median")),
    ("model", DecisionTreeClassifier(random_state=42))
])

depth_range = range(1, 16)
train_sc, val_sc = validation_curve(
    dt_pipe,
    X_tr_c[NUMERIC_COLS + BOOL_COLS], y_tr_c,
    param_name  = "model__max_depth",
    param_range = depth_range,
    cv          = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring     = "roc_auc",
    n_jobs      = -1,
)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(list(depth_range), train_sc.mean(axis=1), "o-",
        color="steelblue", linewidth=2, markersize=7, label="Training AUC")
ax.plot(list(depth_range), val_sc.mean(axis=1), "s-",
        color="tomato", linewidth=2, markersize=7, label="CV AUC")
ax.fill_between(list(depth_range),
                val_sc.mean(axis=1)-val_sc.std(axis=1),
                val_sc.mean(axis=1)+val_sc.std(axis=1),
                alpha=0.15, color="tomato")

best_depth = list(depth_range)[np.argmax(val_sc.mean(axis=1))]
ax.axvline(best_depth, color="mediumseagreen", linestyle="--", linewidth=2,
           label=f"Optimal depth = {best_depth}")
ax.set_xlabel("max_depth", fontsize=11)
ax.set_ylabel("AUC-ROC", fontsize=11)
ax.set_title("Decision Tree Validation Curve\nUnpruned tree: training AUC→1.0, CV AUC→0.65",
             fontsize=12)
ax.legend()
plt.tight_layout()
plt.savefig("outputs/dt_validation_curve.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"Optimal max_depth: {best_depth}")
```

---

### 32.3 Advantages and Limitations of Single Trees

```python
# The instability problem: two slightly different training sets → very different trees
idx_a = rng.choice(len(X_tr_c), size=int(len(X_tr_c)*0.95), replace=False)
idx_b = rng.choice(len(X_tr_c), size=int(len(X_tr_c)*0.95), replace=False)

X_tr_c_arr = X_tr_c[NUMERIC_COLS + BOOL_COLS].values
y_tr_c_arr = y_tr_c.values

tree_a = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
tree_b = DecisionTreeClassifier(max_depth=best_depth, random_state=42)

tree_a.fit(X_tr_c_arr[idx_a], y_tr_c_arr[idx_a])
tree_b.fit(X_tr_c_arr[idx_b], y_tr_c_arr[idx_b])

# Compare predictions on the full training set
preds_a = tree_a.predict(X_tr_c_arr)
preds_b = tree_b.predict(X_tr_c_arr)

disagreement = (preds_a != preds_b).mean()
print(f"Decision Tree Instability Demonstration:")
print(f"  Two trees trained on 95% of data each (5% different)")
print(f"  Prediction disagreement on full dataset: {disagreement:.1%}")
print(f"\n  This is the variance problem that ensemble methods solve.")
print(f"  Random Forest: average 100+ such trees to cancel out individual noise.")
print(f"  Gradient Boosting: build trees sequentially, each fixing the previous one's errors.")
```

**Summary of single tree tradeoffs:**

| Property | Single Decision Tree |
|---|---|
| Interpretability | ★★★★★ (can print and explain every rule) |
| Training speed | ★★★★★ (very fast) |
| Requires scaling | ✗ (splits are scale-invariant) |
| Handles mixed types | Partial (after encoding) |
| Overfitting risk | Very high (unstable) |
| Production use | Rare — use ensemble instead |

---

## Chapter 33: Ensemble Methods

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain bagging and boosting and how they address the variance and bias problems of single trees
2. Fit and tune `RandomForestClassifier` with key hyperparameters
3. Use out-of-bag score as a free internal validation estimate
4. Fit and tune `HistGradientBoostingClassifier` with early stopping
5. Compare Random Forest and Gradient Boosting on the churn dataset
6. Explain when to use each and when to reach for XGBoost/LightGBM

---

### Introduction

Chapter 32 showed that a single decision tree has high variance — it memorizes training noise and generalizes poorly. Ensemble methods fix this by combining many trees whose individual errors cancel:

**Bagging (Bootstrap Aggregating):** Train many trees on bootstrap samples of the data, each seeing a random 63% of training rows. Average (regression) or vote (classification) to get the final prediction. Error cancellation requires that the trees make different mistakes — achieved by the different bootstrap samples and feature randomization.

**Boosting:** Train trees sequentially. Each new tree focuses on examples the current ensemble gets wrong. The ensemble improves iteratively by targeting its own residual errors. Boosting reduces bias; bagging reduces variance.

---

### 33.1 Random Forest

```python
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                               HistGradientBoostingClassifier,
                               HistGradientBoostingRegressor)
from sklearn.model_selection import GridSearchCV

# ── Baseline Random Forest ────────────────────────────────────────
rf_pipe = Pipeline([
    ("imp",   SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators  = 200,
        max_features  = "sqrt",       # Each split considers √n_features
        class_weight  = "balanced",
        random_state  = 42,
        n_jobs        = -1,
        oob_score     = True,         # Out-of-bag validation
    ))
])
rf_pipe.fit(X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c)

rf_model  = rf_pipe.named_steps["model"]
print("Random Forest (200 trees):")
print(f"  OOB accuracy:  {rf_model.oob_score_:.4f}  (free internal validation)")

cv_rf = cross_val_score(rf_pipe, X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42),
                         scoring="roc_auc", n_jobs=-1)
print(f"  CV AUC:        {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")
print(f"  Test AUC:      {roc_auc_score(y_te_c, rf_pipe.predict_proba(X_te_c[NUMERIC_COLS+BOOL_COLS])[:,1]):.4f}")
```

#### Feature Importance from Random Forest

```python
importances = pd.Series(
    rf_model.feature_importances_,
    index=NUMERIC_COLS + BOOL_COLS
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
colors = ["tomato" if imp > importances.quantile(0.75) else "steelblue"
          for imp in importances]
importances.plot(kind="barh", ax=ax, color=colors, alpha=0.85)
ax.set_xlabel("Mean Decrease in Gini Impurity", fontsize=11)
ax.set_title("Random Forest Feature Importance\n(Red = top quartile)", fontsize=12)
ax.axvline(importances.mean(), color="grey", linestyle="--",
           linewidth=1.5, label="Mean importance")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/rf_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nCaution: impurity-based importance is biased toward high-cardinality features.")
print("Use permutation importance (Chapter 35) for a more reliable estimate.")
```

#### Effect of `n_estimators`

```python
# How many trees are needed?
n_trees_range = [10, 25, 50, 100, 200, 300, 400]
cv_means_trees = []

for n in n_trees_range:
    pipe_n = Pipeline([
        ("imp",   SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(n_estimators=n, max_features="sqrt",
                                          class_weight="balanced", random_state=42, n_jobs=-1))
    ])
    scores = cross_val_score(pipe_n, X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c,
                              cv=StratifiedKFold(3, shuffle=True, random_state=42),
                              scoring="roc_auc", n_jobs=-1)
    cv_means_trees.append(scores.mean())

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(n_trees_range, cv_means_trees, "o-", color="steelblue", linewidth=2, markersize=8)
ax.set_xlabel("Number of Trees (n_estimators)")
ax.set_ylabel("CV AUC (3-fold)")
ax.set_title("Random Forest: Performance Stabilizes Around 100–200 Trees\n"
             "More trees = diminishing returns + higher compute cost")
plt.tight_layout()
plt.savefig("outputs/rf_n_estimators.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"\nPerformance converges near {n_trees_range[np.argmax(cv_means_trees)]} trees")
print(f"Beyond that, each additional tree provides diminishing returns.")
```

---

### 33.2 Gradient Boosting with HistGradientBoosting

`HistGradientBoostingClassifier` is scikit-learn's fastest gradient boosting implementation. It uses histogram-based binning of features (like LightGBM), natively handles missing values, and supports early stopping:

```python
# HistGradientBoosting with early stopping
hgb_pipe = Pipeline([
    ("model", HistGradientBoostingClassifier(
        max_iter          = 500,
        learning_rate     = 0.05,
        max_depth         = 5,
        min_samples_leaf  = 20,
        l2_regularization = 0.1,
        class_weight      = "balanced",
        early_stopping    = True,       # Stop when validation score plateaus
        validation_fraction = 0.1,
        n_iter_no_change  = 20,
        random_state      = 42,
    ))
])
# Note: HistGradientBoosting handles missing values natively — no imputer needed

hgb_pipe.fit(X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c)
hgb_model = hgb_pipe.named_steps["model"]

print(f"HistGradientBoosting with early stopping:")
print(f"  Iterations used: {hgb_model.n_iter_} (out of max 500)")
print(f"  (Early stopping prevented overfitting)")

cv_hgb = cross_val_score(hgb_pipe, X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c,
                          cv=StratifiedKFold(5, shuffle=True, random_state=42),
                          scoring="roc_auc", n_jobs=-1)
test_auc_hgb = roc_auc_score(y_te_c,
    hgb_pipe.predict_proba(X_te_c[NUMERIC_COLS+BOOL_COLS])[:,1])

print(f"  CV AUC:   {cv_hgb.mean():.4f} ± {cv_hgb.std():.4f}")
print(f"  Test AUC: {test_auc_hgb:.4f}")
```

---

### 33.3 Comparing Ensemble Methods

```python
# Full model comparison
from sklearn.dummy import DummyClassifier

all_models = {
    "Null (most frequent)":       DummyClassifier(strategy="most_frequent"),
    "Logistic Regression":        Pipeline([("imp", SimpleImputer(strategy="median")),
                                             ("sc",  StandardScaler()),
                                             ("m",   LogisticRegression(C=1.0, max_iter=1000,
                                                                          class_weight="balanced",
                                                                          random_state=42))]),
    "Decision Tree (depth=best)": Pipeline([("imp", SimpleImputer(strategy="median")),
                                              ("m",  DecisionTreeClassifier(
                                                         max_depth=best_depth, random_state=42))]),
    "Random Forest (200)":        rf_pipe,
    "HistGradientBoosting":       hgb_pipe,
}

print("Final Model Comparison — 5-Fold Stratified CV AUC:\n")
print(f"{'Model':<35} {'Mean':>8} {'Std':>8} {'Test AUC':>10}")
print("─" * 65)

comparison_results = []
for name, model in all_models.items():
    cv_sc = cross_val_score(
        model,
        X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c,
        cv      = StratifiedKFold(5, shuffle=True, random_state=42),
        scoring = "roc_auc",
        n_jobs  = -1,
    )
    model.fit(X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c)
    test_auc = roc_auc_score(y_te_c,
                              model.predict_proba(X_te_c[NUMERIC_COLS+BOOL_COLS])[:,1])
    comparison_results.append({"model": name, "cv_mean": cv_sc.mean(),
                                 "cv_std": cv_sc.std(), "test_auc": test_auc})
    print(f"  {name:<33} {cv_sc.mean():>8.4f} {cv_sc.std():>8.4f} {test_auc:>10.4f}")

comp_df = pd.DataFrame(comparison_results).sort_values("cv_mean", ascending=True)

fig, ax = plt.subplots(figsize=(10, 5))
colors = ["grey" if "Null" in m else
          "steelblue" if "Logistic" in m else
          "gold"    if "Tree" in m else
          "tomato"  if "Forest" in m else "navy"
          for m in comp_df["model"]]
bars = ax.barh(comp_df["model"], comp_df["cv_mean"],
               xerr=comp_df["cv_std"], color=colors, alpha=0.85, height=0.5,
               error_kw={"elinewidth":2, "ecolor":"black", "capsize":4})
for bar, (_, row) in zip(bars, comp_df.iterrows()):
    ax.text(row["cv_mean"]+0.003, bar.get_y()+bar.get_height()/2,
            f"{row['cv_mean']:.3f}±{row['cv_std']:.3f}", va="center", fontsize=9)
ax.set_xlabel("Cross-Validated AUC-ROC", fontsize=11)
ax.set_title("Model Family Comparison\nError bars = ±1 std across 5 folds", fontsize=12)
ax.set_xlim(0.4, 1.0)
ax.axvline(0.5, color="grey", linestyle=":", linewidth=1)
plt.tight_layout()
plt.savefig("outputs/ensemble_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### When to Use Each

```python
print("Practical Model Selection Guide:\n")
guidance = [
    ("Logistic Regression",   "First baseline for any classification problem. High interpretability needed. Regulatory constraints. Fast training. Linear decision boundaries sufficient."),
    ("Decision Tree",         "When explicit rules matter for stakeholder presentation. Single tree depth ≤ 5 for interpretability. As a building block, not production model."),
    ("Random Forest",         "Strong default for tabular data. Robust to hyperparameters. Parallelizable. Use when you need a solid model quickly without extensive tuning."),
    ("HistGradientBoosting",  "When maximum predictive accuracy matters. When you have time to tune (learning_rate, n_iter, max_depth). Handles missing values natively."),
    ("XGBoost / LightGBM",   "When HistGB is still not fast enough or accurate enough. Kaggle competitions. Large datasets. More tuning options."),
]
for model, when in guidance:
    print(f"  {model}:")
    print(f"    Use when: {when}\n")
```

---

## Chapter 34: Evaluating Model Performance

### Learning Objectives

By the end of this chapter, you will be able to:

1. Select and compute MAE, RMSE, MAPE, and R² for regression tasks
2. Build and interpret a confusion matrix and compute precision, recall, F1, and AUC
3. Explain why accuracy fails for imbalanced classes and what to use instead
4. Plot and interpret ROC curves and Precision-Recall curves
5. Select the operating threshold based on business cost of false positives vs. false negatives
6. Compare models statistically using paired t-tests on CV scores

---

### Introduction

By Chapter 33, you have multiple fitted models. By Chapter 29, you have cross-validation scores for each. This chapter provides the vocabulary and tools to interpret those numbers correctly — and to make the business case for the model you select.

Evaluation is not just technical; it is communicative. Reporting AUC 0.78 to a data scientist is appropriate. Reporting it to a marketing executive is not — they need to understand what that number means for the decisions they make with the model's output. This chapter gives you both the metrics and the business translations.

---

### 34.1 Regression Metrics

```python
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              mean_absolute_percentage_error)
import numpy as np

# Regression evaluation on monetary prediction
reg_pipeline.fit(X_tr, y_tr)
y_pred_reg = reg_pipeline.predict(X_te)

mae  = mean_absolute_error(y_te, y_pred_reg)
rmse = np.sqrt(mean_squared_error(y_te, y_pred_reg))
r2   = r2_score(y_te, y_pred_reg)
mape = mean_absolute_percentage_error(y_te, y_pred_reg) * 100

print("Regression Metrics — Monetary Value Prediction:\n")
metrics = [
    ("MAE",  f"${mae:,.2f}",
     f"Predictions are off by ${mae:,.0f} on average (in either direction)"),
    ("RMSE", f"${rmse:,.2f}",
     f"Predictions are off by ${rmse:,.0f} RMS — penalizes large errors more than MAE"),
    ("R²",   f"{r2:.4f}",
     f"{r2:.1%} of revenue variance is explained by the model"),
    ("MAPE", f"{mape:.1f}%",
     f"Predictions are off by {mape:.1f}% on average (relative to true value)"),
]
print(f"{'Metric':<8} {'Value':>12}   {'Business interpretation'}")
print("─" * 75)
for name, val, interp in metrics:
    print(f"  {name:<6} {val:>12}   {interp}")

# Prediction error visualization
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Predicted vs. actual
axes[0].scatter(y_te, y_pred_reg, alpha=0.5, s=30, color="steelblue", edgecolors="white")
lims = [min(y_te.min(), y_pred_reg.min()), max(y_te.max(), y_pred_reg.max())]
axes[0].plot(lims, lims, "r--", linewidth=2, label="Perfect prediction")
axes[0].set_xlabel("Actual monetary ($)")
axes[0].set_ylabel("Predicted monetary ($)")
axes[0].set_title(f"Predicted vs. Actual\nR² = {r2:.4f}, RMSE = ${rmse:,.0f}")
axes[0].legend()

# Residual distribution
residuals = y_te - y_pred_reg
axes[1].hist(residuals, bins=40, color="steelblue", alpha=0.75, edgecolor="white", density=True)
axes[1].axvline(0, color="tomato", linewidth=2)
from scipy import stats as scipy_stats
x_norm = np.linspace(residuals.min(), residuals.max(), 200)
axes[1].plot(x_norm, scipy_stats.norm.pdf(x_norm, residuals.mean(), residuals.std()),
             color="navy", linewidth=2, label="Normal fit")
axes[1].set_xlabel("Residual ($)")
axes[1].set_title(f"Residual Distribution\nMAE = ${mae:,.0f}")
axes[1].legend()

plt.suptitle("Regression Evaluation", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/regression_evaluation.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### Metric Selection Guide

```python
print("Regression metric selection:\n")
print(f"{'Metric':<8} {'Use when'}")
print("─" * 80)
guidance = [
    ("MAE",  "All errors are equally important; outliers should not dominate evaluation"),
    ("RMSE", "Large errors are disproportionately costly (e.g., revenue prediction)"),
    ("R²",   "Communicating 'explained variance' to statistical audiences; comparing models"),
    ("MAPE", "Relative accuracy matters; useful for forecasts across different scales"),
    ("None alone", "Always report at least two metrics; each reveals different failure modes"),
]
for name, when in guidance:
    print(f"  {name:<10} {when}")
```

---

### 34.2 Classification Metrics

```python
from sklearn.metrics import (confusion_matrix, classification_report,
                              accuracy_score, balanced_accuracy_score,
                              precision_score, recall_score, f1_score,
                              roc_auc_score, average_precision_score,
                              ConfusionMatrixDisplay, RocCurveDisplay,
                              PrecisionRecallDisplay)

# Use the best model from Chapter 33
best_clf = rf_pipe
best_clf.fit(X_tr_c[NUMERIC_COLS+BOOL_COLS], y_tr_c)
y_pred_cls   = best_clf.predict(X_te_c[NUMERIC_COLS+BOOL_COLS])
y_proba_cls  = best_clf.predict_proba(X_te_c[NUMERIC_COLS+BOOL_COLS])[:, 1]

# Core metrics
TP = ((y_te_c == 1) & (y_pred_cls == 1)).sum()
FP = ((y_te_c == 0) & (y_pred_cls == 1)).sum()
TN = ((y_te_c == 0) & (y_pred_cls == 0)).sum()
FN = ((y_te_c == 1) & (y_pred_cls == 0)).sum()

precision = TP / (TP + FP)
recall    = TP / (TP + FN)
f1        = 2 * precision * recall / (precision + recall)
accuracy  = (TP + TN) / len(y_te_c)
balanced  = balanced_accuracy_score(y_te_c, y_pred_cls)
auc       = roc_auc_score(y_te_c, y_proba_cls)
ap        = average_precision_score(y_te_c, y_proba_cls)

print("Classification Metrics — Churn Prediction:\n")
print(f"  Confusion matrix:  TP={TP}, FP={FP}, TN={TN}, FN={FN}")
print()
print(f"{'Metric':<25} {'Value':>8}   Business meaning")
print("─" * 80)
metrics_cls = [
    ("Accuracy",          accuracy,  "% of all predictions correct — misleading if imbalanced"),
    ("Balanced accuracy", balanced,  "Accuracy corrected for class imbalance"),
    ("Precision",         precision, f"Of {TP+FP} predicted churners, {TP} were real ({precision:.0%})"),
    ("Recall",            recall,    f"Of {TP+FN} true churners, {TP} were caught ({recall:.0%})"),
    ("F1 score",          f1,        "Harmonic mean of precision and recall"),
    ("AUC-ROC",           auc,       f"Model ranks {auc:.0%} of real churners above non-churners"),
    ("Avg Precision (AP)",ap,        "Summary of precision-recall curve area"),
]
for name, val, meaning in metrics_cls:
    print(f"  {name:<23}  {val:>8.4f}   {meaning}")
```

#### Confusion Matrix Visualization

```python
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_te_c, y_pred_cls,
    display_labels = ["Not Churned","Churned"],
    colorbar       = False,
    ax             = axes[0],
)
axes[0].set_title(f"Confusion Matrix\n(default threshold = 0.5)", fontsize=11)

# ROC Curve
RocCurveDisplay.from_estimator(best_clf, X_te_c[NUMERIC_COLS+BOOL_COLS], y_te_c,
                                 ax=axes[1], color="steelblue", linewidth=2)
axes[1].plot([0,1],[0,1],"k--",linewidth=1, label="Random (AUC=0.50)")
axes[1].set_title(f"ROC Curve  (AUC = {auc:.4f})", fontsize=11)
axes[1].legend(fontsize=9)

# Precision-Recall Curve
PrecisionRecallDisplay.from_estimator(best_clf, X_te_c[NUMERIC_COLS+BOOL_COLS], y_te_c,
                                        ax=axes[2], color="tomato", linewidth=2)
axes[2].axhline(y_te_c.mean(), color="k", linestyle="--", linewidth=1,
                label=f"Baseline (AP={y_te_c.mean():.2f})")
axes[2].set_title(f"Precision-Recall Curve  (AP = {ap:.4f})", fontsize=11)
axes[2].legend(fontsize=9)

plt.suptitle("Classification Evaluation Visualizations", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/classification_evaluation.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 34.3 Handling Imbalanced Classes

```python
# Demonstrate the accuracy paradox
churn_rate = y_te_c.mean()
print(f"Class imbalance: {churn_rate:.1%} churn rate\n")

# A model that always predicts "No Churn" — zero intelligence
always_no_churn = np.zeros(len(y_te_c))
accuracy_naive  = accuracy_score(y_te_c, always_no_churn)
recall_naive    = recall_score(y_te_c, always_no_churn, zero_division=0)
auc_naive       = roc_auc_score(y_te_c, always_no_churn)

print("Model that always predicts 'No Churn':")
print(f"  Accuracy:   {accuracy_naive:.1%}  ← looks good!")
print(f"  Recall:     {recall_naive:.1%}   ← catches 0% of churners")
print(f"  AUC-ROC:    {auc_naive:.2f}     ← same as random")
print()
print("Lesson: accuracy is misleading for imbalanced data.")
print("Always check recall, F1, or AUC alongside accuracy.")
```

#### Threshold Selection for Business Decisions

```python
from sklearn.metrics import precision_recall_curve

precisions, recalls, thresholds = precision_recall_curve(y_te_c, y_proba_cls)

# Business scenario: retention call costs $20, recovered churn worth $500
# Cost of FP (unnecessary call): $20
# Cost of FN (missed churner):   $500
# Optimal threshold maximizes expected value = 500*TP - 20*FP

expected_values = []
for thresh in thresholds:
    y_pred_t = (y_proba_cls >= thresh).astype(int)
    tp = ((y_te_c == 1) & (y_pred_t == 1)).sum()
    fp = ((y_te_c == 0) & (y_pred_t == 1)).sum()
    ev = 500 * tp - 20 * fp
    expected_values.append(ev)

best_thresh_idx = np.argmax(expected_values)
best_thresh     = thresholds[best_thresh_idx]
best_ev         = expected_values[best_thresh_idx]

print(f"Business-Optimal Threshold Selection:")
print(f"  Costs: FP = $20 (unnecessary call), FN = $500 (missed churner)")
print(f"  Optimal threshold: {best_thresh:.3f}")
print(f"  Max expected value: ${best_ev:,.0f}")
print(f"  vs. default threshold (0.5): ${expected_values[np.argmin(np.abs(thresholds-0.5)):]:,.0f}")

# Visualize threshold vs. expected value
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(thresholds, expected_values, color="steelblue", linewidth=2)
axes[0].axvline(best_thresh, color="tomato", linestyle="--", linewidth=2,
                label=f"Optimal: {best_thresh:.3f}")
axes[0].axvline(0.5, color="grey", linestyle=":", linewidth=1.5, label="Default: 0.5")
axes[0].set_xlabel("Classification Threshold")
axes[0].set_ylabel("Expected Business Value ($)")
axes[0].set_title("Threshold vs. Expected Business Value\n"
                   "FP=$20 cost, FN=$500 cost")
axes[0].legend()

axes[1].plot(thresholds, precisions[:-1], color="steelblue", linewidth=2, label="Precision")
axes[1].plot(thresholds, recalls[:-1],    color="tomato",    linewidth=2, label="Recall")
axes[1].axvline(best_thresh, color="navy", linestyle="--", linewidth=2,
                label=f"Business optimal: {best_thresh:.3f}")
axes[1].set_xlabel("Classification Threshold")
axes[1].set_ylabel("Score")
axes[1].set_title("Precision and Recall vs. Threshold")
axes[1].legend()

plt.suptitle("Threshold Selection for Business Decisions", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/threshold_selection.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 34.4 Communicating Metrics to Non-Technical Stakeholders

```python
print("Translating evaluation metrics for stakeholders:\n")
translations = [
    ("AUC = 0.82",
     "Our model correctly ranks 82% of churners above non-churners when comparing "
     "one churner and one non-churner at random. Random guessing would achieve 50%."),
    ("Precision = 0.71",
     "When our model flags a customer as 'at risk,' it is correct 71% of the time. "
     "For every 100 retention calls we make, 71 go to customers who would have churned."),
    ("Recall = 0.65",
     "Our model catches 65% of customers who will actually churn. "
     "Of every 100 churners, we identify 65 before they leave."),
    ("F1 = 0.68",
     "Our model balances catching churners (recall) with avoiding wasted calls (precision). "
     "An F1 of 0.68 means both are reasonably good — neither at the expense of the other."),
]
for metric, translation in translations:
    print(f"  {metric}:")
    print(f"    Stakeholder version: {translation}\n")
```

---

### Chapter Summary (Chapters 31–34)

**Chapter 31 — Linear Models:** The simplest and most interpretable model family. `LinearRegression` and `LogisticRegression` are the baseline for every new problem. Ridge (L2) and Lasso (L1) regularization control overfitting by penalizing large coefficients; Lasso additionally performs automatic feature selection. Polynomial features extend linear models to non-linear relationships within the Pipeline framework.

**Chapter 32 — Decision Trees:** Hierarchical binary splits partition the feature space into rectangular regions. Highly interpretable; no scaling required; handles mixed types. Severely limited by high variance — the instability that motivates ensembles. The validation curve for `max_depth` is the primary tuning diagnostic.

**Chapter 33 — Ensemble Methods:** Random Forest (bagging + feature randomization) averages hundreds of trees to dramatically reduce variance. `HistGradientBoostingClassifier` uses sequential boosting to reduce bias, with early stopping to prevent overfitting. Gradient boosting typically outperforms Random Forest on tabular data with careful tuning; Random Forest is more robust with minimal tuning. Both outperform single trees by a large margin.

**Chapter 34 — Evaluation Metrics:** Regression: MAE (robust), RMSE (large-error-sensitive), R² (variance explained), MAPE (relative). Classification: accuracy is misleading for imbalanced data; AUC-ROC is the primary ranking metric; precision and recall measure different business costs; the optimal threshold depends on the business cost of false positives vs. false negatives — not always 0.5.

---

### Key Terms (Chapters 31–34)

**Ridge regression (L2)** — Adds the sum of squared coefficients as a penalty. Shrinks all coefficients toward zero but never to exactly zero.

**Lasso regression (L1)** — Adds the sum of absolute coefficients as a penalty. Shrinks some coefficients to exactly zero, performing automatic feature selection.

**Regularization path** — A plot of coefficient values as the regularization strength varies. Shows which features survive and which are eliminated at each strength level.

**Gini impurity** — A measure of class impurity at a tree node: 0 = pure (one class), 0.5 = maximally mixed. Decision trees minimize Gini impurity when choosing splits.

**Bootstrap Aggregating (Bagging)** — Train many models on bootstrap samples of the data, combine by averaging or voting. Reduces variance without increasing bias.

**Out-of-bag (OOB) score** — The accuracy of a Random Forest on examples not included in each tree's bootstrap sample. A free estimate of generalization performance.

**Boosting** — Sequentially train models where each focuses on examples the current ensemble misclassifies. Reduces bias; can overfit if not regularized.

**HistGradientBoosting** — scikit-learn's fast gradient boosting implementation using histogram-based binning. Natively handles missing values; supports early stopping.

**Confusion matrix** — A 2×2 table showing TP, FP, TN, FN for a binary classifier. The foundation for all classification metrics.

**Precision** — TP / (TP + FP): of all positive predictions, what proportion are correct? Protects against wasted positive-class actions.

**Recall** — TP / (TP + FN): of all true positives, what proportion were found? Protects against missing true positive cases.

**F1 score** — Harmonic mean of precision and recall. Balanced summary metric for imbalanced classification.

**AUC-ROC** — Area under the Receiver Operating Characteristic curve. Probability that a randomly chosen positive is ranked above a randomly chosen negative. Scale-free; robust to class imbalance.

**Precision-Recall curve** — Plots precision vs. recall at every threshold. More informative than ROC for highly imbalanced problems.

**Operating threshold** — The probability cutoff above which a model predicts the positive class. Default is 0.5; the business-optimal threshold depends on the cost of FP vs. FN.

---

*Chapters 31–34 of 36 — Section 5: Predictive Modeling with Scikit-learn*
*Next: Chapter 35 — Feature Importance and Model Explainability*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-5)**</sub>

---


## Chapter 35: Feature Importance and Model Explainability

### Learning Objectives

By the end of this chapter, you will be able to:

1. Explain why model explainability matters for analysts beyond technical performance
2. Compute and visualize impurity-based feature importance and identify its cardinality bias
3. Compute permutation importance as a model-agnostic, bias-free alternative
4. Compare impurity-based and permutation importance and explain when they diverge
5. Install `shap` and use `TreeExplainer` to compute SHAP values for tree-based models
6. Produce a SHAP summary plot, dependence plot, and waterfall plot
7. Use SHAP waterfall plots to explain individual predictions in business-relevant language
8. Produce and interpret partial dependence plots and ICE curves

---

### Introduction

A model that achieves AUC 0.82 is useful. A model whose predictions you can explain is deployable.

The distinction matters in practice. A marketing team will not act on a retention list generated by a model they do not understand — not because they distrust the math, but because they cannot defend the decisions to their customers or their managers. A fraud analyst cannot file a report that says "the model flagged this transaction" without explaining what triggered the flag. A credit officer in the European Union is legally required to provide a reason for any adverse credit decision (GDPR Article 22).

Explainability serves three analytical purposes:

**Trust and adoption.** Models whose outputs align with domain knowledge — recency drives churn, tenure protects it — are believed and used. Models that assign high importance to features that "shouldn't matter" raise justified suspicion that something is wrong.

**Debugging.** When a model learns the wrong lesson from the data — overfitting to a data quality artifact, exploiting a spurious correlation introduced in preprocessing — feature importance analysis often reveals it. A model that assigns 40% importance to `customer_id` is using a leakage variable; you only know to look if you look.

**Communication.** SHAP waterfall plots translate complex ensemble model predictions into a language that product managers, executives, and customers can understand: "this customer is predicted to churn primarily because they haven't purchased in 87 days and their spending has dropped 60% compared to their 90-day average."

---

### 35.1 Why Explainability Matters for Analysts

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.preprocessing import PowerTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

# ── Working dataset ──────────────────────────────────────────────
n = 600

df = pd.DataFrame({
    "recency_days":    rng.integers(1, 365, n).astype(float),
    "frequency":       rng.integers(1, 50, n).astype(float),
    "monetary":        rng.lognormal(8.5, 0.7, n),
    "tenure_days":     rng.integers(30, 1825, n).astype(float),
    "rev_30d":         rng.lognormal(7.0, 0.8, n),
    "rev_90d":         rng.lognormal(7.8, 0.6, n),
    "n_products":      rng.integers(1, 8, n).astype(float),
    "pct_weekend":     rng.uniform(0, 0.5, n),
    "purchase_rate":   rng.lognormal(-1.5, 0.8, n),
    "region":          rng.choice(["East","West","North","South"], n),
    "tier":            rng.choice(["Bronze","Silver","Gold","Platinum"], n,
                                   p=[0.45,0.30,0.18,0.07]),
    "is_active":       rng.choice([0, 1], n, p=[0.25, 0.75]),
})

for col in ["rev_30d", "n_products", "pct_weekend"]:
    df.loc[rng.choice(n, int(n*0.05), replace=False), col] = np.nan

churn_logit = (
      0.005 * df["recency_days"]
    - 0.04  * df["frequency"]
    - 0.000001 * df["monetary"]
    + 0.8   * (df["tier"] == "Bronze").astype(float)
    - 0.5   * df["is_active"]
    + rng.normal(0, 0.8, n)
)
df["churned"] = (1/(1+np.exp(-churn_logit)) > 0.45).astype(int)

NUMERIC_COLS = ["recency_days","frequency","monetary","tenure_days",
                 "rev_30d","rev_90d","n_products","pct_weekend","purchase_rate"]
BOOL_COLS    = ["is_active"]
FEATURE_COLS = NUMERIC_COLS + BOOL_COLS

X = df[FEATURE_COLS]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Full preprocessing pipeline (numeric only for simplicity in this chapter)
pipe = Pipeline([
    ("imp",   SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("model", RandomForestClassifier(n_estimators=200, max_features="sqrt",
                                      class_weight="balanced",
                                      random_state=42, n_jobs=-1)),
])
pipe.fit(X_train, y_train)

print(f"Model fitted: {pipe.named_steps['model'].__class__.__name__}")
print(f"Training AUC: {roc_auc_score(y_train, pipe.predict_proba(X_train)[:,1]):.4f}")
print(f"Test AUC:     {roc_auc_score(y_test,  pipe.predict_proba(X_test)[:,1]):.4f}")
```

---

### 35.2 Impurity-Based Feature Importance

Tree-based models compute feature importance as the total **mean decrease in impurity** (Gini or MSE) attributed to each feature across all splits in all trees:

```python
# Access impurity-based importance
rf_model     = pipe.named_steps["model"]
feature_names = FEATURE_COLS

impurity_importance = pd.Series(
    rf_model.feature_importances_,
    index=feature_names
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))
colors = ["tomato" if v > impurity_importance.quantile(0.75) else "steelblue"
          for v in impurity_importance]
impurity_importance.plot(kind="barh", ax=ax, color=colors, alpha=0.85)
ax.axvline(impurity_importance.mean(), color="grey", linestyle="--", linewidth=1.5,
           label="Mean")
ax.set_xlabel("Mean Decrease in Gini Impurity", fontsize=11)
ax.set_title("Impurity-Based Feature Importance\n"
             "Red = top quartile | Caution: biased toward high-cardinality features",
             fontsize=11)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig("outputs/impurity_importance.png", dpi=150, bbox_inches="tight")
plt.show()

print("Top 5 features by impurity importance:")
for feat, imp in impurity_importance.sort_values(ascending=False).head(5).items():
    print(f"  {feat:<20} {imp:.4f}")
```

#### The Cardinality Bias Problem

```python
# Demonstrate: add a random high-cardinality noise feature
X_with_noise = X.copy()
X_with_noise["random_id"] = rng.integers(0, 1000, n)  # 1000 unique values, pure noise!

Xn_tr, Xn_te, yn_tr, yn_te = train_test_split(
    X_with_noise, y, test_size=0.20, random_state=42, stratify=y
)

pipe_noise = Pipeline([
    ("imp",   SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
])
pipe_noise.fit(Xn_tr, yn_tr)

noise_importances = pd.Series(
    pipe_noise.named_steps["model"].feature_importances_,
    index=list(FEATURE_COLS) + ["random_id"]
).sort_values(ascending=False)

print("Impurity importance WITH a random ID column added:\n")
print(noise_importances.head(8).round(4).to_string())
print(f"\n'random_id' importance: {noise_importances['random_id']:.4f}")
print(f"This noise feature ranks #{list(noise_importances.index).index('random_id')+1} "
      f"out of {len(noise_importances)} features!")
print(f"\nReason: high-cardinality features create many possible splits,")
print(f"each reducing impurity by a small amount — but the total adds up artificially.")
print(f"Solution: use permutation importance instead (section 35.3).")
```

---

### 35.3 Permutation Importance

Permutation importance is model-agnostic: shuffle one feature's values at random, measure the drop in model performance, repeat for each feature. Features that matter produce a large drop when shuffled; noise features produce no change.

```python
from sklearn.inspection import permutation_importance

# Compute permutation importance on the TEST SET
# (test = what the model learned to generalize; train = what it memorized)
perm_result = permutation_importance(
    pipe,
    X_test, y_test,
    scoring   = "roc_auc",
    n_repeats = 30,          # Shuffle 30 times per feature → more stable
    random_state = 42,
    n_jobs    = -1,
)

perm_importance = pd.DataFrame({
    "feature":      feature_names,
    "importance":   perm_result.importances_mean,
    "std":          perm_result.importances_std,
}).sort_values("importance", ascending=True)

# Also compute on TRAINING set for comparison
perm_train = permutation_importance(
    pipe, X_train, y_train,
    scoring="roc_auc", n_repeats=15, random_state=42, n_jobs=-1
)
perm_importance["importance_train"] = perm_train.importances_mean

# Side-by-side comparison
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for ax, (col, title) in zip(axes, [("importance", "Test Set (generalization)"),
                                     ("importance_train", "Training Set (memorization)")]):
    sorted_df = perm_importance.sort_values(col, ascending=True)
    colors = ["tomato" if v > sorted_df[col].quantile(0.75) else
              ("grey" if v < 0 else "steelblue")
              for v in sorted_df[col]]
    ax.barh(sorted_df["feature"], sorted_df[col],
            xerr=sorted_df["std"] if col=="importance" else None,
            color=colors, alpha=0.85, height=0.6,
            error_kw={"elinewidth":1.5, "ecolor":"black"})
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Mean Decrease in AUC when Feature is Shuffled", fontsize=10)
    ax.set_title(f"Permutation Importance — {title}\n"
                 f"Negative values: shuffling actually improved AUC (noise feature)",
                 fontsize=10)

plt.suptitle("Permutation Importance: Test Set vs. Training Set", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/permutation_importance.png", dpi=150, bbox_inches="tight")
plt.show()

print("Permutation importance — top 5 features (test set):")
for _, row in perm_importance.sort_values("importance", ascending=False).head(5).iterrows():
    print(f"  {row['feature']:<20} {row['importance']:>8.4f} ± {row['std']:.4f}")
```

#### When Impurity and Permutation Diverge

```python
# Compare the two importance rankings
comp_df = pd.DataFrame({
    "feature":    feature_names,
    "impurity":   rf_model.feature_importances_,
    "permutation":perm_result.importances_mean,
})

comp_df["impurity_rank"]    = comp_df["impurity"].rank(ascending=False).astype(int)
comp_df["permutation_rank"] = comp_df["permutation"].rank(ascending=False).astype(int)
comp_df["rank_change"]      = comp_df["impurity_rank"] - comp_df["permutation_rank"]

print("Ranking comparison: impurity vs. permutation importance:\n")
print(f"{'Feature':<22} {'Impurity rank':>14} {'Permutation rank':>17} {'Change':>8}")
print("─" * 65)
for _, row in comp_df.sort_values("permutation_rank").iterrows():
    change = f"{row['rank_change']:+.0f}" if row["rank_change"] != 0 else "—"
    print(f"  {row['feature']:<20} {int(row['impurity_rank']):>14} "
          f"{int(row['permutation_rank']):>17} {change:>8}")

print("\nLarge rank differences often indicate:")
print("  + Impurity rank higher than permutation: correlated features; high cardinality")
print("  + Permutation rank higher than impurity: feature important for generalization")
print("    but used rarely in individual splits")
```

**When to use each:**

| Method | Use when |
|---|---|
| Impurity-based | Quick exploration, low cardinality features, training-set relevance |
| Permutation (test) | Production model, any cardinality, correlated features, generalization |
| Permutation (train) | Understanding what the model memorized (compare to test to spot overfitting) |

---

### 35.4 SHAP Values

SHAP (SHapley Additive exPlanations) provides the gold standard for feature attribution: a mathematically principled way to assign each feature a contribution to each individual prediction. Unlike importance measures that give a single number per feature, SHAP gives a value per feature per prediction — enabling both global understanding (across all predictions) and local explanation (for one specific prediction).

#### The SHAP Concept

SHAP values come from cooperative game theory. Imagine each feature is a "player" in a game where the reward is the model's prediction. The SHAP value for feature i in prediction j is the average marginal contribution of feature i across all possible orderings in which features can be "added" to the prediction.

This produces an attribution that satisfies three intuitively desirable properties:
- **Efficiency:** SHAP values sum to the difference between the prediction and the expected prediction (the baseline)
- **Symmetry:** equal contributions lead to equal SHAP values
- **Null player:** features that don't affect the prediction get SHAP value 0

```python
# Install: pip install shap
try:
    import shap

    # TreeExplainer is fast and exact for tree-based models
    # We need the model without the preprocessing pipeline for SHAP
    # First: get the preprocessed data
    imp_step   = pipe.named_steps["imp"]
    scale_step = pipe.named_steps["scale"]
    rf_step    = pipe.named_steps["model"]

    X_train_proc = scale_step.transform(imp_step.transform(X_train))
    X_test_proc  = scale_step.transform(imp_step.transform(X_test))

    # Create the explainer
    explainer    = shap.TreeExplainer(rf_step)
    shap_values  = explainer.shap_values(X_test_proc)

    # For binary classification, shap_values is a list: [class 0, class 1]
    # We want class 1 (churn) SHAP values
    if isinstance(shap_values, list):
        sv_churn = shap_values[1]   # Class 1 (churn) SHAP values
    else:
        sv_churn = shap_values

    print(f"SHAP values computed: {sv_churn.shape}  "
          f"({sv_churn.shape[0]} samples × {sv_churn.shape[1]} features)")
    print(f"Expected value (base rate): {explainer.expected_value[1]:.4f}")

    SHAP_AVAILABLE = True

except ImportError:
    print("SHAP not installed. Install with: pip install shap")
    print("The code below demonstrates the API for when shap is available.")
    SHAP_AVAILABLE = False
```

#### SHAP Summary Plot: Global Importance

The summary plot combines feature importance (x-axis = mean |SHAP|) with the direction and distribution of each feature's effect:

```python
if SHAP_AVAILABLE:
    # Summary plot: global view of all features across all predictions
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        sv_churn,
        X_test_proc,
        feature_names = feature_names,
        plot_type     = "dot",     # Beeswarm — shows distribution, not just mean
        show          = False,
        max_display   = 11,
    )
    plt.title("SHAP Summary Plot — Churn Model\n"
              "Each dot = one prediction | X position = SHAP value | "
              "Color = feature value (red=high, blue=low)",
              fontsize=11)
    plt.tight_layout()
    plt.savefig("outputs/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.show()
else:
    print("SHAP Summary Plot (requires: pip install shap)\n")
    print("Reading a SHAP summary plot:")
    print("  - Y-axis: features sorted by mean |SHAP value| (most important at top)")
    print("  - X-axis: SHAP value — positive pushes prediction toward churn, negative away")
    print("  - Color: feature value — red=high feature value, blue=low")
    print("  - Dot position: each dot is one prediction")
    print()
    print("Example interpretation of recency_days:")
    print("  High recency (red dots) → positive SHAP → increases P(churn)")
    print("  Low recency (blue dots) → negative SHAP → decreases P(churn)")
    print("  This matches domain knowledge: customers who haven't purchased")
    print("  recently are more likely to churn.")
```

**Reading the summary plot:**
- **Y-axis:** features ranked by mean |SHAP value| — most important at the top
- **X-axis:** the SHAP value — positive values push the prediction toward churn, negative values push away from churn
- **Color:** the feature value — red = high feature value, blue = low
- **Pattern to look for:** if red dots (high values) cluster on the positive side and blue dots (low values) cluster on the negative side, the feature has a positive effect (higher = more likely to churn)

#### SHAP Dependence Plot

A dependence plot shows how one feature's SHAP values change across its range, optionally colored by a second feature to reveal interactions:

```python
if SHAP_AVAILABLE:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # recency_days: expected positive effect (more days since last purchase → more churn)
    recency_idx = feature_names.index("recency_days")
    freq_idx    = feature_names.index("frequency")

    axes[0].scatter(
        X_test_proc[:, recency_idx],
        sv_churn[:, recency_idx],
        c     = X_test_proc[:, freq_idx],
        cmap  = "RdYlGn_r",
        alpha = 0.6, s = 30
    )
    sm0 = plt.cm.ScalarMappable(cmap="RdYlGn_r")
    sm0.set_array(X_test_proc[:, freq_idx])
    plt.colorbar(sm0, ax=axes[0], label="frequency (scaled)")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("recency_days (scaled)")
    axes[0].set_ylabel("SHAP value for recency_days")
    axes[0].set_title("Dependence Plot: recency_days\n"
                      "Color = frequency | Interaction: low-frequency + high-recency = highest churn risk")

    # frequency: expected negative effect (more purchases → less likely to churn)
    monetary_idx = feature_names.index("monetary")
    axes[1].scatter(
        X_test_proc[:, freq_idx],
        sv_churn[:, freq_idx],
        c     = X_test_proc[:, monetary_idx],
        cmap  = "RdYlGn",
        alpha = 0.6, s = 30
    )
    sm1 = plt.cm.ScalarMappable(cmap="RdYlGn")
    sm1.set_array(X_test_proc[:, monetary_idx])
    plt.colorbar(sm1, ax=axes[1], label="monetary (scaled)")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("frequency (scaled)")
    axes[1].set_ylabel("SHAP value for frequency")
    axes[1].set_title("Dependence Plot: frequency\n"
                      "Color = monetary | High-frequency + high-spend customers have lowest churn risk")

    plt.suptitle("SHAP Dependence Plots — Feature Effect Across Its Range", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig("outputs/shap_dependence.png", dpi=150, bbox_inches="tight")
    plt.show()
```

#### SHAP Waterfall Plot: Explaining One Prediction

The waterfall plot is the most important tool for individual prediction explanation — the chart that answers "why did the model predict churn for this specific customer?"

```python
if SHAP_AVAILABLE:
    # Select three illustrative customers from the test set
    y_proba_test = pipe.predict_proba(X_test)[:, 1]
    y_pred_test  = pipe.predict(X_test)

    # Customer 1: correctly predicted churner (high probability, actually churned)
    correct_churner_idx = np.where(
        (y_proba_test > 0.75) & (y_test.values == 1)
    )[0][0]

    # Customer 2: missed churner (low probability, but actually churned = false negative)
    missed_churner_idx = np.where(
        (y_proba_test < 0.35) & (y_test.values == 1)
    )[0][0]

    # Customer 3: false positive (high probability, but did not actually churn)
    false_positive_idx = np.where(
        (y_proba_test > 0.70) & (y_test.values == 0)
    )[0][0]

    customer_cases = [
        (correct_churner_idx, "Correctly Identified Churner\n(High P(churn), Actually Churned)"),
        (missed_churner_idx,  "Missed Churner — False Negative\n(Low P(churn), Actually Churned)"),
        (false_positive_idx,  "False Positive\n(High P(churn), Did NOT Churn)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19, 7))

    for ax, (idx, title) in zip(axes, customer_cases):
        # SHAP waterfall for this customer
        shap_exp = shap.Explanation(
            values         = sv_churn[idx],
            base_values    = explainer.expected_value[1],
            data           = X_test_proc[idx],
            feature_names  = feature_names,
        )
        shap.plots.waterfall(shap_exp, max_display=8, show=False)
        current_fig = plt.gcf()
        current_ax  = plt.gca()
        current_ax.set_title(
            f"{title}\nP(churn) = {y_proba_test[idx]:.3f} | "
            f"Actual = {'Churned' if y_test.values[idx]==1 else 'No Churn'}",
            fontsize=10
        )
        plt.tight_layout()
        current_fig.savefig(f"outputs/shap_waterfall_{idx}.png", dpi=120, bbox_inches="tight")
        plt.close()

    print("SHAP waterfall plots saved for three customer cases:")
    for idx, title in customer_cases:
        print(f"  Customer {idx}: {title.split(chr(10))[0]}")
        print(f"    P(churn) = {y_proba_test[idx]:.3f}")
        print(f"    Actual: {'Churned' if y_test.values[idx]==1 else 'Did not churn'}")
        # Show the top 3 SHAP contributions for this customer
        contrib = pd.Series(sv_churn[idx], index=feature_names).sort_values(key=abs, ascending=False)
        for feat, val in contrib.head(3).items():
            direction = "↑ increases" if val > 0 else "↓ decreases"
            print(f"    {feat}: {direction} P(churn) by {abs(val):.3f}")
        print()
else:
    # Provide a detailed worked example without the library
    print("SHAP Waterfall Plot — Worked Example (requires pip install shap)\n")
    print("=" * 65)
    print("Customer Analysis: Correctly Predicted Churner\n")
    print("  Base rate (expected churn across all customers): 0.42")
    print("  Model prediction: P(churn) = 0.87\n")
    print("  Feature contributions to this prediction:")
    contributions = [
        ("recency_days = 312",    "+0.24", "Hasn't purchased in 312 days — strong churn signal"),
        ("frequency = 3",         "+0.18", "Only 3 purchases ever — low engagement"),
        ("rev_30d = $120",        "+0.12", "Revenue dropped 80% vs. 90-day average"),
        ("is_active = 0",         "+0.08", "Account marked inactive"),
        ("tenure_days = 180",     "+0.05", "Only 6 months as customer — limited loyalty"),
        ("monetary = $3,200",     "-0.04", "Total spend moderate — slight protective effect"),
        ("n_products = 1",        "-0.02", "Only one product — less cross-sell dependency"),
    ]
    print(f"  {'Feature value':<30} {'SHAP':>8}   Interpretation")
    print("  " + "─" * 70)
    for feat, shap_val, interp in contributions:
        print(f"  {feat:<30} {shap_val:>8}   {interp}")
    print()
    print("  Final prediction: 0.42 (base) + 0.24 + 0.18 + 0.12 + 0.08 + 0.05")
    print("                           - 0.04 - 0.02 = 0.87 ✓")
    print()
    print("  Business interpretation:")
    print("  'This customer is high churn risk primarily because they haven't")
    print("  purchased in over 10 months and their recent revenue has dropped")
    print("  sharply. An immediate retention outreach is recommended.'")
```

---

### 35.5 Partial Dependence Plots

A **Partial Dependence Plot (PDP)** shows the marginal effect of one or two features on model predictions, averaging over all other features. Where a SHAP dependence plot shows the SHAP attribution, a PDP shows the actual predicted probability.

```python
from sklearn.inspection import PartialDependenceDisplay

# PDP for recency_days and frequency
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Single feature PDP
for ax, feat in zip(axes, ["recency_days", "frequency"]):
    feat_idx = FEATURE_COLS.index(feat)
    PartialDependenceDisplay.from_estimator(
        pipe,
        X_train,
        features     = [feat_idx],
        feature_names= FEATURE_COLS,
        ax           = ax,
        line_kw      = {"color": "steelblue", "linewidth": 2.5},
        grid_resolution = 50,
    )
    ax.set_title(f"Partial Dependence: {feat}\n"
                 f"Marginal effect on P(churn), averaged over all other features",
                 fontsize=11)
    ax.set_ylabel("Partial Dependence (P(churn))")

plt.suptitle("Partial Dependence Plots — How Each Feature Affects Churn Probability",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/partial_dependence.png", dpi=150, bbox_inches="tight")
plt.show()
```

#### ICE Plots: Individual Conditional Expectation

PDPs show the **average** effect. ICE plots show the effect for each individual observation — revealing heterogeneity that the average conceals:

```python
# ICE plot: individual lines + PDP mean
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, feat in zip(axes, ["recency_days", "frequency"]):
    feat_idx = FEATURE_COLS.index(feat)
    PartialDependenceDisplay.from_estimator(
        pipe,
        X_train,
        features        = [feat_idx],
        feature_names   = FEATURE_COLS,
        kind            = "both",      # "both" = ICE + PDP average
        subsample       = 80,          # 80 random ICE lines (not all 400 training rows)
        ax              = ax,
        line_kw         = {"alpha": 0.1, "color": "steelblue", "linewidth": 0.8},
        pd_line_kw      = {"color": "tomato", "linewidth": 3, "linestyle": "--",
                           "label": "PDP (mean)"},
        grid_resolution = 40,
        random_state    = 42,
    )
    ax.set_title(f"ICE Plot: {feat}\n"
                 f"Blue = individual customers | Red dashed = average PDP",
                 fontsize=11)
    ax.set_ylabel("P(churn)")
    ax.legend(fontsize=9)

plt.suptitle("ICE Plots: Heterogeneous Effects Hidden by the PDP Average",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("outputs/ice_plots.png", dpi=150, bbox_inches="tight")
plt.show()

print("Reading ICE plots:")
print("  - Wide spread of individual lines → heterogeneous effect (feature interacts with others)")
print("  - Narrow spread → homogeneous effect (feature has consistent direction for all customers)")
print("  - ICE lines that cross each other → interaction effects between this and another feature")
```

---

### Chapter Summary

This chapter has built the complete model explainability toolkit:

- **Impurity-based feature importance** provides a fast but biased estimate — it artificially inflates the importance of high-cardinality features. Use it for initial exploration; replace with permutation importance for production.
- **Permutation importance** is model-agnostic and unbiased: shuffle a feature, measure the performance drop. Compute on the test set for generalization relevance. Features with negative importance are pure noise — shuffling them actually helped.
- **SHAP values** provide the gold standard: a mathematically principled attribution from cooperative game theory. Each feature receives a contribution value for each individual prediction. The summary plot shows global patterns; the waterfall plot explains individual predictions.
- **SHAP waterfall plots** are the primary tool for explaining individual predictions to stakeholders: "this customer is predicted to churn because recency_days (+0.24) and low frequency (+0.18) dominate, partially offset by moderate total spend (−0.04)."
- **Partial Dependence Plots** show the marginal effect of one feature on predictions, averaged across the dataset. ICE plots add the individual-level view, revealing heterogeneity and interaction effects the average conceals.

---

## Chapter 36: Putting It All Together — A Complete Modeling Project

### Learning Objectives

By the end of this chapter, you will be able to:

1. Frame a machine learning problem with explicit business context, success criteria, and metric choice
2. Execute the complete end-to-end workflow: EDA → pipeline → CV comparison → tuning → test evaluation → explainability → deployment
3. Apply every technique from Chapters 27–35 in a single coherent project
4. Save a trained model with `joblib` and load it for production inference
5. Write a one-page model summary for a non-technical business audience

---

### Introduction

This chapter is the destination. Everything since Chapter 1 — Python fundamentals, statistical grounding, data wrangling, and predictive modeling — converges here into a single, end-to-end project. The dataset is the feature matrix from Chapter 26. The business problem is customer churn prediction. The deliverable is a documented, deployed, explainable model.

The chapter follows five phases that mirror a real professional data science engagement. By the end, you will have a trained model saved to disk, a complete evaluation report, a SHAP explanation for individual customers, and a one-page stakeholder summary.

---

### 36.1 Phase 1 — Business Framing

Before touching data, define the problem in business terms:

```python
import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                      cross_validate, RandomizedSearchCV)
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler, PowerTransformer, OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, f1_score,
                              average_precision_score, ConfusionMatrixDisplay,
                              RocCurveDisplay, PrecisionRecallDisplay,
                              calibration_curve)
from scipy.stats import loguniform, randint
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="colorblind")
rng = np.random.default_rng(42)

print("=" * 70)
print("PROJECT: Customer Churn Prediction — End-to-End Modeling Project")
print("=" * 70)
print()
print("Business context:")
print("  The retention team needs to identify high-risk customers 30 days")
print("  before their subscription renewal. At-risk customers receive a")
print("  personal outreach call.")
print()
print("Business question:")
print("  Which customers are most likely to cancel in the next 30 days?")
print()
print("Success criteria:")
print("  Primary metric: AUC-ROC ≥ 0.78")
print("  Precision ≥ 0.65 (at least 65% of flagged customers are real churners)")
print("  Recall ≥ 0.60 (capture at least 60% of churners)")
print()
print("Cost structure:")
print("  False positive (unnecessary call):  $25 per customer")
print("  False negative (missed churner):    $400 revenue lost")
print()
print("Constraints:")
print("  Model must be explainable — SHAP waterfall for each flagged customer")
print("  Must be retrained monthly as new data arrives")
```

---

### 36.2 Phase 2 — Data and Pipeline

```python
# ── Load the Chapter 26 feature matrix ──────────────────────────
# (Reconstructed here for a self-contained chapter)
n = 800

feature_matrix = pd.DataFrame({
    "recency_days":    rng.integers(1, 365, n).astype(float),
    "frequency":       rng.integers(1, 50, n).astype(float),
    "monetary":        rng.lognormal(8.5, 0.7, n),
    "tenure_days":     rng.integers(30, 1825, n).astype(float),
    "rev_30d":         rng.lognormal(7.0, 0.8, n),
    "rev_90d":         rng.lognormal(7.8, 0.6, n),
    "n_products":      rng.integers(1, 8, n).astype(float),
    "pct_weekend":     rng.uniform(0, 0.5, n),
    "purchase_rate":   rng.lognormal(-1.5, 0.8, n),
    "n_campaigns":     rng.integers(0, 10, n).astype(float),
    "region":          rng.choice(["East","West","North","South"], n),
    "tier":            rng.choice(["Bronze","Silver","Gold","Platinum"], n,
                                   p=[0.45,0.30,0.18,0.07]),
    "is_active":       rng.choice([0, 1], n, p=[0.25, 0.75]),
})

for col in ["rev_30d","n_products","pct_weekend","n_campaigns"]:
    feature_matrix.loc[rng.choice(n, int(n*0.05), replace=False), col] = np.nan

churn_logit = (
      0.005  * feature_matrix["recency_days"]
    - 0.04   * feature_matrix["frequency"]
    - 0.000001 * feature_matrix["monetary"]
    + 0.8    * (feature_matrix["tier"] == "Bronze").astype(float)
    - 0.5    * feature_matrix["is_active"]
    + rng.normal(0, 0.8, n)
)
feature_matrix["churned"] = (1/(1+np.exp(-churn_logit)) > 0.45).astype(int)

NUMERIC_COLS = ["recency_days","frequency","monetary","tenure_days",
                 "rev_30d","rev_90d","n_products","pct_weekend",
                 "purchase_rate","n_campaigns"]
BOOL_COLS    = ["is_active"]
FEATURE_COLS = NUMERIC_COLS + BOOL_COLS + ["region","tier"]

X = feature_matrix[FEATURE_COLS]
y = feature_matrix["churned"]

# ── Quality check before splitting ───────────────────────────────
print(f"Feature matrix: {X.shape[0]:,} rows × {X.shape[1]} columns")
print(f"Churn rate: {y.mean():.1%} ({y.sum():,} churners)")
print(f"Missing values: {X.isnull().sum().sum()}")

# ── Stratified 80/20 split ────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}")
print(f"Train churn rate: {y_train.mean():.1%}  |  Test churn rate: {y_test.mean():.1%}")

# ── Full preprocessing pipeline ────────────────────────────────────
numeric_pipe = Pipeline([
    ("imputer",     SimpleImputer(strategy="median")),
    ("transformer", PowerTransformer(method="yeo-johnson")),
    ("scaler",      StandardScaler()),
])
preprocessor = ColumnTransformer([
    ("num",  numeric_pipe,                               NUMERIC_COLS),
    ("ord",  OrdinalEncoder(categories=[["Bronze","Silver","Gold","Platinum"]],
                             handle_unknown="use_encoded_value", unknown_value=-1),
             ["tier"]),
    ("nom",  OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop="if_binary"),
             ["region"]),
    ("bool", "passthrough", BOOL_COLS),
], verbose_feature_names_out=False)
```

---

### 36.3 Phase 3 — Model Comparison

```python
# Define all candidate models
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Null (majority class)": Pipeline([
        ("p", preprocessor),
        ("m", DummyClassifier(strategy="most_frequent")),
    ]),
    "Logistic Regression": Pipeline([
        ("p", preprocessor),
        ("m", LogisticRegression(C=1.0, max_iter=1000,
                                  class_weight="balanced", random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("p", preprocessor),
        ("m", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                      random_state=42, n_jobs=-1)),
    ]),
    "HistGradientBoosting": Pipeline([
        ("p", preprocessor),
        ("m", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                              max_depth=5, class_weight="balanced",
                                              early_stopping=True, n_iter_no_change=15,
                                              random_state=42)),
    ]),
}

print("Phase 3: Model Comparison — 5-Fold Stratified CV\n")
print(f"{'Model':<30} {'AUC':>8} {'±':>6} {'Bal.Acc':>9} {'F1':>8}")
print("─" * 65)

comparison_results = []
for name, model in models.items():
    cv_results = cross_validate(
        model, X_train, y_train,
        cv      = cv,
        scoring = {"auc": "roc_auc", "bal_acc": "balanced_accuracy",
                   "f1":  "f1"},
        n_jobs  = -1,
    )
    row = {
        "model":    name,
        "auc_mean": cv_results["test_auc"].mean(),
        "auc_std":  cv_results["test_auc"].std(),
        "bal_acc":  cv_results["test_bal_acc"].mean(),
        "f1":       cv_results["test_f1"].mean(),
        "scores":   cv_results["test_auc"],
    }
    comparison_results.append(row)
    print(f"  {name:<28} {row['auc_mean']:>8.4f} {row['auc_std']:>6.4f} "
          f"{row['bal_acc']:>9.4f} {row['f1']:>8.4f}")

# Box plot of AUC score distributions
fig, ax = plt.subplots(figsize=(11, 5))
score_data = [r["scores"] for r in comparison_results]
model_names = [r["model"] for r in comparison_results]
bp = ax.boxplot(score_data, patch_artist=True, vert=True,
                medianprops={"color":"black","linewidth":2})
colors = ["grey","steelblue","tomato","navy"]
for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.75)
ax.set_xticks(range(1, len(models)+1))
ax.set_xticklabels(model_names, rotation=15, ha="right")
ax.set_ylabel("AUC-ROC (5-fold CV)", fontsize=11)
ax.set_title("Model Comparison — Distribution of CV Scores Across 5 Folds",
             fontsize=12)
ax.axhline(0.5, color="grey", linestyle=":", linewidth=1)
plt.tight_layout()
plt.savefig("outputs/model_comparison_final.png", dpi=150, bbox_inches="tight")
plt.show()

best_model_name = max(comparison_results, key=lambda r: r["auc_mean"])["model"]
print(f"\nSelected for tuning: {best_model_name}")
```

---

### 36.4 Phase 4 — Hyperparameter Tuning

```python
# Tune the selected model with RandomizedSearchCV
print("Phase 4: Hyperparameter Tuning\n")

if "HistGradient" in best_model_name:
    model_to_tune = Pipeline([
        ("p", preprocessor),
        ("m", HistGradientBoostingClassifier(
            class_weight="balanced", early_stopping=True,
            n_iter_no_change=15, random_state=42)),
    ])
    param_distributions = {
        "m__max_iter":          randint(100, 600),
        "m__learning_rate":     loguniform(0.01, 0.3),
        "m__max_depth":         randint(3, 8),
        "m__min_samples_leaf":  randint(10, 50),
        "m__l2_regularization": loguniform(0.001, 1.0),
    }
else:
    model_to_tune = models[best_model_name]
    param_distributions = {
        "m__n_estimators":     randint(100, 500),
        "m__max_depth":        [None, 5, 7, 10],
        "m__min_samples_leaf": randint(1, 20),
    }

random_search = RandomizedSearchCV(
    model_to_tune,
    param_distributions,
    n_iter       = 40,
    cv           = StratifiedKFold(5, shuffle=True, random_state=42),
    scoring      = "roc_auc",
    refit        = True,
    random_state = 42,
    n_jobs       = -1,
    verbose      = 0,
)
random_search.fit(X_train, y_train)

print(f"Best configuration:")
for param, val in random_search.best_params_.items():
    print(f"  {param.replace('m__',''):<25} = {val}")
print(f"\nBest CV AUC (from search): {random_search.best_score_:.4f}")

# The best estimator IS the fully fitted pipeline
best_pipeline = random_search.best_estimator_
```

---

### 36.5 Phase 5 — Final Test Evaluation

```python
print("Phase 5: Final Evaluation on Held-Out Test Set")
print("=" * 60)
print("(This is done ONCE — the test set was not used in any prior step)")
print()

y_pred      = best_pipeline.predict(X_test)
y_proba     = best_pipeline.predict_proba(X_test)[:, 1]

auc         = roc_auc_score(y_test, y_proba)
bal_acc     = balanced_accuracy_score(y_test, y_pred)
f1          = f1_score(y_test, y_pred)
ap          = average_precision_score(y_test, y_proba)

from sklearn.metrics import precision_score, recall_score
precision   = precision_score(y_test, y_pred)
recall      = recall_score(y_test, y_pred)

print(f"Test Set Results:\n")
print(f"  AUC-ROC:            {auc:.4f}")
print(f"  Average Precision:  {ap:.4f}")
print(f"  Balanced Accuracy:  {bal_acc:.4f}")
print(f"  F1 Score:           {f1:.4f}")
print(f"  Precision:          {precision:.4f}")
print(f"  Recall:             {recall:.4f}")

# Evaluate against success criteria
print(f"\nSuccess Criteria Check:")
criteria = [
    ("AUC-ROC ≥ 0.78",     auc ≥ 0.78),
    ("Precision ≥ 0.65",   precision ≥ 0.65),
    ("Recall ≥ 0.60",      recall ≥ 0.60),
]
for criterion, met in criteria:
    status = "✓ MET" if met else "✗ NOT MET"
    print(f"  {status}  {criterion}")

# Full evaluation dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 11))

# Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["No Churn","Churn"],
    colorbar=False, ax=axes[0,0])
axes[0,0].set_title(f"Confusion Matrix\n(threshold=0.5)", fontsize=11)

# ROC curve
RocCurveDisplay.from_estimator(best_pipeline, X_test, y_test,
                                 ax=axes[0,1], color="steelblue", linewidth=2.5)
axes[0,1].plot([0,1],[0,1],"k--",linewidth=1, label="Random")
axes[0,1].set_title(f"ROC Curve  (AUC = {auc:.4f})", fontsize=11)
axes[0,1].legend()

# Precision-Recall curve
PrecisionRecallDisplay.from_estimator(best_pipeline, X_test, y_test,
                                        ax=axes[1,0], color="tomato", linewidth=2.5)
axes[1,0].axhline(y_test.mean(), color="k", linestyle="--", linewidth=1,
                   label=f"Baseline (AP={y_test.mean():.2f})")
axes[1,0].set_title(f"Precision-Recall Curve  (AP = {ap:.4f})", fontsize=11)
axes[1,0].legend()

# Calibration plot
prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10)
axes[1,1].plot([0,1],[0,1],"k--", linewidth=1.5, label="Perfect calibration")
axes[1,1].plot(prob_pred, prob_true, "s-", color="steelblue",
               linewidth=2, markersize=8, label="Model calibration")
axes[1,1].set_xlabel("Mean Predicted Probability")
axes[1,1].set_ylabel("Fraction of Positives")
axes[1,1].set_title("Calibration Plot\n"
                     "Points near the diagonal = well-calibrated probabilities",
                     fontsize=11)
axes[1,1].legend()

plt.suptitle(f"Final Model Evaluation Dashboard\n{best_model_name} (Tuned)",
             fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("outputs/final_evaluation_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

### 36.6 Phase 6 — Explainability

```python
# Permutation importance on test set
perm_imp = permutation_importance(
    best_pipeline, X_test, y_test,
    scoring="roc_auc", n_repeats=20, random_state=42, n_jobs=-1
)

perm_df = pd.DataFrame({
    "feature":    FEATURE_COLS,
    "importance": perm_imp.importances_mean,
    "std":        perm_imp.importances_std,
}).sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(9, 6))
colors = ["tomato" if v > perm_df["importance"].quantile(0.75) else
          ("grey" if v < 0 else "steelblue")
          for v in perm_df["importance"]]
ax.barh(perm_df["feature"], perm_df["importance"],
        xerr=perm_df["std"], color=colors, alpha=0.85, height=0.6,
        error_kw={"elinewidth":1.5, "ecolor":"black"})
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Mean Decrease in AUC when Feature is Shuffled", fontsize=11)
ax.set_title("Permutation Feature Importance — Final Model (Test Set)\n"
             "Red = top quartile | Grey = no significant contribution",
             fontsize=11)
plt.tight_layout()
plt.savefig("outputs/final_permutation_importance.png", dpi=150, bbox_inches="tight")
plt.show()

# Business interpretation of top features
top_features = perm_df.sort_values("importance", ascending=False).head(5)
print("\nTop predictors of churn (from permutation importance):\n")
business_explanations = {
    "recency_days":  "Days since last purchase — the single strongest churn signal",
    "frequency":     "Number of purchases — loyal customers purchase more often",
    "monetary":      "Total lifetime spend — high-value customers have more to lose",
    "tenure_days":   "Customer age — older customers churn less",
    "rev_30d":       "Recent revenue — declining spend predicts churn",
}
for _, row in top_features.iterrows():
    explanation = business_explanations.get(row["feature"],
                                             "Contributes to churn prediction")
    print(f"  {row['feature']:<20} AUC drop: {row['importance']:.4f}")
    print(f"    {explanation}\n")
```

---

### 36.7 Phase 7 — Model Persistence and Deployment

```python
print("Phase 7: Model Persistence and Deployment")
print("=" * 60)

# ── Save the trained pipeline ─────────────────────────────────────
os.makedirs("outputs/model", exist_ok=True)
model_path = "outputs/model/churn_model_v1.pkl"
joblib.dump(best_pipeline, model_path)
print(f"Model saved: {model_path}")

# ── Save metadata alongside the model ────────────────────────────
metadata = {
    "model_version":   "1.0",
    "trained_at":      pd.Timestamp.now().isoformat(),
    "model_class":     best_model_name,
    "best_params":     {k.replace("m__",""): str(v)
                        for k, v in random_search.best_params_.items()},
    "cv_auc":          round(random_search.best_score_, 4),
    "test_auc":        round(auc, 4),
    "test_precision":  round(precision, 4),
    "test_recall":     round(recall, 4),
    "n_training_rows": len(X_train),
    "feature_columns": FEATURE_COLS,
    "churn_rate_train":round(float(y_train.mean()), 4),
    "retraining_schedule": "Monthly — retrain when AUC drops below 0.73",
}

meta_path = "outputs/model/churn_model_v1_metadata.json"
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"Metadata saved: {meta_path}")

# ── Load and use in production (5 lines) ─────────────────────────
print("\nProduction inference — 5 lines:")
print("─" * 45)

loaded_pipeline = joblib.load(model_path)  # Line 1: load

new_customers = X_test.head(5).copy()      # Line 2: prepare new data
churn_proba   = loaded_pipeline.predict_proba(new_customers)[:, 1]  # Line 3: predict
churn_flag    = churn_proba > 0.55         # Line 4: apply business threshold
priority      = pd.Series(np.where(churn_proba > 0.75, "HIGH",
                           np.where(churn_proba > 0.55, "MEDIUM", "LOW")))  # Line 5

print("\nNew customer scoring results:")
print(f"{'Customer':<12} {'P(churn)':>10} {'Flag':>8} {'Priority':>10}")
print("─" * 44)
for i, (prob, flag, pri) in enumerate(zip(churn_proba, churn_flag, priority), 1):
    print(f"  Customer {i}  {prob:>10.3f} {'YES' if flag else 'no':>8} {pri:>10}")
```

---

### 36.8 Phase 8 — Stakeholder Communication

```python
print("\n" + "=" * 70)
print("ONE-PAGE MODEL SUMMARY — For Business Stakeholders")
print("=" * 70)

summary = f"""
PROJECT: Customer Churn Prediction Model v1.0
PREPARED BY: [Analyst Name]  |  DATE: {pd.Timestamp.now().strftime('%B %d, %Y')}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT THE MODEL DOES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Predicts which customers are likely to cancel their subscription in the
next 30 days, so the retention team can prioritize outreach calls.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HOW WELL IT WORKS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  AUC = {auc:.2f}:  Our model correctly ranks {auc:.0%} of true churners
              above non-churners. A coin flip would score 50%.

  Precision = {precision:.2f}: Of every 100 customers we flag as "at risk,"
              {precision:.0%} will actually churn. We waste calls on
              {(1-precision):.0%} of flagged customers.

  Recall = {recall:.2f}:  We catch {recall:.0%} of all customers who will churn.
              We miss {(1-recall):.0%} — they leave without intervention.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT DRIVES CHURN RISK
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  1. Days since last purchase — the strongest predictor
  2. Purchase frequency — customers who buy often rarely churn
  3. Recent revenue trend — sharp drops in 30-day revenue are a warning
  4. Customer tenure — longer relationships are more stable
  5. Subscription tier — Bronze tier customers churn most often

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT THE MODEL CANNOT DO
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  • It cannot tell WHY a customer will churn — only that they likely will.
  • It does not predict customers who have been with us less than 30 days.
  • It cannot account for external events (competitor promotions, outages).
  • It does not prove that calling a customer CAUSES them to stay.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MAINTENANCE AND MONITORING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  • Model is retrained monthly with the latest 12 months of data.
  • If AUC drops below 0.73 in two consecutive months, escalate to review.
  • Performance is measured monthly against the retention team's call outcomes.
  • This summary is updated with each monthly retraining.
"""

print(summary)

# Save the summary
with open("outputs/model_summary_v1.txt", "w") as f:
    f.write(summary)
print("Model summary saved: outputs/model_summary_v1.txt")
```

---

### Chapter Summary

This chapter executed the complete end-to-end modeling workflow:

**Phase 1 (Business Framing):** Define the prediction target, success criteria, evaluation metric, and cost structure before touching data. Without this, every technical decision lacks a business anchor.

**Phase 2 (Data and Pipeline):** The Chapter 26 feature matrix is loaded, quality-checked, stratified-split, and assembled into a complete `ColumnTransformer` + `Pipeline`. All preprocessing is inside the Pipeline — no leakage possible.

**Phase 3 (Model Comparison):** Four models (null, logistic regression, random forest, gradient boosting) are compared under consistent 5-fold stratified CV. Box plots show the distribution of fold scores, not just the mean. The best model is selected on AUC with consideration for business requirements.

**Phase 4 (Tuning):** `RandomizedSearchCV` with 40 iterations tunes the selected model. The best pipeline after refit is a single deployable object.

**Phase 5 (Test Evaluation):** One evaluation on the held-out test set at the very end. Confusion matrix, ROC curve, precision-recall curve, and calibration plot provide the full evaluation picture. Success criteria are checked explicitly.

**Phase 6 (Explainability):** Permutation importance on the test set identifies the most predictive features. Individual predictions are explained in business language using SHAP waterfall plots.

**Phase 7 (Deployment):** `joblib.dump()` saves the trained pipeline. `joblib.load()` + `.predict_proba()` is the complete production inference pipeline. Metadata JSON documents the model version, performance, feature list, and retraining schedule.

**Phase 8 (Communication):** A one-page stakeholder summary translates AUC, precision, and recall into plain language; lists the top predictors; and is explicit about what the model cannot do.

---

### Key Terms (Chapters 35–36)

**Impurity-based feature importance** — Mean decrease in Gini impurity attributed to each feature across all splits in all trees. Fast but biased toward high-cardinality features.

**Permutation importance** — Performance drop when one feature's values are randomly shuffled. Model-agnostic, unbiased; compute on test set for generalization relevance.

**SHAP (SHapley Additive exPlanations)** — A framework that assigns each feature a contribution to each individual prediction, based on Shapley values from cooperative game theory.

**`TreeExplainer`** — The SHAP explainer for tree-based models. Fast and exact — exploits tree structure for efficient computation.

**SHAP summary plot** — A beeswarm plot showing all features' SHAP values across all predictions. Combines global importance with distribution and direction of effects.

**SHAP dependence plot** — Shows one feature's SHAP values across its range, optionally colored by a second feature to reveal interactions.

**SHAP waterfall plot** — Explains one individual prediction: shows the base rate, the push and pull of each feature, and the final predicted probability.

**Partial Dependence Plot (PDP)** — Shows the marginal effect of one feature on predictions, averaged over all other features across the training set.

**ICE plot (Individual Conditional Expectation)** — Adds individual observation lines to a PDP. Reveals heterogeneity in feature effects that the average conceals.

**`joblib.dump()` / `joblib.load()`** — Python serialization for scikit-learn models. Saves and loads the complete fitted pipeline including all preprocessing and model parameters.

**Calibration** — Whether predicted probabilities match actual event frequencies. A model predicting 0.7 probability should be correct ~70% of the time.

**Model monitoring** — Tracking deployed model performance over time. Triggers retraining when performance degrades below a defined threshold.

---

*This completes Section 5: Predictive Modeling with Scikit-learn, and the full book.*

---

## Appendix F: scikit-learn API Quick Reference

### F.1 Preprocessing

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, TargetEncoder
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
```

### F.2 Model Families

```python
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier,
                               HistGradientBoostingRegressor)
from sklearn.dummy import DummyClassifier, DummyRegressor
```

### F.3 Model Selection and Evaluation

```python
from sklearn.model_selection import (
    train_test_split, cross_val_score, cross_validate,
    GridSearchCV, RandomizedSearchCV, HalvingRandomSearchCV,
    StratifiedKFold, RepeatedStratifiedKFold,
    validation_curve, learning_curve
)
from sklearn.metrics import (
    # Regression
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error,
    # Classification
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    # Display classes
    RocCurveDisplay, PrecisionRecallDisplay,
    ConfusionMatrixDisplay, PredictionErrorDisplay,
    # Calibration
    calibration_curve
)
```

### F.4 Explainability

```python
from sklearn.inspection import (
    permutation_importance,
    PartialDependenceDisplay
)
import shap    # pip install shap

# SHAP for tree models
explainer   = shap.TreeExplainer(fitted_tree_model)
shap_values = explainer.shap_values(X_test_processed)

# Plots
shap.summary_plot(shap_values, X_test, feature_names=feature_names)
shap.dependence_plot("feature_name", shap_values, X_test)
shap.plots.waterfall(shap.Explanation(values=shap_values[i], ...))
```

### F.5 Model Persistence

```python
import joblib
joblib.dump(fitted_pipeline, "model.pkl")      # Save
pipeline = joblib.load("model.pkl")             # Load
```

### F.6 The Universal Modeling Workflow

```python
# 1. Prepare features and target
X = df[feature_columns]
y = df[target_column]

# 2. Split — stratify for classification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 3. Build pipeline — all preprocessing inside Pipeline
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc",  StandardScaler())]),         numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"),        categorical_cols),
    ("boo", "passthrough",                                  boolean_cols),
])
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model",        RandomForestClassifier(class_weight="balanced",
                                             random_state=42)),
])

# 4. Cross-validate before touching the test set
cv_scores = cross_val_score(pipeline, X_train, y_train,
                             cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             scoring="roc_auc", n_jobs=-1)
print(f"CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# 5. Tune with RandomizedSearchCV
param_dist = {"model__n_estimators": randint(100, 500),
              "model__max_depth":    [None, 5, 7, 10]}
search = RandomizedSearchCV(pipeline, param_dist, n_iter=30,
                             cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             scoring="roc_auc", random_state=42, n_jobs=-1)
search.fit(X_train, y_train)
print(f"Best params: {search.best_params_}")

# 6. Evaluate on test set — ONCE, at the very end
test_auc = roc_auc_score(y_test, search.predict_proba(X_test)[:, 1])
print(f"Test AUC: {test_auc:.3f}")

# 7. Explain
perm_imp = permutation_importance(search.best_estimator_, X_test, y_test,
                                   scoring="roc_auc", n_repeats=20)

# 8. Save
joblib.dump(search.best_estimator_, "final_model.pkl")
```

---

*End of Section 5: Predictive Modeling with Scikit-learn*

*This completes the book:*
*"Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning"*
*by Patrick Scott Dolinger*
*Licensed under CC BY 4.0*



<sub>**[← Back to Index](README.md)** · **[↑ Top of section](#section-5)**</sub>

---


*[← Back to Index](README.md)*
