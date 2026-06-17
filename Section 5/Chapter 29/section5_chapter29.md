# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 5: Predictive Modeling with Scikit-learn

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
