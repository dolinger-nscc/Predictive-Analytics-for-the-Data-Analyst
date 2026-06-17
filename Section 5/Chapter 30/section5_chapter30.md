# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 5: Predictive Modeling with Scikit-learn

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
