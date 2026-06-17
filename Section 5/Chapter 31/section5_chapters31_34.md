# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 5: Predictive Modeling with Scikit-learn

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
