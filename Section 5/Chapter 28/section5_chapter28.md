# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 5: Predictive Modeling with Scikit-learn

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
