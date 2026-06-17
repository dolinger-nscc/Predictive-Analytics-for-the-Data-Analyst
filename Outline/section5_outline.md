# Predictive Analytics for the Data Analyst: A Practical Guide from Python to Machine Learning

&copy; Patrick Scott Dolinger, 2025
Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

You are free to share and adapt this material for any purpose, even commercially, as long as you give appropriate credit, provide a link to the license, and indicate if changes were made.

---

# Section 5: Predictive Modeling with Scikit-learn

## Section Overview

This section is the destination the entire book has been building toward. Every Python habit from Section 1, every statistical concept from Section 2, every data quality discipline from Section 3, and every wrangling technique from Section 4 converges here — in the practice of building, evaluating, and interpreting predictive models.

The structure of Section 5 follows the Inria scikit-learn MOOC ([https://inria.github.io/scikit-learn-mooc/](https://inria.github.io/scikit-learn-mooc/)) as its primary organizational framework, with three important adaptations:

1. **Statistical grounding.** Where the MOOC assumes statistical background, this book connects directly to what was covered in Section 2. Cross-validation is not just a technique — it is the sampling distribution concept from Chapter 11 applied to model evaluation. Regularization is not just a dial — it is the bias-variance tradeoff introduced in Chapter 12.

2. **Data lineage.** Every modeling example in this section uses a dataset that was prepared using the techniques from Sections 3 and 4. Students see the complete pipeline: from raw data through wrangling through modeling through evaluation.

3. **Analyst framing.** The MOOC is aimed at ML practitioners. This section is aimed at data analysts who need to build predictive models as part of a broader analytical workflow — and who need to communicate results to non-technical stakeholders. Model interpretation, business framing, and communication of uncertainty are given equal weight to technical implementation.

The MOOC modules map to this section's chapters as follows:

| MOOC Module | This Section |
|---|---|
| Machine Learning Concepts | Chapter 27 |
| The Predictive Modeling Pipeline | Chapter 28 |
| Selecting the Best Model (Overfitting/Underfitting) | Chapter 29 |
| Hyperparameter Tuning | Chapter 30 |
| Linear Models | Chapter 31 |
| Decision Tree Models | Chapter 32 |
| Ensemble Methods | Chapter 33 |
| Evaluating Model Performance | Chapter 34 |
| Feature Importance and Model Explainability | Chapter 35 |
| Putting It All Together: A Complete Modeling Project | Chapter 36 |

**Prerequisites:** All of Sections 1–4. The feature matrix produced in Chapter 26 is the primary dataset for this section.

**Tools introduced or extended in this section:**
- `scikit-learn` (primary — all major submodules)
- `matplotlib` / `seaborn` (model evaluation visualization)
- `shap` (model explainability — Chapter 35)
- `joblib` (model persistence)
- `imbalanced-learn` (brief, for class imbalance handling)

---

## Section Learning Objectives

By the end of Section 5, students will be able to:

1. Explain the machine learning workflow: fit, predict, evaluate — and why each step is separate
2. Split data into training and test sets correctly using stratified sampling
3. Build preprocessing pipelines using `ColumnTransformer` and `Pipeline`
4. Fit, predict, and evaluate linear models for both regression and classification
5. Explain overfitting and underfitting and diagnose them using validation and learning curves
6. Use cross-validation correctly as the primary model evaluation framework
7. Tune hyperparameters using `GridSearchCV` and `RandomizedSearchCV` with nested cross-validation
8. Build and interpret decision tree models with appropriate depth control
9. Explain bagging, boosting, and the intuition behind Random Forest and Gradient Boosting
10. Select and compute the appropriate evaluation metric for regression and classification tasks
11. Interpret model predictions using feature importance and SHAP values
12. Communicate model results and uncertainty to a non-technical audience
13. Save, load, and deploy a model using `joblib`

---

## Chapter List

---

### Chapter 27: Machine Learning Concepts — The Analyst's Framework

**Purpose:** Establish the conceptual vocabulary and mental model for predictive modeling before any code is written. Connect ML concepts directly to the statistical foundations of Section 2.

**MOOC alignment:** "Introducing machine-learning concepts" (introductory module)

#### 27.1 What Is Machine Learning?

- The three types of ML: supervised, unsupervised, and reinforcement learning
- This section's focus: supervised learning — regression and classification
- The core supervised learning formula: learn a function f(X) → y from labelled examples
- Machine learning vs. traditional statistics: prediction vs. inference, generalization vs. fit
- Why ML now? The data and compute conditions that make modern ML practical

#### 27.2 The Vocabulary of Supervised Learning

- Features (X), target (y), observations (rows), feature matrix, target vector
- Training set, test set, validation set — what each is for and why they must be separate
- Model, estimator, predictor — the scikit-learn terminology
- Fit/train, predict, evaluate — the three phases of every supervised learning workflow
- Generalization: the goal is performance on unseen data, not memorization of training data

#### 27.3 Connecting ML to Section 2 Statistics

- The regression model from Chapter 13 is the simplest ML model: f(x) = β₀ + β₁x
- Cross-validation is the sampling distribution concept (Chapter 11) applied to model evaluation
- Overfitting is the statistical equivalent of reporting results that only hold in the observed sample
- The test set is the held-out data used to compute the unbiased estimate of model performance
- Regularization is a form of prior probability in Bayesian terms — penalizing complexity

#### 27.4 The scikit-learn API: Fit, Predict, Score

- The estimator interface: every scikit-learn model has `.fit()`, `.predict()`, `.score()`
- `.fit(X_train, y_train)` — learns the model parameters from training data
- `.predict(X_test)` — applies the learned model to new data
- `.score(X_test, y_test)` — computes default evaluation metric (R² for regression, accuracy for classification)
- Why the API is consistent: composability with Pipeline and other tools
- First complete example: fitting and evaluating a LinearRegression on the Chapter 26 feature matrix

#### 27.5 The Bias-Variance Tradeoff: An Analyst's Intuition

- Bias: systematic error — the model consistently misses in the same direction
- Variance: sensitivity to training data — the model changes dramatically with different training samples
- The tradeoff: reducing one typically increases the other
- Underfitting (high bias): model is too simple to capture the true pattern
- Overfitting (high variance): model memorizes training data noise
- The analyst's heuristic: start simple, add complexity only when justified by validation error
- Visual demonstration: polynomial regression with increasing degree on the same data

> **Connection to Section 2:** The bias-variance tradeoff is the ML framing of the Type I/Type II error tradeoff from Chapter 12. Reducing the significance threshold reduces false positives (bias equivalent) but increases false negatives (variance equivalent).

---

### Chapter 28: The Predictive Modeling Pipeline

**Purpose:** Build the complete scikit-learn Pipeline from data loading to prediction, handling both numerical and categorical features correctly.

**MOOC alignment:** "The predictive modeling pipeline" (Module 1: tabular data exploration, numerical pipeline, categorical pipeline)

#### 28.1 The Feature Matrix and Target Vector

- Extracting X and y from a Pandas DataFrame
- The scikit-learn shape convention: X is (n_samples, n_features), y is (n_samples,)
- Why scikit-learn requires numeric input: connecting to Chapter 17's type conversion work
- Checking for missing values before fitting: `SimpleImputer` as the gatekeeper
- Feature selection by dtype: `df.select_dtypes()` for building X

#### 28.2 Train-Test Split

- `train_test_split()`: `test_size`, `random_state`, `stratify`
- Why `stratify` matters for classification: preserving class proportions in both sets
- The data leakage problem: fitting preprocessors on the full dataset (including test) contaminates the evaluation
- Time-series split: why random splitting is invalid for temporal data (connection to Chapter 22's time-series cross-validation exercise)
- The golden rule: fit on training data, transform both training and test data

#### 28.3 Preprocessing Numerical Features

- `StandardScaler`: z-score normalization — mean 0, std 1 (connection to Chapter 11's z-score section)
- `MinMaxScaler`: scale to [0, 1]
- `RobustScaler`: scale using IQR — robust to outliers
- `PowerTransformer`: Box-Cox and Yeo-Johnson for skewed features
- When scaling is required vs. optional: linear models and KNN require it; tree-based models do not
- Fitting on training data only: `scaler.fit(X_train)`, then `scaler.transform(X_test)`

#### 28.4 Preprocessing Categorical Features

- `OrdinalEncoder`: for ordered categories — encodes as 1, 2, 3...
- `OneHotEncoder`: for nominal categories — creates one binary column per category
- Handling unknown categories at prediction time: `handle_unknown="ignore"`
- High-cardinality columns: when one-hot encoding creates too many features
- `TargetEncoder` (sklearn 1.3+): encodes categories using the mean target value
- Connection to Chapter 17's Categorical dtype and Chapter 18's harmonization work

#### 28.5 The sklearn Pipeline

- `Pipeline([("step1", transformer), ("step2", model)])`: chains preprocessing and model
- Why Pipeline is essential: it prevents data leakage by fitting all steps together on training data
- `ColumnTransformer`: apply different transformers to different columns simultaneously
- Combining `ColumnTransformer` and `Pipeline` for the complete preprocessing + model chain
- Visualizing the pipeline with `set_config(display="diagram")` in Jupyter
- The complete pipeline for the Chapter 26 customer churn feature matrix

#### 28.6 First Predictions: Linear Models in the Pipeline

- Fitting the pipeline: `pipeline.fit(X_train, y_train)`
- Making predictions: `pipeline.predict(X_test)`
- Initial evaluation: `pipeline.score(X_test, y_test)`
- Inspecting what the pipeline learned: accessing steps via `pipeline.named_steps`
- Connecting to `scipy.stats.linregress()` from Chapter 13: same coefficients, pipeline wrapper

> **Forward link:** Everything in this chapter — the Pipeline, the ColumnTransformer, the fit/transform/predict separation — is the infrastructure that makes model comparison, cross-validation, and hyperparameter tuning in Chapters 29–30 possible.

---

### Chapter 29: Selecting the Best Model

**Purpose:** Teach the correct framework for model evaluation — cross-validation — and the tools for diagnosing overfitting and underfitting.

**MOOC alignment:** "Selecting the best model" (Module 2: overfitting/underfitting, validation curves, learning curves, bias-variance)

#### 29.1 Why Train-Test Split Is Not Enough

- The optimistic bias of a single test set evaluation
- How many different models can you evaluate on the same test set before the comparison is meaningless?
- The multiple comparisons problem (Chapter 12) applied to model selection
- The solution: cross-validation as the principled alternative

#### 29.2 K-Fold Cross-Validation

- The k-fold procedure: split into k folds, train on k-1, test on the held-out fold, repeat k times
- `cross_val_score()`: the simplest cross-validation API
- `cross_validate()`: multiple metrics and timing in one call
- `StratifiedKFold` for classification: preserving class proportions in each fold
- The mean and standard deviation of CV scores: measuring both performance and stability
- Choosing k: the bias-variance tradeoff in cross-validation itself (k=5 vs. k=10 vs. LOOCV)

#### 29.3 Overfitting and Underfitting: Diagnosis

- Diagnosing underfitting: training score ≈ validation score, both are low
- Diagnosing overfitting: training score >> validation score
- Diagnosing right fit: training score ≈ validation score, both are acceptable
- The training/validation gap as the diagnostic signal
- Common causes of overfitting: too many features, too complex a model, insufficient data
- Common causes of underfitting: too simple a model, relevant features not included

#### 29.4 Validation Curves

- `validation_curve()`: vary one hyperparameter, plot train and validation score
- Reading the validation curve: the sweet spot between underfitting and overfitting
- Example: polynomial degree for linear regression, max depth for decision trees, C for SVM
- The validation curve as the hyperparameter tuning diagnostic

#### 29.5 Learning Curves

- `learning_curve()`: vary the training set size, plot train and validation score
- Reading the learning curve: does the model improve with more data?
- Diagnosing overfitting vs. underfitting from the learning curve shape
- Deciding whether to collect more data: only beneficial if the gap between train and validation scores exists
- Connecting to the standard error formula (Chapter 11): more data → lower variance

#### 29.6 The Bias-Variance Tradeoff in Practice

- Formalizing the intuition from Chapter 27: bias² + variance + irreducible noise = MSE
- High bias: both training and test errors are high — increase model complexity
- High variance: training error is low, test error is high — regularize or get more data
- The null model: always predict the mean (regression) or majority class (classification) — the baseline
- Why the null model matters: it sets the floor for what counts as a useful model

> **Forward link:** The cross-validation framework established here is the evaluation infrastructure for all model comparisons in Chapters 31–33. Every hyperparameter search in Chapter 30 uses cross-validation as its inner evaluation loop.

---

### Chapter 30: Hyperparameter Tuning

**Purpose:** Teach systematic hyperparameter search using grid search and randomized search, with nested cross-validation to prevent overfitting to the validation set.

**MOOC alignment:** "Hyperparameter tuning" (Module 3: manual tuning, GridSearchCV, RandomizedSearchCV, nested CV)

#### 30.1 What Is a Hyperparameter?

- Parameters vs. hyperparameters: learned from data vs. set before training
- Examples: `C` in logistic regression, `max_depth` in decision trees, `n_estimators` in random forest
- Accessing hyperparameters with `get_params()`: seeing all settable parameters in a pipeline
- Setting hyperparameters with `set_params()`: the naming convention `step__parameter`
- The danger of tuning on the test set: it converts the test set into a validation set

#### 30.2 Grid Search Cross-Validation

- `GridSearchCV`: exhaustive search over a defined parameter grid
- Defining the parameter grid: `{"model__C": [0.01, 0.1, 1, 10, 100]}`
- `GridSearchCV` with a Pipeline: the `__` separator for accessing pipeline step parameters
- Reading the results: `cv_results_`, `best_params_`, `best_score_`
- Refitting on the full training set: `refit=True` (the default)
- Predicting with the best estimator: the best pipeline is now a deployable model
- The curse of dimensionality in grid search: exponential growth with parameter count

#### 30.3 Randomized Search

- `RandomizedSearchCV`: sample from distributions rather than exhaustively enumerate
- Defining distributions: `scipy.stats.loguniform`, `scipy.stats.randint`, `numpy.linspace`
- When to prefer randomized over grid search: many hyperparameters, continuous ranges
- `n_iter` as the budget: how many configurations to try
- Visualizing search results with a parallel coordinates plot

#### 30.4 Nested Cross-Validation

- The double-dipping problem: using the same CV split for both model selection and performance estimation
- Outer loop: evaluate the best-model-selection procedure on held-out test folds
- Inner loop: select the best hyperparameters within each outer fold's training data
- `cross_val_score(GridSearchCV(...), ...)`: the nested CV pattern
- What nested CV answers: "how well does my tuning procedure perform on unseen data?"
- Why nested CV results are more pessimistic — and why that is honest

#### 30.5 Practical Hyperparameter Tuning Strategy

- Start with a coarse grid, then refine around the best region
- Log-scale grids for regularization parameters: `[0.001, 0.01, 0.1, 1, 10, 100]`
- Respect the computational budget: n_splits × n_iter × fitting_time
- Early stopping: for models that support it (gradient boosting), stop when validation score plateaus
- When not to tune: if cross-validation scores are stable, tuning adds marginal value at high cost

> **Connection to Chapter 12:** Nested cross-validation is the same as the pre-registration principle from section 12.9 — select your model before seeing the test data, evaluate on a truly held-out set.

---

### Chapter 31: Linear Models

**Purpose:** Build, tune, interpret, and evaluate linear models for regression and classification — the most important class of models for interpretability and baseline performance.

**MOOC alignment:** "Linear models" (Module 4: intuitions, regression, classification, non-linear engineering, regularization)

#### 31.1 Linear Regression in scikit-learn

- `LinearRegression`: ordinary least squares (OLS) — same as Chapter 13's `linregress`
- Feature matrix construction: why scaling does not affect LinearRegression coefficients
- Interpreting coefficients in a multi-feature model: partial effects, not total effects
- R² as `model.score()`: the proportion of variance explained (Chapter 13 connection)
- Residual analysis using scikit-learn predictions: checking LINE assumptions

#### 31.2 Regularized Linear Regression

- The overfitting problem with many features: adding noise features increases apparent fit
- Ridge regression (L2): `Ridge(alpha=C)` — shrinks coefficients toward zero
- Lasso regression (L1): `Lasso(alpha=C)` — shrinks some coefficients to exactly zero (feature selection)
- ElasticNet: combines L1 and L2 penalties
- Choosing alpha with cross-validation: `RidgeCV`, `LassoCV`
- Interpreting regularization: as the strength increases, bias increases, variance decreases
- The regularization path: how coefficients change as alpha varies

#### 31.3 Logistic Regression for Classification

- From regression to classification: modeling P(y=1 | X) with the logistic function
- `LogisticRegression`: the primary linear classifier in scikit-learn
- The decision boundary: where P(y=1 | X) = 0.5
- `predict()` vs. `predict_proba()`: class labels vs. probability estimates
- The regularization parameter C in LogisticRegression (inverse of alpha: larger C = less regularization)
- Multi-class logistic regression: `multi_class="ovr"` and `multi_class="multinomial"`

#### 31.4 Non-Linear Feature Engineering for Linear Models

- Polynomial features: `PolynomialFeatures(degree=2)` — adds x², xy, y² etc.
- Interaction terms: capturing relationships between features
- The pipeline: PolynomialFeatures → StandardScaler → LinearRegression
- Log transformation of skewed features: connecting to Chapter 10's distribution analysis
- Spline features for smooth non-linear relationships

#### 31.5 Model Interpretation

- Coefficient interpretation: one unit increase in X → β units change in y (after scaling)
- Standardized coefficients: compare feature importance when features are on different scales
- Confidence intervals for coefficients: using bootstrap or `statsmodels` for inference
- Why linear model coefficients can mislead: correlated features share attribution

> **Connection to Chapter 13:** The coefficient from `LinearRegression` is identical to the slope from `scipy.stats.linregress()` for one feature. The regularization path from Ridge/Lasso is directly visible in the coefficient values.

---

### Chapter 32: Decision Tree Models

**Purpose:** Build and interpret decision tree models, understand their geometric interpretation, and connect tree structure to the concepts of recursion and information gain.

**MOOC alignment:** "Decision tree models" (Module 5)

#### 32.1 How Decision Trees Work

- The decision tree as a hierarchical series of binary splits
- The geometric interpretation: axis-aligned rectangular partitions of feature space
- Information gain and Gini impurity for classification splits
- Mean squared error for regression splits
- Growing a tree: greedy recursive binary splitting
- Visualizing a tree with `plot_tree()` and `export_text()`

#### 32.2 `DecisionTreeClassifier` and `DecisionTreeRegressor`

- Key hyperparameters: `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`
- Unpruned trees overfit severely — they memorize the training data
- Pruning with `max_depth`: validation curve to find the right depth
- Feature importance from a single tree: split-based importance

#### 32.3 Advantages and Limitations of Single Trees

- Advantages: highly interpretable, handles mixed types without preprocessing, no scaling required
- Limitations: high variance (small data changes produce very different trees), sharp decision boundaries, no smooth interpolation
- The instability problem: grow two trees from slightly different training sets — they look completely different
- Why single trees are rarely used in production: ensemble methods fix the variance problem

---

### Chapter 33: Ensemble Methods

**Purpose:** Build the intuition and implementation for ensemble methods — Random Forest and Gradient Boosting — the most consistently high-performing model families for tabular data.

**MOOC alignment:** "Ensemble of models" (Module 6)

#### 33.1 The Ensemble Intuition

- Wisdom of crowds: diverse, independent errors cancel out
- Bagging (Bootstrap Aggregating): train many models on bootstrap samples, average predictions
- Boosting: train models sequentially, each correcting the previous model's errors
- Why diversity matters: correlated models provide no benefit from ensembling

#### 33.2 Random Forest

- `RandomForestClassifier` and `RandomForestRegressor`
- Key hyperparameters: `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`
- Feature randomization: at each split, consider only a random subset of features — creates diversity
- Out-of-bag (OOB) error: free internal validation from bootstrap sampling
- Feature importance: mean decrease in impurity across all trees
- Permutation importance: a more reliable alternative to impurity-based importance

#### 33.3 Gradient Boosting

- The boosting principle: fit each new tree to the residuals of the previous ensemble
- `GradientBoostingClassifier` / `GradientBoostingRegressor`: scikit-learn's implementation
- `HistGradientBoostingClassifier` / `HistGradientBoostingRegressor`: faster, handles missing values natively
- Key hyperparameters: `n_estimators`, `learning_rate`, `max_depth`, `subsample`
- The learning rate vs. n_estimators tradeoff: smaller learning rate → more trees needed
- Early stopping to prevent overfitting

#### 33.4 Comparing Ensemble Methods

- Random Forest vs. Gradient Boosting: when to use each
- Training time: Random Forest is trivially parallelizable; Gradient Boosting is sequential
- Sensitivity to hyperparameters: Random Forest is more robust; Gradient Boosting is more sensitive
- Practical recommendation: start with Random Forest as a strong baseline, tune Gradient Boosting if needed
- XGBoost, LightGBM, CatBoost: brief overview and when they provide additional value

---

### Chapter 34: Evaluating Model Performance

**Purpose:** Select and correctly interpret evaluation metrics for both regression and classification, including imbalanced class scenarios.

**MOOC alignment:** "Evaluation of machine-learning models" (Module 7)

#### 34.1 Regression Metrics

- Mean Absolute Error (MAE): average absolute error — same units as target, robust to outliers
- Mean Squared Error (MSE) and Root MSE (RMSE): penalizes large errors more
- R² (coefficient of determination): fraction of variance explained — connection to Chapter 13
- Mean Absolute Percentage Error (MAPE): relative error — useful for scale-free comparison
- Choosing the right metric: MAE for robust evaluation, RMSE when large errors are especially costly

#### 34.2 Classification Metrics

- The confusion matrix: TP, FP, TN, FN — the foundation of all classification metrics
- Accuracy: proportion correct — misleading when classes are imbalanced
- Precision: TP / (TP + FP) — of all positives predicted, how many were correct?
- Recall (Sensitivity): TP / (TP + FN) — of all actual positives, how many were found?
- F1 score: harmonic mean of precision and recall — balanced metric
- The precision-recall tradeoff: adjusting the classification threshold
- AUC-ROC: ranking-based metric — probability that the model ranks a positive above a negative

#### 34.3 Handling Imbalanced Classes

- Why accuracy fails for imbalanced data: a 99% accurate model that predicts "no churn" for everyone
- Class weighting: `class_weight="balanced"` in most classifiers
- `balanced_accuracy_score`: accuracy normalized by class frequency
- Resampling strategies: SMOTE oversampling (brief introduction via `imbalanced-learn`)
- The churn prediction use case: false negatives (missed churners) are more costly than false positives

#### 34.4 The ROC Curve and Precision-Recall Curve

- Plotting the ROC curve with `RocCurveDisplay.from_estimator()`
- Interpreting the AUC: 0.5 = random, 1.0 = perfect, 0.8 = good for most business applications
- Plotting the Precision-Recall curve with `PrecisionRecallDisplay.from_estimator()`
- When to use PR curve instead of ROC: when the positive class is rare
- Selecting the operating threshold: matching business cost of false positives vs. false negatives

#### 34.5 Comparing Models Statistically

- Using cross-validation scores to compare two models
- The paired t-test for comparing CV scores (Chapter 12 connection)
- When differences in CV scores are statistically significant vs. practically meaningful
- The Friedman test and Nemenyi post-hoc for comparing multiple models across datasets
- Effect size as the complement to p-value: a significant difference in AUC of 0.001 is not meaningful

---

### Chapter 35: Feature Importance and Model Explainability

**Purpose:** Interpret model predictions at both the global level (which features matter overall?) and the local level (why did the model make this specific prediction?).

**MOOC alignment:** Partial coverage in MOOC; extended significantly for the analyst audience

#### 35.1 Why Explainability Matters for Analysts

- The black-box problem: high accuracy without understanding is incomplete analysis
- Regulatory requirements: GDPR right to explanation, credit decision fairness
- Business trust: stakeholders are more likely to act on a recommendation they understand
- Debugging: understanding what the model learned reveals data quality problems

#### 35.2 Impurity-Based Feature Importance

- How tree-based models compute feature importance: mean decrease in impurity across all splits
- Accessing importance: `model.feature_importances_`
- The cardinality bias: high-cardinality features are artificially favored
- Visualizing importance: sorted horizontal bar charts

#### 35.3 Permutation Importance

- The permutation importance concept: randomly shuffle one feature, measure the drop in score
- `permutation_importance()` in scikit-learn: reliable regardless of model type or feature cardinality
- Comparing permutation importance to impurity-based: when they agree and when they diverge
- Permutation importance on training data vs. test data: train → relevance learned; test → generalization

#### 35.4 SHAP Values

- The SHAP framework: assign each feature a contribution to each individual prediction
- SHAPley values from cooperative game theory: fair attribution across all feature combinations
- Installing and using `shap`: `pip install shap`
- Summary plot: global importance using all individual attributions
- Dependence plot: how one feature's SHAP values change across its range
- Waterfall plot: explaining one individual prediction — "why did the model predict churn for this customer?"
- Force plot: visualizing the push and pull of features on a single prediction
- SHAP for linear models: equivalent to standardized coefficients
- SHAP for tree models: TreeExplainer — fast and exact

#### 35.5 Partial Dependence Plots

- `PartialDependenceDisplay.from_estimator()`: how the model output changes as one feature varies
- The marginal effect: averaged over all other features
- Individual Conditional Expectation (ICE) plots: one line per observation — reveals heterogeneity

---

### Chapter 36: Putting It All Together — A Complete Modeling Project

**Purpose:** Build a complete, documented, end-to-end predictive modeling project from the Chapter 26 feature matrix through model deployment and stakeholder communication.

#### 36.1 The Customer Churn Prediction Problem

- Business framing: what does the model predict, who will use it, how will it change decisions?
- Success criteria: what AUC, precision, or recall threshold makes this model useful?
- The feature matrix from Chapter 26: revisiting the data, running final quality checks
- Class balance analysis: what proportion of customers churned? Implications for modeling choices

#### 36.2 The Modeling Pipeline

- Defining X (feature columns) and y (churn target)
- Stratified train-test split (80/20) with `random_state` for reproducibility
- The `ColumnTransformer`: separate preprocessing for numeric, categorical, and boolean features
- The full `Pipeline`: ColumnTransformer → model
- Baseline model: the `DummyClassifier` — what accuracy do we get without any learning?

#### 36.3 Model Comparison with Cross-Validation

- Comparing four models under the same pipeline and CV framework:
  - Logistic Regression (baseline linear)
  - Random Forest (ensemble — robust baseline)
  - Gradient Boosting (best performer for tabular data)
  - A null/dummy model (the true floor)
- `cross_validate()` with multiple metrics: AUC, F1, balanced accuracy
- Visualization: box plots of CV score distributions across models
- Selecting the best model based on AUC and business requirements

#### 36.4 Hyperparameter Tuning the Selected Model

- `RandomizedSearchCV` on the best model's key hyperparameters
- Nested cross-validation for honest performance estimation
- The best pipeline after tuning: one object that encodes all decisions made

#### 36.5 Final Evaluation on the Test Set

- Evaluating the tuned model on the held-out test set — once, at the very end
- Confusion matrix visualization with `ConfusionMatrixDisplay`
- ROC curve and AUC
- Precision-recall curve and threshold selection for the business use case
- Calibration plot: are the predicted probabilities trustworthy?

#### 36.6 Feature Importance and Business Interpretation

- Permutation importance for the final model
- SHAP summary plot: global feature contributions
- SHAP waterfall plot for three individual customers: one correctly predicted churner, one missed, one false positive
- Connecting feature importance back to the data preparation decisions in Chapters 21–26

#### 36.7 Model Persistence and Deployment

- Saving the model: `joblib.dump(pipeline, "churn_model.pkl")`
- Loading and using the saved model: `joblib.load("churn_model.pkl").predict_proba(X_new)`
- Prediction on new data: the complete inference pipeline in 5 lines of code
- Model versioning: saving metadata alongside the model (training date, feature list, CV score)
- Brief introduction to ML model monitoring: detecting when a deployed model degrades

#### 36.8 Communicating Results to Stakeholders

- The one-page model summary: what the model predicts, how well it performs, what it uses
- Framing AUC for a non-technical audience: "our model ranks 80% of churners above 80% of non-churners"
- The precision-recall tradeoff as a business decision: precision protects retention budget; recall protects revenue
- What the model cannot do: extrapolation, causation, demographic fairness
- The responsible AI note: what to monitor, what to retrain, when to retire

---

## Section 5 Capstone Project

**"End-to-End Predictive Analytics: From Business Question to Deployed Model"**

Students choose one of three business scenarios (provided datasets):

1. **Customer lifetime value prediction** (regression)
2. **Transaction fraud detection** (classification — severe class imbalance)
3. **Product demand forecasting** (time-series regression)

For their chosen scenario, students deliver a complete Jupyter Notebook with:

1. **Business framing:** problem statement, success criteria, evaluation metric choice and justification
2. **EDA:** full exploratory analysis using Chapter 10 and Chapter 14 techniques
3. **Pipeline:** complete `ColumnTransformer` + `Pipeline` with documented preprocessing decisions
4. **Model comparison:** at least three models evaluated under consistent cross-validation, with visualized score distributions
5. **Hyperparameter tuning:** `RandomizedSearchCV` with nested CV for the best model
6. **Final evaluation:** all relevant metrics on the held-out test set, with interpretations
7. **Explainability:** permutation importance and SHAP analysis with business-relevant interpretation
8. **Communication:** a one-page plain-language summary written for the business decision-maker

**Assessment:** Equal weight on technical correctness, interpretive quality, and communication clarity.

---

## Section 5 at a Glance

| Chapter | Core Topic | MOOC Module | Key Tools |
|---|---|---|---|
| 27 | ML concepts and the sklearn API | Intro | `fit`, `predict`, `score` |
| 28 | The modeling pipeline | Module 1 | `Pipeline`, `ColumnTransformer` |
| 29 | Model selection and validation | Module 2 | `cross_val_score`, `validation_curve` |
| 30 | Hyperparameter tuning | Module 3 | `GridSearchCV`, `RandomizedSearchCV` |
| 31 | Linear models | Module 4 | `Ridge`, `Lasso`, `LogisticRegression` |
| 32 | Decision trees | Module 5 | `DecisionTreeClassifier` |
| 33 | Ensemble methods | Module 6 | `RandomForestClassifier`, `HistGradientBoosting` |
| 34 | Evaluation metrics | Module 7 | `RocCurveDisplay`, confusion matrix |
| 35 | Feature importance and SHAP | Extended | `permutation_importance`, `shap` |
| 36 | Complete project | Capstone | All tools, `joblib` |

---

## Appendix F: scikit-learn API Quick Reference

*A one-page reference covering the most-used scikit-learn classes and functions, organized by task: preprocessing, model families, evaluation, and model selection.*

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
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
```

### F.3 Model Selection and Evaluation

```python
from sklearn.model_selection import (
    train_test_split, cross_val_score, cross_validate,
    GridSearchCV, RandomizedSearchCV, StratifiedKFold,
    validation_curve, learning_curve
)
from sklearn.metrics import (
    # Regression
    mean_absolute_error, mean_squared_error, r2_score,
    # Classification
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    # Display classes
    RocCurveDisplay, PrecisionRecallDisplay,
    ConfusionMatrixDisplay, PredictionErrorDisplay
)
```

### F.4 Feature Importance

```python
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import shap    # pip install shap
```

### F.5 Model Persistence

```python
import joblib
joblib.dump(model, "model.pkl")     # Save
model = joblib.load("model.pkl")     # Load
```

### F.6 The Universal Modeling Workflow

```python
# 1. Prepare
X = df[feature_columns]
y = df[target_column]

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Build pipeline
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
])
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model",        RandomForestClassifier(random_state=42)),
])

# 4. Cross-validate
cv_scores = cross_val_score(pipeline, X_train, y_train,
                             cv=5, scoring="roc_auc")
print(f"CV AUC: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# 5. Tune
param_grid = {"model__n_estimators": [100, 200], "model__max_depth": [3, 5, None]}
search     = GridSearchCV(pipeline, param_grid, cv=5, scoring="roc_auc")
search.fit(X_train, y_train)

# 6. Evaluate on test set (once, at the end)
test_auc = roc_auc_score(y_test, search.predict_proba(X_test)[:, 1])
print(f"Test AUC: {test_auc:.3f}")

# 7. Save
joblib.dump(search.best_estimator_, "final_model.pkl")
```

---

*Next: The Full Book is Complete*
