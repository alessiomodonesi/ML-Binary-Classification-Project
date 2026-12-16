# TODO

## Step 0 – Environment and template

[x] Create the conda env from `environment.yaml`, open the notebook from `project/`, run it top to bottom as is. Confirm `seed` and that the eval cell writes `best_model.pkl`.

## Step 1 – Split and standardize without touching `X`

[x] `X_scaled = StandardScaler().fit_transform(X)` on a copy (done). Everything CV-related uses `StratifiedKFold(5, shuffle=True, random_state=seed)`. For honest selection inside CV, wrap `Pipeline([StandardScaler(), model])`; for the final fit, fit the chosen model on `X_scaled` (no scaler in the saved `best_model`, unless it has other steps, otherwise the eval cell scales twice).

## Step 2 – Linear baselines

[ ] `Perceptron`, `LogisticRegression` (L2, sweep `C` in a small grid: `0.01–100`), SVM linear. This gives the reference accuracy and a sanity check.

## Step 3 – Regularization / feature work

[ ] Ridge/Lasso-style penalty on the classifier, plus optional feature selection. Only keep this if it beats the plain linear baseline; with 16 features there is not much to cut.

## Step 4 – Kernel SVM (lab 7)

[ ] RBF `SVC`, coarse grid on `C × gamma` (e.g. `5×5`, CV on the same folds). This is usually where the biggest jump happens on this kind of data.

## Step 5 – Tree-based models and ensembles (lab 8)

[ ] `DecisionTreeClassifier`: tune `max_depth`, `min_samples_leaf`, `ccp_alpha` (pruning), `criterion`. Unpruned trees overfit: compare CV score with training score.
[ ] `RandomForestClassifier`: tune `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`; always pass `random_state=seed`, `n_jobs=-1`. Feature importances only if they help selection.
[ ] Boosting (if covered in the labs, e.g. `AdaBoostClassifier`): tune `n_estimators`, `learning_rate`; default base is a depth-1 stump. Do not use `GradientBoosting`/`XGBoost` unless they appear in the labs.
[ ] Keep only the tree/ensemble candidates that are competitive with kernel SVM on CV, to stay well inside the 2-hour limit.

## Step 6 – Neural networks (lab 5)

[ ] `MLPClassifier`: 1 and 2 hidden layers (e.g. `16/32/64`), `alpha` grid, `max_iter` high enough, fixed `seed`. Use `early_stopping=True` during search to keep the 2-hour budget. Skip Lab 6 (CNNs) — tabular data, no images.

## Step 7 – Clustering (lab 9)

[ ] Clustering is unsupervised: it cannot predict `type` directly. Use it only for exploration or as extra features inside a `Pipeline` (e.g. `KMeans` cluster distance/one-hot via a transformer fitted on `X_scaled`). Add it to the candidate list only if CV shows an improvement; it must be inside `best_model` so it is applied to test data too.

## Step 8 – Automatic selection and final model

[ ] Put every candidate (model + hyperparameter grid) in one list, score all of them with the same CV folds, pick the best mean, refit on all `X_scaled`, and assign to `best_model`. The selection code, not a literal, produces it. Keep the CV score table for the report.

## Step 9 – Clean submission

[ ] Set `see_info = False` in the loading cell; remove every `print()` except the explanation.
[ ] Make sure every estimator uses `random_state=seed` (and `np.random.seed(seed)` is already set).
[ ] Restart kernel and run all cells: the sample evaluation cell must print a test score and write `best_model.pkl` (no `lambda` inside it).
[ ] Check total runtime is well under 2 hours on a clean run.
[ ] Write the ≤200-word explanation, including AI-tool disclosure.
