# TODO - Machine Learning Project 2026

## Step 0 — Setup and Notebook Constraints

- [x] Verify that `seed = 2244493` is set and passed to all randomized estimators.
- [x] Verify dataset loading (`2000 × 16`, binary target `type`).
- [x] Rename the file exactly to `Alessio_Modonesi_2244493.ipynb` (otherwise 0 points).
- [ ] Set `see_info = False` in the loading cell before submission.
- [x] Do not modify the `DO NOT CHANGE!` cells and do not alter `X` or `Y` in place.

## Step 1 — Validation Strategy and Scaling (No Data Leakage)

- [ ] Set up Cross-Validation: `cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`.
- [ ] During CV on raw `X`, **always** wrap scaling and the model inside a `Pipeline([('scaler', StandardScaler()), ('model', model)])` to avoid *data leakage*.
- [ ] **Important for the final fit:** since the evaluation cell already applies `StandardScaler().fit(X)` to the test sets, the final `best_model` must be trained directly on `X_scaled` **without** a second `StandardScaler` inside it.

## Step 2 — Linear Models and Regularization (Ref. Lab 2, 3, 4)

- [ ] **Perceptron**: `SGDClassifier(loss='perceptron', learning_rate='constant', random_state=seed)`.
- [ ] **SGDClassifier**: test `loss='log_loss'` and `loss='hinge'` with `l2`, `l1`, and `elasticnet` regularization, varying `alpha`.
- [ ] **LogisticRegression**: test `l2`, `l1`, and `elasticnet` regularization with a grid on `C` (e.g., `[0.01, 0.1, 1, 10, 100]`).
- [ ] **Linear SVM**: `LinearSVC` or `SVC(kernel='linear')` with a grid on `C`.

## Step 3 — Non-Linear Support Vector Machines (Ref. Lab 7)

- [ ] **SVM with RBF kernel**: `SVC(kernel='rbf', random_state=seed)` with a grid on `C` (e.g., `[0.1, 1, 10, 100]`) and `gamma` (e.g., `['scale', 'auto', 0.01, 0.1, 1]`).
- [ ] *(Optional)* Test `SVC(kernel='poly', random_state=seed)` if execution time remains low.

## Step 4 — Decision Trees, Random Forests, and Boosting

- [ ] **DecisionTreeClassifier**: tune `max_depth`, criterion (`gini` / `entropy`), and pruning (`ccp_alpha`).
- [ ] **RandomForestClassifier**: tune `n_estimators`, `max_depth`, and `min_samples_split` (`n_jobs=-1`).
- [ ] **AdaBoostClassifier**: test with *decision stumps* / shallow trees as the base estimator, varying `n_estimators` and `learning_rate`.

## Step 5 — Neural Networks / MLP (Ref. Lab 5)

- [ ] **MLPClassifier**: use `max_iter=1500` (to ensure convergence as seen in Lab 5), `early_stopping=True`, and `random_state=seed`.
- [ ] Grid on `hidden_layer_sizes`: e.g., `(16,)`, `(32,)`, `(64,)`, `(32, 16)`.
- [ ] Grid on $L_2$ regularization `alpha`: e.g., `[1e-4, 1e-3, 1e-2, 1e-1]`.

## Step 6 — Clustering as Feature Engineering *(Optional)*

- [ ] Test `KMeans(random_state=seed)` (or `GaussianMixture`) inside a `Pipeline` to add centroid distances or membership probabilities as new features.
- [ ] Keep this step **only** if it concretely improves the Cross-Validation score.

## Step 7 — Automatic Selection, Export, and Final Verification

- [ ] Gather all models and parameter grids into an automatic search procedure (`GridSearchCV` on `cv`).
- [ ] **Automatically** select the model with the best mean CV score and refit it on `X_scaled` (no *hardcoding*), assigning it to `best_model`.
- [ ] Avoid `lambda` functions or unserializable local classes (for `pickle` compatibility).
- [ ] Remove all unnecessary `print()` statements, leaving only the final explanation.
- [ ] Write the final **Explanation** (maximum **200 words**), including the AI usage disclosure.
- [ ] Run *Restart & Run All* from scratch and verify that:
  - total execution time is well under 2 hours;
  - the `DO NOT CHANGE!` save/evaluation cell runs without errors;
  - the final file is saved as `Alessio_Modonesi_2244493.ipynb`.
