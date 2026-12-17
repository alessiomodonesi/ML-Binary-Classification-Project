# TODO List — Machine Learning Project 2026

**Student ID / Seed:** `2244493`

**Submission filename:** `FirstName_LastName_ID_number.ipynb`

**Dataset:** Binary classification, 2000 samples, 16 features (`F1`–`F16`), target `type`

## Step 0 — Setup and Notebook Constraints

- [x] Verify `seed = 2244493` is set correctly.

- [x] Verify dataset loading and structure (2000 × 16, target `type`).

- [x] Rename the notebook exactly to `Alessio_Modonesi_2244493.ipynb` (otherwise 0 points).

- [ ] Ensure `see_info = False` is set in the loading cell before submission.

- [x] Do not modify the final `DO NOT CHANGE!` cell (it uses `StandardScaler().fit(X)` on `X_test` and saves `best_model` with `pickle`).

## Step 1 — Preprocessing and Validation Strategy

- [x] Analyze the behavior of `StandardScaler` relative to the final evaluation cell.

- [ ] Set up Cross-Validation: `cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`.

- [ ] During CV on raw `X`, **always** use `Pipeline([('scaler', StandardScaler()), ('model', model)])` to avoid *data leakage*.

- [ ] For the final fit of the winning model, train directly on `X_scaled` (do not include a second `StandardScaler` inside `best_model`, otherwise it will scale twice during testing).

## Step 2 — Linear Models (Ref. Lab 2 and Lab 3)

- [ ] `Perceptron` (wrapper of `SGDClassifier` with `loss='perceptron'`, `learning_rate='constant'`, `random_state=seed`).

- [ ] `SGDClassifier` with `loss='log_loss'` and `loss='hinge'`, testing `l2`, `l1`, `elasticnet` regularization and various `alpha` values (`random_state=seed`).

- [ ] `LogisticRegression` with L2 and L1/ElasticNet regularization and grid on `C` (e.g., `[0.01, 0.1, 1, 10, 100]`, `random_state=seed`).

- [ ] `LinearSVC` / `SVC(kernel='linear')` with grid on `C` (`random_state=seed`).

## Step 3 — Regularization and Feature Scaling

- [ ] Check the impact of scaling on the condition number and convergence of linear/SGD models (as seen in Labs 2 and 3).

- [ ] Compare the CV results of all regularized linear models on the same `StratifiedKFold(5)`.

## Step 4 — Kernel SVM

- [ ] `SVC(kernel='rbf', random_state=seed)` with grid on `C` and `gamma` (e.g., `C` in `[0.1, 1, 10, 100]`, `gamma` in `['scale', 'auto', 0.01, 0.1, 1]`).

- [ ] Optionally test `kernel='poly'` if execution time remains low.

## Step 5 — Decision Trees and Ensembles

- [ ] `DecisionTreeClassifier(random_state=seed)` with tuning on `max_depth` and `ccp_alpha` pruning.

- [ ] `RandomForestClassifier(random_state=seed, n_jobs=-1)` with tuning on `n_estimators`, `max_depth`, `min_samples_split`.

- [ ] `AdaBoostClassifier(random_state=seed)` (if covered in the course syllabus).

## Step 6 — Neural Networks (MLP)

- [ ] `MLPClassifier(random_state=seed, max_iter=1000, early_stopping=True)`.

- [ ] Grid on `hidden_layer_sizes`: `(16,)`, `(32,)`, `(64,)`, `(32, 16)`.

- [ ] Grid on L2 regularization `alpha` (e.g., `[1e-4, 1e-3, 1e-2, 1e-1]`).

## Step 7 — Clustering as Feature Engineering (Optional)

- [ ] Test `KMeans(random_state=seed)` to add cluster distance features / labels inside a `Pipeline`.

- [ ] Keep this step **only** if it actually improves the Cross-Validation score.

## Step 8 — Automatic Selection, Export, and Final Verification

- [ ] Gather all models and their respective grids into a single search structure (`GridSearchCV` on `cv`).

- [ ] **Automatically** select the model with the best mean CV score and assign it to `best_model` (no hardcoded values).

- [ ] Avoid `lambda` functions or unserializable local classes (for `pickle` compatibility).

- [ ] Verify that `seed = 2244493` is passed to all randomized estimators.

- [ ] Remove all unnecessary `print()` statements, leaving only the final explanation.

- [ ] Write the final explanation (maximum **200 words**), including the AI usage disclosure.

- [ ] Perform *Restart & Run All* from scratch and verify that:

  * total execution time is well under 2 hours;

  * there are no errors in the `DO NOT CHANGE!` cell;

  * the final file is saved as `Name_Surname_2244493.ipynb`.
