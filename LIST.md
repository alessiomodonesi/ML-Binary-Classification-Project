# List of Algorithms and Techniques - Machine Learning Project 2026

## Linear Models and Basic Classifiers

* **Perceptron** (basic algorithm and `sklearn.linear_model.Perceptron`, including `SGDClassifier(loss='perceptron')`)
* **Linear Regression / Least Squares** (normal equations, SVD, pseudoinverse, minimum norm solution, polynomial feature expansion)
* **Logistic Regression** (binary and multiclass classification, probability estimation, and cross-entropy loss)
* **Halfspaces** (linear classifiers with 0-1 loss)

## Optimization and Training

* **Gradient Descent (GD)** and **Stochastic Gradient Descent (SGD)** (including the random permutation per epoch variant and `SGDClassifier` with different losses such as `log_loss` and `hinge`)
* **Subgradient Descent**
* **Backpropagation** (forward and backward propagation for neural networks)
* **ADAM** (SGD variant mentioned for CNNs / Deep Learning)

## Regularization, Feature Selection, and Overfitting Prevention

* **Regularized Loss Minimization (RLM)**
* **Ridge Regression** ($L_2$ regularization)
* **Lasso** ($L_1$ regularization and feature selection via sparsity)
* **ElasticNet** (combination of $L_1$ and $L_2$ regularization)
* **Feature Scaling / Standardization** (`StandardScaler`) and condition number analysis
* **Feature Expansion** (e.g., polynomial features)
* **Dropout**, **Early Stopping**, and **Data Augmentation** (for neural networks)

## Support Vector Machines (SVM) and Kernel Methods

* **Linear SVM** (`LinearSVC` / `SVC(kernel='linear')`)
* **Kernel SVM** (e.g., `SVC` with `rbf`, `poly` kernels, etc., for non-linearly separable data)

## Neural Networks and Deep Learning

* **Multilayer Perceptron (MLP)** (`MLPClassifier`, with tuning on number of layers/nodes, solvers such as `lbfgs` or Adam, `max_iter`, and regularization `alpha`)
* **Convolutional Neural Networks (CNN)** (hierarchical architectures inspired by LeNet-5, covered in Lab 6 in PyTorch)

## Decision Trees, Ensembles, and Boosting

* **Decision Trees** (greedy ID3 algorithm, criteria based on empirical error, Information Gain, and Gini Index; threshold rules for continuous features)
* **Pruning** (bottom-up node replacement to control tree complexity, e.g., `ccp_alpha`)
* **Random Forests** (ensemble of randomized trees + majority vote)
* **AdaBoost** (boosting of *weak learners*, e.g., *decision stumps*, via sample reweighting and weighted majority vote)

## Unsupervised Learning (Clustering)

* **k-Means / Lloyd's Algorithm** (*hard* cluster assignment)
* **Gaussian Mixture Models (GMM)** with the **Expectation-Maximization (EM)** algorithm (*soft* assignment $w_{ij}$, estimation of weights $\pi_j$ and covariances $\Sigma_j$)

## Model Evaluation and Selection

* **Empirical Risk Minimization (ERM)** and **Maximum Likelihood**
* **Train / Validation / Test split**
* **k-Fold Cross Validation** and **Leave-One-Out Cross Validation**
* **Learning curves**, **Model-selection curves**, and **Bias-Variance / Bias-Complexity trade-off**
