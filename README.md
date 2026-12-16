# Machine Learning – Binary Classification Project

Final project for the **Machine Learning** course (A.Y. 2026/2027).

The task is to build a binary classifier on a biological dataset with 16 numerical
features. The final model is chosen automatically through model selection and
hyperparameter tuning, trained on standardized data, and must be saved in the
variable `best_model` for evaluation on unseen test sets.

## Repository structure

```text
.
├── docs/                                   Course material (grading rules)
└── project/
    ├── README.md                           Original assignment notes
    ├── environment.yaml                    Conda environment (Python 3.12, scikit-learn, pandas, numpy)
    ├── Alessio_Modonesi_2244493.ipynb      Main notebook: training, model selection, evaluation
    ├── train/train_set.csv                 Training and validation data
    └── test/test_set_sample.csv            Small sample test set
```

## Setup

Create and activate the conda environment:

```bash
conda env create -f project/environment.yaml
conda activate ml_project
```

Only the packages already included in the environment can be used.

## Usage

Open the notebook from the `project/` directory so the relative data paths resolve:

```bash
jupyter lab project/Alessio_Modonesi_2244493.ipynb
```

Run all cells to train and select the model, then evaluate it. The selected model
is serialized to `best_model.pkl`.

## Evaluation

Each test set is standardized with a `StandardScaler` fitted on the training data,
then scored with `best_model.score`. Any preprocessing must therefore be part of
`best_model` (for example through a scikit-learn `Pipeline`).

## License

Released under the MIT License. See [LICENSE.md](LICENSE.md).
