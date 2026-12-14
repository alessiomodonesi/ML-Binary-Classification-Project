# Introduction

This README file describes the content and structure of the files for the ML-26/27 project.

# Files

The project directory contains the following files:
1) `README.md`: this file;
2) `environment.yaml`: configuration file to create the conda environment to be used to run the project. This conda environment will be used also to test your model. Therefore, you cannot install any other package, use only the packages already installed in the conda environment;
3) `project_studs.ipynb`: jupyter notebook containing the project to complete.
4) `train/train_set.csv`: file containing data to be used for training and validating your models;
5) `test/test_set_sample.csv`: file containing an example of test set with a few samples, just to make the test section of your notebook correctly run.

# Conda Environment

To create the conda environment from the configuration file `environment.yaml`, run:
```
conda env create -f environment.yaml
```
To activate the environment, run:
```
conda activate ml_project
```
To deactivate the environment, run:
```
conda deactivate
```
