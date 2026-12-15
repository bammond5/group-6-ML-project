# group-6-ML-project

## Loan Forgiveness Predictor

This model is designed to predict the likelihood of an individual seeking government assistance in repaying their government-sponsored student loan. This is based on the data from the [National Graduates Survey](https://www150.statcan.gc.ca/n1/pub/81m0011x/81m0011x2019001-eng.htm).

## Source code

Scripts used for data exploration, initial model testing, hyperparameter tuning and evaluation of generalization error can be found in <code>/src</code>.

## Project workflow

1) <code> src/data_exploration_and_feature_engineering.ipynb </code> - Data exploration and feature engineering
2) <code> src/initial_model_evaluations.ipynb </code> - Initial model evaluations 
3) <code> src/hyperparams_tuning.ipynb </code> - Hyperparameter tuning of best performing models from initial tests
4) <code> src/assess_generalization_error.ipynb </code> - Evaluation of generalization using the test set

## Repository organization

```text
group-6-ML-project/
├── README.md
├── src/
  └── models/
├── figs/
├── docs/
└── data/
  ├── tuned_model_evals
  ├── model_pkls
  └── model_evals
```
