
import os
import pickle
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate


def evaluate_model(
    clf,
    model_name,
    dataset,
    data_path="../../data",
    output_path="../model_evals",
    n_splits=5,
    random_state=42,
    scoring=None
):
    """
    Evaluate a classification model using stratified cross-validation.

    Saves:
        - Cross-validation metrics CSV
        - Feature importance CSV (if supported by the classifier)

    Parameters:
        clf: Scikit-learn classifier
        model_name: Name of the model
        data_path: Directory containing X_train.pkl and y_train.pkl
        output_path: Directory for output CSV files
        n_splits: Number of CV folds
        random_state: Random seed
        scoring: List of sklearn scoring metrics
    """

    # Default evaluation metrics
    if scoring is None:
        scoring = [
            "accuracy",
            "recall",
            "precision",
            "f1",
            "balanced_accuracy"
        ]

    # Create output directory
    os.makedirs(output_path, exist_ok=True)

    # load data to retrieve column names
    data = pd.read_csv(dataset,index_col=None)

    # Load training data
    with open(os.path.join(data_path, "X_train.pkl"), "rb") as f:
        X_train = pickle.load(f)

    with open(os.path.join(data_path, "y_train.pkl"), "rb") as f:
        y_train = pickle.load(f)

    # Cross-validation
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    scores = cross_validate(
        clf,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    # Create metrics DataFrame
    metrics = pd.DataFrame({
        "Metric": [metric.replace("test_", "") for metric in scores
                   if metric.startswith("test_")],
        "Mean": [scores[metric].mean() for metric in scores
                 if metric.startswith("test_")],
        "Std": [scores[metric].std() for metric in scores
                if metric.startswith("test_")]
    })

    for metric in scores:
        if metric.startswith("test_"):
            print(
                metric,
                scores[metric].mean(),
                scores[metric].std()
            )

    # Save metrics
    metrics.to_csv(
        os.path.join(output_path, f"{model_name}_metrics.csv"),
        index=False
    )

    # Feature importance
    fitted_clf = clone(clf)
    fitted_clf.fit(X_train, y_train)

    if hasattr(fitted_clf, "feature_importances_"):
        importances = fitted_clf.feature_importances_

    elif hasattr(fitted_clf, "coef_"):
        importances = fitted_clf.coef_

        # Handle binary or multiclass coefficient arrays
        if importances.ndim == 2:
            importances = abs(importances).mean(axis=0)
        else:
            importances = abs(importances)

    else:
        importances = None

    if importances is not None:

        importance_df = pd.DataFrame({
            "Feature": data.drop(columns=["TARGET"]).columns,
            "Importance": importances
        }).sort_values(
            by="Importance",
            ascending=False
        )

        importance_df.to_csv(
            os.path.join(output_path, f"{model_name}_feature_importance.csv"),
            index=False
        )

    print(f"Evaluation completed for {model_name}")
    print(f"Metrics saved to {output_path}")
