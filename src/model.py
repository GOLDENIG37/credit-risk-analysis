"""
model.py
--------
Baseline model training and evaluation for credit risk.
Designed to be extended — swap out the estimator and the pipeline handles the rest.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix, roc_curve
)


def build_pipeline(estimator=None, random_state: int = 42) -> Pipeline:
    """
    Build a preprocessing + model pipeline.
    Defaults to Logistic Regression. Pass any sklearn-compatible estimator to swap.
    """
    if estimator is None:
        estimator = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight='balanced'
        )
    return Pipeline([
        ('scaler', StandardScaler()),
        ('clf', estimator)
    ])


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """
    Run predictions and return a metrics dictionary.
    Prints a formatted summary to stdout.
    """
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob),
        'avg_precision': average_precision_score(y_test, y_prob),
    }

    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"Avg Prec : {metrics['avg_precision']:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=['No Default', 'Default']))

    return metrics


def cross_validate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series,
                   n_splits: int = 5, random_state: int = 42) -> np.ndarray:
    """Run stratified k-fold cross-validation and return fold AUC scores."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    print(f"{n_splits}-Fold CV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


def plot_roc(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series,
             label: str = 'Model', ax=None) -> None:
    """Plot the ROC curve for a fitted pipeline."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    ax.plot(fpr, tpr, linewidth=2, label=f'{label} (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()


def summary_table(results: dict) -> None:
    """Print a clean comparison table of all model results."""
    import pandas as pd
    rows = []
    for name, r in results.items():
        rows.append({'Model': name, 'Accuracy': round(r['accuracy'], 4),
                     'ROC-AUC': round(r['roc_auc'], 4)})
    print(pd.DataFrame(rows).to_string(index=False))
