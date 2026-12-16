"""Churn model pipeline (ECON 5200 PS5)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


def build_pipeline(*args, **kwargs):
    """Return the pipeline, with every preprocessing step fitted inside the CV folds."""
    numeric = ['tenure', 'usage', 'complaints', 'monthly_fee']
    categorical = ['segment']

    prep = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'),
                              StandardScaler()), numeric),
        ('cat', OneHotEncoder(handle_unknown='ignore',
                              sparse_output=False), categorical)
    ])

    return Pipeline([
        ('prep', prep),
        ('model', LogisticRegression(C=1.0, max_iter=1000))
    ])


def evaluate(model, X, y):
    """Return the metric set, calibration included."""
    y = np.asarray(y)
    p = model.predict_proba(X)[:, 1]
    pred = p >= 0.5

    # Expected calibration error
    bins = np.minimum(np.floor(p * 10).astype(int), 9)
    ece = 0.0

    for b in range(10):
        mask = bins == b
        if np.any(mask):
            gap = abs(y[mask].mean() - p[mask].mean())
            ece += mask.mean() * gap

    # Top-decile lift
    order = np.argsort(-p, kind='stable')
    k = round(0.1 * len(y))
    lift = y[order[:k]].mean() / y.mean()

    return {
        'Accuracy': metrics.accuracy_score(y, pred),
        'Precision': metrics.precision_score(y, pred),
        'Recall': metrics.recall_score(y, pred),
        'F1': metrics.f1_score(y, pred),
        'ROC AUC': metrics.roc_auc_score(y, p),
        'Average Precision': metrics.average_precision_score(y, p),
        'Brier Score': metrics.brier_score_loss(y, p),
        'Mean Predicted': p.mean(),
        'Observed Rate': y.mean(),
        'ECE': ece,
        'Top Decile Lift': lift
    }


def targeting_value(model, X, y, cost, depth, save_rate):
    """Return the expected retained revenue from targeting the top `depth` share,
    when the discount keeps a `save_rate` share of the targeted customers who would churn."""
    
    p = model.predict_proba(X)[:, 1]
    order = np.argsort(-p, kind='stable')
    k = round(depth * len(X))

    targeted = X.iloc[order[:k]].copy()
    targeted['churn'] = np.asarray(y)[order[:k]]
    untreated = targeted[targeted['discount'] == 0]

    revenue_at_risk = (untreated['monthly_fee'] * untreated['churn']).mean() * k

    retained = save_rate * revenue_at_risk
    total_cost = cost * k

    return retained - total_cost


if __name__ == "__main__":
    ...   # end to end, with an assertion that fails if preprocessing leaks across the split
