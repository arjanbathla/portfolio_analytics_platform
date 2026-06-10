import numpy as np
from sklearn.metrics import (r2_score, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support,
                             average_precision_score, precision_recall_curve)

def mae(y_true, y_pred):
    return float(mean_absolute_error(y_true, y_pred))

def regression_report(y_true, y_pred):
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }

def classification_report_pr(y_true, y_proba, threshold=0.5):
    y_pred = (y_proba >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_proba)
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "positive_rate": float(np.mean(y_true)),
        "pr_curve": {"precision": prec_curve.tolist(), "recall": rec_curve.tolist()},
    }
