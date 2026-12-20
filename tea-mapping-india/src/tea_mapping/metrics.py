import numpy as np


def balanced_accuracy(y_true, y_pred):
    """Mean of tea recall and non-tea recall; NaN if one class is missing."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    pos, neg = y_true == 1, y_true == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return np.nan
    return 0.5 * ((y_pred[pos] == 1).mean() + (y_pred[neg] == 0).mean())


def recalls(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    pos, neg = y_true == 1, y_true == 0
    tea = (y_pred[pos] == 1).mean() if pos.any() else np.nan
    non = (y_pred[neg] == 0).mean() if neg.any() else np.nan
    return tea, non
