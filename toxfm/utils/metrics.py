import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)


def compute_metrics(pred):
    """Compute evaluation metrics - following cv_5fold_final.py"""
    predictions, labels = pred

    # predictions is the probability of the positive class (1D array)
    if isinstance(predictions, np.ndarray) and predictions.ndim == 2:
        # If it is a 2D array, take the positive class probability
        probs = predictions[:, 1]
    else:
        probs = predictions

    # Convert to classes using threshold 0.5
    pred_classes = (probs > 0.5).astype(int)

    # Compute AUC
    try:
        auc = roc_auc_score(labels, probs)
    except:
        auc = 0.5

    # Compute AUPR
    try:
        aupr = average_precision_score(labels, probs)
    except:
        aupr = 0.0

    # Compute other metrics
    accuracy = accuracy_score(labels, pred_classes)
    precision = precision_score(labels, pred_classes, average='binary', zero_division=0)
    recall = recall_score(labels, pred_classes, average='binary', zero_division=0)
    f1 = f1_score(labels, pred_classes, average='binary', zero_division=0)

    # Compute specificity
    tn = np.sum((pred_classes == 0) & (labels == 0))
    fp = np.sum((pred_classes == 1) & (labels == 0))
    if (tn + fp) > 0:
        specificity = tn / (tn + fp)
    else:
        specificity = 0.0

    # Balanced accuracy
    balance_acc = (recall + specificity) / 2.0

    return {
        'auc': auc,
        'aupr': aupr,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,
        'balance_acc': balance_acc,
        'f1': f1
    }


