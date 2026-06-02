"""Evaluation metrics."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def compute_accuracy(predictions, labels):
    """
    Compute accuracy.

    Args:
        predictions: Predicted labels
        labels: True labels

    Returns:
        Accuracy score
    """
    return accuracy_score(labels, predictions)


def compute_f1(predictions, labels, average="weighted"):
    """
    Compute F1 score.

    Args:
        predictions: Predicted labels
        labels: True labels
        average: Averaging method

    Returns:
        F1 score
    """
    return f1_score(labels, predictions, average=average, zero_division=0)


def compute_rouge(predictions, references):
    """
    Compute ROUGE score for summarization.

    Args:
        predictions: Predicted summaries
        references: Reference summaries

    Returns:
        ROUGE scores
    """
    # Implementation placeholder
    pass
