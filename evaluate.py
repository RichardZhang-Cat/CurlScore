"""Evaluation metrics for OOD detection.

Convention throughout: a higher score means more out-of-distribution, so in-distribution inputs
carry label 0 and out-of-distribution inputs carry label 1.
"""
import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(id_scores, ood_scores):
    """Area under the ROC curve, with out-of-distribution as the positive class."""
    id_scores = np.asarray(id_scores)
    ood_scores = np.asarray(ood_scores)
    y = np.r_[np.zeros(len(id_scores)), np.ones(len(ood_scores))]
    return float(roc_auc_score(y, np.r_[id_scores, ood_scores]))


def fpr95(id_scores, ood_scores):
    """False positive rate at 95% true positive rate.

    NOTE ON THE CONVENTION. This puts *out-of-distribution* inputs in the positive class: the
    threshold is placed at the 5th percentile of the OOD scores, so that 95% of OOD inputs lie
    above it, and the value returned is the fraction of in-distribution inputs that also lie above
    it. Part of the OOD literature instead puts in-distribution inputs in the positive class,
    which yields a different number. The two are not interchangeable, and values produced here
    should only be compared against other values produced under this same definition.
    """
    id_scores = np.asarray(id_scores)
    ood_scores = np.asarray(ood_scores)
    thr = np.percentile(ood_scores, 5.0)
    return float(np.mean(id_scores >= thr))
