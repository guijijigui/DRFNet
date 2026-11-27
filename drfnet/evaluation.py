"""Computational kernels for the DRFNet research implementation."""


from __future__ import annotations
from typing import Any
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score
from .common import LABELS


def normalize_probabilities(values: np.ndarray) -> np.ndarray:
    probabilities = np.clip(np.asarray(values, dtype=np.float64), 1e-12, 1.0)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def top_label_ece(y: np.ndarray, probabilities: np.ndarray, bins: int) -> tuple[float, list[dict[str, Any]]]:
    confidence = probabilities.max(axis=1)
    prediction = probabilities.argmax(axis=1)
    correct = prediction == y
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    ece = 0.0
    rows: list[dict[str, Any]] = []
    for index in range(int(bins)):
        (lower, upper) = (float(edges[index]), float(edges[index + 1]))
        mask = (confidence >= lower) & (confidence <= upper if index == int(bins) - 1 else confidence < upper)
        count = int(mask.sum())
        mean_confidence = float(confidence[mask].mean()) if count else None
        observed_accuracy = float(correct[mask].mean()) if count else None
        if count:
            ece += count / len(y) * abs(float(mean_confidence) - float(observed_accuracy))
        rows.append({'bin': index + 1, 'lower': lower, 'upper': upper, 'n': count, 'mean_confidence': mean_confidence, 'observed_accuracy': observed_accuracy})
    return (float(ece), rows)


def metric_summary(y: np.ndarray, probabilities: np.ndarray, labels: list[str], ece_bins: int) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    probabilities = normalize_probabilities(probabilities)
    if probabilities.shape != (len(y), len(labels)):
        raise ValueError(f'Probability shape mismatch: {probabilities.shape}')
    prediction = probabilities.argmax(axis=1)
    matrix = confusion_matrix(y, prediction, labels=np.arange(len(labels)))
    one_hot = np.eye(len(labels), dtype=float)[y]
    per_class: dict[str, dict[str, Any]] = {}
    for (class_index, label) in enumerate(labels):
        positive = y == class_index
        predicted_positive = prediction == class_index
        tp = int(np.sum(positive & predicted_positive))
        fn = int(np.sum(positive & ~predicted_positive))
        fp = int(np.sum(~positive & predicted_positive))
        tn = int(np.sum(~positive & ~predicted_positive))
        per_class[label] = {'n_true': int(positive.sum()), 'n_predicted': int(predicted_positive.sum()), 'sensitivity': float(tp / (tp + fn)) if tp + fn else None, 'specificity': float(tn / (tn + fp)) if tn + fp else None, 'ppv': float(tp / (tp + fp)) if tp + fp else None, 'npv': float(tn / (tn + fn)) if tn + fn else None, 'ovr_auc': float(roc_auc_score(positive.astype(int), probabilities[:, class_index])), 'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn}
    (ece, calibration_bins) = top_label_ece(y, probabilities, ece_bins)
    return {'n': int(len(y)), 'accuracy': float(accuracy_score(y, prediction)), 'balanced_accuracy': float(balanced_accuracy_score(y, prediction)), 'macro_f1': float(f1_score(y, prediction, average='macro')), 'macro_ovr_auc': float(roc_auc_score(y, probabilities, multi_class='ovr', average='macro')), 'log_loss': float(log_loss(y, probabilities, labels=np.arange(len(labels)))), 'multiclass_brier': float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))), 'top_label_ece': ece, 'mean_confidence': float(probabilities.max(axis=1).mean()), 'confusion_matrix': matrix.tolist(), 'confusion_matrix_order': labels, 'per_class': per_class, 'calibration_bins': calibration_bins}


def _scalar_metric_values(summary: dict[str, Any], labels: list[str]) -> dict[str, float]:
    values = {key: float(summary[key]) for key in ('accuracy', 'balanced_accuracy', 'macro_f1', 'macro_ovr_auc', 'log_loss', 'multiclass_brier', 'top_label_ece')}
    for label in labels:
        for key in ('sensitivity', 'specificity', 'ppv', 'npv', 'ovr_auc'):
            value = summary['per_class'][label][key]
            values[f'{label}_{key}'] = np.nan if value is None else float(value)
    return values


def stratified_bootstrap(y: np.ndarray, probabilities: np.ndarray, labels: list[str], ece_bins: int, reps: int, seed: int) -> dict[str, Any]:
    y = np.asarray(y, dtype=np.int64)
    groups = [np.flatnonzero(y == index) for index in range(len(labels))]
    if any((len(group) == 0 for group in groups)):
        raise ValueError('Every class must be represented in a bootstrap cohort')
    point = metric_summary(y, probabilities, labels, ece_bins)
    point_scalars = _scalar_metric_values(point, labels)
    samples = {name: np.empty(int(reps), dtype=np.float64) for name in point_scalars}
    rng = np.random.default_rng(int(seed))
    for rep in range(int(reps)):
        indices = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        values = _scalar_metric_values(metric_summary(y[indices], probabilities[indices], labels, ece_bins), labels)
        for (name, value) in values.items():
            samples[name][rep] = value
    intervals: dict[str, Any] = {}
    for (name, values) in samples.items():
        finite = values[np.isfinite(values)]
        intervals[name] = {'estimate': float(point_scalars[name]) if np.isfinite(point_scalars[name]) else None, 'ci95': [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))] if len(finite) else [None, None], 'valid_replicates': int(len(finite))}
    return {'method': 'patient-level class-stratified nonparametric percentile bootstrap', 'repetitions': int(reps), 'seed': int(seed), 'intervals': intervals}
