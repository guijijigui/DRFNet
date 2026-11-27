"""Computational kernels for the DRFNet research implementation."""


from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from .common import metric_summary


def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probabilities, dtype=float), 1e-12, 1.0)
    return clipped / clipped.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class CalibrationSpec:
    kind: str
    value: float = 0.0

    @property
    def name(self) -> str:
        return self.kind if self.kind == 'identity' else f'{self.kind}_{self.value:g}'


def fit_calibrator(spec: CalibrationSpec, probabilities: np.ndarray, y: np.ndarray, seed: int) -> Any:
    p = normalize_probabilities(probabilities)
    logp = np.log(p)
    if spec.kind == 'identity':
        return None
    if spec.kind == 'temperature':
        result = minimize(lambda x: float(np.mean(logsumexp(logp / np.exp(x[0]), axis=1) - (logp / np.exp(x[0]))[np.arange(len(y)), y])), np.zeros(1), method='L-BFGS-B', bounds=[(-3.0, 3.0)])
        if not result.success:
            raise RuntimeError(f'Temperature fit failed: {result.message}')
        return float(np.exp(result.x[0]))
    if spec.kind == 'vector':
        ridge = spec.value

        def objective(theta: np.ndarray) -> float:
            scale = theta[:3]
            intercept = theta[3:] - np.mean(theta[3:])
            logits = logp * scale + intercept
            ce = np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y])
            penalty = ridge * (np.square(scale - 1.0).sum() + np.square(intercept).sum()) / len(y)
            return float(ce + penalty)
        result = minimize(objective, np.r_[np.ones(3), np.zeros(3)], method='L-BFGS-B')
        if not result.success:
            raise RuntimeError(f'Vector scaling fit failed: {result.message}')
        return result.x
    if spec.kind == 'dirichlet':
        model = LogisticRegression(C=spec.value, solver='lbfgs', max_iter=2000, random_state=seed)
        model.fit(logp, y)
        return model
    raise ValueError(spec)


def predict_calibrator(spec: CalibrationSpec, model: Any, probabilities: np.ndarray) -> np.ndarray:
    p = normalize_probabilities(probabilities)
    if spec.kind == 'identity':
        return p
    logp = np.log(p)
    if spec.kind == 'temperature':
        logits = logp / model
    elif spec.kind == 'vector':
        scale = model[:3]
        intercept = model[3:] - np.mean(model[3:])
        logits = logp * scale + intercept
    elif spec.kind == 'dirichlet':
        return normalize_probabilities(model.predict_proba(logp))
    else:
        raise ValueError(spec)
    logits -= logsumexp(logits, axis=1, keepdims=True)
    return np.exp(logits)


@dataclass(frozen=True)
class FusionSpec:
    kind: str
    value: Any = None

    @property
    def name(self) -> str:
        if self.kind == 'equal':
            return 'equal_average'
        if self.kind == 'convex':
            return 'convex_' + '_'.join((f'{v:.1f}' for v in self.value))
        (c, weight) = self.value
        return f"stack_lr_C{c:g}_{weight or 'plain'}"


def fusion_features(cube: np.ndarray) -> np.ndarray:
    p = normalize_probabilities(cube.reshape(-1, 3)).reshape(cube.shape)
    reference = np.log(p[:, :, 1:2])
    return np.concatenate([np.log(p[:, :, 0:1]) - reference, np.log(p[:, :, 2:3]) - reference], axis=2).reshape(len(cube), -1)


def fit_fusion(spec: FusionSpec, cube: np.ndarray, y: np.ndarray, seed: int) -> Any:
    if spec.kind in ('equal', 'convex'):
        return None
    (c, class_weight) = spec.value
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, solver='lbfgs', max_iter=2000, class_weight=class_weight, random_state=seed))
    model.fit(fusion_features(cube), y)
    return model


def predict_fusion(spec: FusionSpec, model: Any, cube: np.ndarray) -> np.ndarray:
    if spec.kind == 'equal':
        return normalize_probabilities(cube.mean(axis=1))
    if spec.kind == 'convex':
        weights = np.asarray(spec.value, dtype=float)
        return normalize_probabilities(np.einsum('nmc,m->nc', cube, weights))
    return normalize_probabilities(model.predict_proba(fusion_features(cube)))


def paired_bootstrap(y: np.ndarray, baseline: np.ndarray, candidates: dict[str, np.ndarray], reps: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(y == cls) for cls in range(3)]
    metric_names = ('accuracy', 'balanced_accuracy', 'macro_f1', 'macro_ovr_auc')
    point_base = metric_summary(y, baseline)
    result = {}
    for (name, probabilities) in candidates.items():
        point = metric_summary(y, probabilities)
        samples = []
        for _ in range(reps):
            indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
            a = metric_summary(y[indices], probabilities[indices])
            b = metric_summary(y[indices], baseline[indices])
            samples.append([a[key] - b[key] for key in metric_names])
        values = np.asarray(samples)
        result[name] = {key: {'difference': float(point[key] - point_base[key]), 'ci95': [float(np.quantile(values[:, j], 0.025)), float(np.quantile(values[:, j], 0.975))]} for (j, key) in enumerate(metric_names)}
    return result
