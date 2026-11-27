"""Computational kernels for the DRFNet research implementation."""


from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Iterable
import numpy as np
from . import selection as stage03
PHYSICAL_VIEW_COUNT = 15


def view_block(cube: stage03.FeatureCube, patients: np.ndarray, views: np.ndarray, definitions: np.ndarray) -> np.ndarray:
    patients = np.asarray(patients, dtype=np.int64)
    views = np.asarray(views, dtype=np.int64)
    definitions = np.asarray(definitions, dtype=np.int64)
    values = cube.values[np.ix_(patients, views, np.arange(len(stage03.PHASES)), definitions)]
    return np.asarray(values, dtype=np.float64).reshape(len(patients), len(views), len(stage03.PHASES) * len(definitions))


def fit_weighted_xgboost(values: np.ndarray, labels: np.ndarray, weights: np.ndarray, seed: int, stage03_config: dict[str, Any]) -> Any:
    xgb = stage03.XGBoostBackend._module()
    spec = stage03_config['xgboost']
    model = xgb.XGBClassifier(objective='multi:softprob', num_class=len(stage03.LABELS), eval_metric='mlogloss', random_state=int(seed), n_jobs=int(spec.get('cpu_threads', 16)), tree_method=spec.get('tree_method', 'hist'), n_estimators=int(spec.get('n_estimators', 500)), max_depth=int(spec.get('max_depth', 3)), learning_rate=float(spec.get('learning_rate', 0.03)), subsample=float(spec.get('subsample', 0.8)), colsample_bytree=float(spec.get('colsample_bytree', 0.7)), reg_lambda=float(spec.get('reg_lambda', 1.0)))
    model.fit(values, labels, sample_weight=weights)
    return model


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    max_abs_shift_hu: int
    intensity_indices: tuple[int, ...]

    @property
    def training_view_count(self) -> int:
        return PHYSICAL_VIEW_COUNT + len(self.intensity_indices)


def candidate_specs(config: dict[str, Any], shifts_hu: np.ndarray, original_index: int) -> list[CandidateSpec]:
    shifts = np.asarray(shifts_hu, dtype=int)
    if shifts.shape != (39,) or int(original_index) < 0 or int(original_index) >= 39:
        raise ValueError('Unexpected intensity-view contract')
    result: list[CandidateSpec] = []
    for maximum in map(int, config['intensity_max_abs_shifts_hu']):
        if maximum == 0:
            indices: tuple[int, ...] = ()
            name = 'physical15'
        else:
            indices = tuple((int(index) for index in np.flatnonzero(np.abs(shifts) <= maximum) if int(index) != int(original_index)))
            name = f'physical15_plus_intensity_pm{maximum}hu'
        result.append(CandidateSpec(name, maximum, indices))
    expected_counts = [15, 29, 41, 53]
    if [item.training_view_count for item in result] != expected_counts:
        raise RuntimeError('Stage23 candidate view counts differ from the plan')
    if len({item.name for item in result}) != len(result):
        raise RuntimeError('Duplicate Stage23 candidate')
    return result


def patient_normalized_weights(labels: np.ndarray, view_count: int, exponent: float) -> tuple[np.ndarray, np.ndarray]:
    if int(view_count) < 1:
        raise ValueError('view_count must be positive')
    base = stage09.stage03.XGBoostBackend._weights(np.asarray(labels, dtype=np.int64), float(exponent))
    expanded = np.repeat(base / int(view_count), int(view_count))
    if not np.allclose(expanded.reshape(len(labels), view_count).sum(axis=1), base):
        raise RuntimeError('Expanded rows changed patient weights')
    return (base, expanded)


def intensity_block(matrix: np.ndarray, patients: np.ndarray, views: Iterable[int], definitions: np.ndarray) -> np.ndarray:
    patients = np.asarray(patients, dtype=np.int64)
    view_indices = np.asarray(tuple(views), dtype=np.int64)
    definitions = np.asarray(definitions, dtype=np.int64)
    if len(view_indices) == 0:
        return np.empty((len(patients), 0, 4 * len(definitions)), dtype=np.float64)
    values = matrix[np.ix_(patients, view_indices, np.arange(4), definitions)]
    return np.asarray(values, dtype=np.float64).reshape(len(patients), len(view_indices), 4 * len(definitions))


def training_data(physical: Any, intensity: np.ndarray, patients: np.ndarray, definitions: np.ndarray, spec: CandidateSpec, standardizer: Any, class_weight_exponent: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    physical_values = stage09.view_block(physical, patients, np.arange(PHYSICAL_VIEW_COUNT), definitions)
    extra = intensity_block(intensity, patients, spec.intensity_indices, definitions)
    block = np.concatenate([physical_values, extra], axis=1)
    if block.shape[1] != spec.training_view_count:
        raise RuntimeError('Stage23 expanded view count mismatch')
    values = standardizer.transform(block.reshape(-1, block.shape[-1]))
    labels = np.repeat(physical.labels[patients], spec.training_view_count)
    (_, weights) = patient_normalized_weights(physical.labels[patients], spec.training_view_count, class_weight_exponent)
    return (values, labels, weights)


def training_view_names(physical: Any, intensity_names: np.ndarray, spec: CandidateSpec) -> list[str]:
    return [f'physical__{name}' for name in physical.view_names] + [f'intensity__{str(intensity_names[index])}' for index in spec.intensity_indices]


stage09 = SimpleNamespace(stage03=stage03, view_block=view_block)
