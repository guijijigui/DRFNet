"""Computational kernels for the DRFNet research implementation."""


from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence
import math
import numpy as np
import pandas as pd
from .common import PHASES, LABELS
EPS = 1e-12


@dataclass(frozen=True, order=True)
class Candidate:
    k: int
    stability_lambda: float

    @property
    def name(self) -> str:
        value = f'{self.stability_lambda:g}'.replace('.', 'p')
        return f'k_{self.k}__lambda_{value}'


@dataclass
class FeatureCube:
    """Patient-aligned, once-extracted perturbation feature tensor.

    ``values`` has shape ``[patient, view, phase, definition]``.  The clean
    view is identified explicitly.  Each non-clean view belongs to exactly one
    perturbation family.
    """
    public_ids: np.ndarray
    labels: np.ndarray
    values: np.ndarray
    view_names: tuple[str, ...]
    view_families: tuple[str, ...]
    clean_index: int
    feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.values.ndim != 4:
            raise ValueError(f'Feature cube must be 4D, got {self.values.shape}')
        (n, n_views, n_phases, n_definitions) = self.values.shape
        if n != len(self.public_ids) or n != len(self.labels):
            raise ValueError('Patient identity, label, and feature dimensions differ')
        if n_phases != len(PHASES):
            raise ValueError(f'Expected {len(PHASES)} phases, got {n_phases}')
        if n_views != len(self.view_names) or n_views != len(self.view_families):
            raise ValueError('View names/families do not match the feature tensor')
        if n_definitions != len(self.feature_names):
            raise ValueError('Feature-name count does not match the tensor')
        if not 0 <= int(self.clean_index) < n_views:
            raise ValueError('Invalid clean-view index')
        if len(set(map(str, self.public_ids))) != n:
            raise ValueError('Duplicate patient identifiers in feature cube')
        if not np.isfinite(self.values).all():
            raise ValueError('Feature cube contains non-finite values')
        if self.view_families[self.clean_index] not in {'', 'clean'}:
            raise ValueError("Clean view must have an empty or 'clean' family")
        assigned = [family for (index, family) in enumerate(self.view_families) if index != self.clean_index]
        if any((not family or family == 'clean' for family in assigned)):
            raise ValueError('Every perturbation view must belong to a family')

    @property
    def clean(self) -> np.ndarray:
        return self.values[:, self.clean_index]

    @property
    def family_indices(self) -> dict[str, np.ndarray]:
        output: dict[str, list[int]] = {}
        for (index, family) in enumerate(self.view_families):
            if index == self.clean_index:
                continue
            output.setdefault(str(family), []).append(index)
        return {family: np.asarray(indices, dtype=np.int64) for (family, indices) in sorted(output.items())}


@dataclass
class StabilityAudit:
    joint_score: np.ndarray
    phase_family_score: np.ndarray
    phase_family_icc: np.ndarray
    phase_family_ccc_q10: np.ndarray
    coverage: np.ndarray
    families: tuple[str, ...]


@dataclass
class RankingAudit:
    importance: np.ndarray
    topk_frequency: np.ndarray
    replicate_importance: np.ndarray


@dataclass
class SelectionState:
    population: np.ndarray
    pool: np.ndarray
    consensus_frequency: np.ndarray
    importance: np.ndarray
    rank_frequency: np.ndarray
    perturbation_stability: np.ndarray
    score_components: dict[str, np.ndarray]
    stability_audit: StabilityAudit


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> 'Standardizer':
        array = np.asarray(values, dtype=np.float64)
        mean = array.mean(axis=0)
        scale = array.std(axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-08), scale, 1.0)
        if not np.isfinite(mean).all():
            raise ValueError('Non-finite training mean')
        return cls(mean=mean, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        transformed = (np.asarray(values, dtype=np.float64) - self.mean) / self.scale
        if not np.isfinite(transformed).all():
            raise ValueError('Non-finite standardized values')
        return transformed


class ModelBackend(Protocol):

    def rank(self, clean: np.ndarray, labels: np.ndarray, population: np.ndarray, pool: np.ndarray, config: dict, seed: int) -> RankingAudit:
        ...

    def fit(self, values: np.ndarray, labels: np.ndarray, seed: int, config: dict) -> Any:
        ...

    def predict(self, model: Any, values: np.ndarray) -> np.ndarray:
        ...

    def dump(self, model: Any, path: Path, metadata: dict) -> None:
        ...


def stratified_folds(labels: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    labels = np.asarray(labels)
    folds = np.full(len(labels), -1, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        if len(indices) < n_splits:
            raise ValueError(f'Class {label} has {len(indices)} samples for {n_splits} folds')
        shuffled = indices.copy()
        rng.shuffle(shuffled)
        offset = int(rng.integers(0, n_splits))
        for (position, index) in enumerate(shuffled):
            folds[index] = (position + offset) % n_splits
    if np.any(folds < 0):
        raise RuntimeError('Fold assignment left unassigned patients')
    return folds


def _average_ranks_1d(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    order = np.argsort(array, kind='mergesort')
    sorted_values = array[order]
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(array):
        stop = start + 1
        while stop < len(array) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def _rank_columns(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    ranked = np.empty_like(array)
    for column in range(array.shape[1]):
        ranked[:, column] = _average_ranks_1d(array[:, column])
    return ranked


def fit_corr_selector(clean: np.ndarray, population: np.ndarray, threshold: float, candidates: np.ndarray | None=None) -> np.ndarray:
    values = clean[np.asarray(population, dtype=np.int64)].astype(np.float64)
    variance_by_phase = np.var(values, axis=0)
    valid = np.flatnonzero(np.all(np.isfinite(variance_by_phase) & (variance_by_phase > 1e-12), axis=0))
    if candidates is not None:
        valid = np.intersect1d(valid, np.asarray(candidates, dtype=np.int64))
    if len(valid) == 0:
        raise RuntimeError('Variance filter removed every feature definition')
    phase_correlations = []
    for phase in range(values.shape[1]):
        ranked = _rank_columns(values[:, phase, valid])
        correlation = np.atleast_2d(np.corrcoef(ranked, rowvar=False))
        phase_correlations.append(np.abs(correlation))
    correlation = np.max(np.stack(phase_correlations), axis=0)
    correlation = np.nan_to_num(correlation, nan=1.0, posinf=1.0, neginf=1.0)
    kept_relative: list[int] = []
    for index in range(len(valid)):
        if not kept_relative or np.all(correlation[index, kept_relative] <= float(threshold)):
            kept_relative.append(index)
    selected = valid[np.asarray(kept_relative, dtype=np.int64)]
    if len(selected) == 0:
        raise RuntimeError('Correlation filter removed every feature definition')
    return selected


def consensus_selector(clean: np.ndarray, labels: np.ndarray, population: np.ndarray, threshold: float, n_folds: int, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    population = np.asarray(population, dtype=np.int64)
    local_folds = stratified_folds(labels[population], int(n_folds), int(seed))
    selections: list[np.ndarray] = []
    counts = np.zeros(clean.shape[-1], dtype=np.int64)
    for fold in range(int(n_folds)):
        subtraining = population[local_folds != fold]
        selected = fit_corr_selector(clean, subtraining, float(threshold))
        selections.append(selected)
        counts[selected] += 1
    required = int(math.ceil(float(fraction) * n_folds - 1e-12))
    pool = np.flatnonzero(counts >= required)
    if len(pool) == 0:
        raise RuntimeError('Consensus80 removed every feature definition')
    frequency = counts[pool].astype(np.float64) / float(n_folds)
    return (pool, frequency, selections)


def icc_a1_matrix(values: np.ndarray) -> np.ndarray:
    """Two-way random-effects, absolute-agreement, single-measure ICC(A,1)."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError('ICC input must have shape [patient, condition, feature]')
    (n, k, _) = array.shape
    if n < 2 or k < 2:
        raise ValueError('ICC requires at least two patients and two conditions')
    grand = array.mean(axis=(0, 1))
    patient_mean = array.mean(axis=1)
    condition_mean = array.mean(axis=0)
    ms_patient = k * np.square(patient_mean - grand).sum(axis=0) / (n - 1)
    ms_condition = n * np.square(condition_mean - grand).sum(axis=0) / (k - 1)
    residual = array - patient_mean[:, None, :] - condition_mean[None, :, :] + grand[None, None, :]
    ms_error = np.square(residual).sum(axis=(0, 1)) / ((n - 1) * (k - 1))
    denominator = ms_patient + (k - 1) * ms_error + k / n * (ms_condition - ms_error)
    return np.divide(ms_patient - ms_error, denominator, out=np.full_like(denominator, np.nan), where=np.abs(denominator) > EPS)


def lin_ccc_matrix(reference: np.ndarray, comparison: np.ndarray) -> np.ndarray:
    reference = np.asarray(reference, dtype=np.float64)
    comparison = np.asarray(comparison, dtype=np.float64)
    if reference.shape != comparison.shape or reference.ndim != 2:
        raise ValueError('CCC inputs must have equal shape [patient, feature]')
    reference_mean = reference.mean(axis=0)
    comparison_mean = comparison.mean(axis=0)
    centered_reference = reference - reference_mean
    centered_comparison = comparison - comparison_mean
    covariance = np.mean(centered_reference * centered_comparison, axis=0)
    reference_variance = np.mean(np.square(centered_reference), axis=0)
    comparison_variance = np.mean(np.square(centered_comparison), axis=0)
    denominator = reference_variance + comparison_variance + np.square(reference_mean - comparison_mean)
    return np.divide(2.0 * covariance, denominator, out=np.full_like(denominator, np.nan), where=denominator > EPS)


def compute_stability(cube: FeatureCube, population: np.ndarray, minimum_coverage: float=0.8) -> StabilityAudit:
    population = np.asarray(population, dtype=np.int64)
    families = tuple(cube.family_indices)
    n_phases = cube.values.shape[2]
    n_definitions = cube.values.shape[3]
    shape = (n_phases, len(families), n_definitions)
    score = np.zeros(shape, dtype=np.float64)
    icc = np.full(shape, np.nan, dtype=np.float64)
    ccc_q10 = np.full(shape, np.nan, dtype=np.float64)
    coverage = np.zeros(shape, dtype=np.float64)
    for phase in range(n_phases):
        for (family_position, family) in enumerate(families):
            perturbations = cube.family_indices[family]
            views = np.r_[cube.clean_index, perturbations]
            values = cube.values[np.ix_(population, views, [phase], np.arange(n_definitions))]
            values = values[:, :, 0, :].astype(np.float64, copy=False)
            finite = np.all(np.isfinite(values), axis=1)
            feature_coverage = finite.mean(axis=0)
            coverage[phase, family_position] = feature_coverage
            complete = feature_coverage >= float(minimum_coverage)
            if not np.any(complete):
                continue
            if np.all(finite[:, complete]):
                icc_values = icc_a1_matrix(values[:, :, complete])
                reference = values[:, 0, complete]
                ccc_values = np.stack([lin_ccc_matrix(reference, values[:, index, complete]) for index in range(1, values.shape[1])], axis=0)
                ccc_values = np.quantile(ccc_values, 0.1, axis=0)
                icc[phase, family_position, complete] = icc_values
                ccc_q10[phase, family_position, complete] = ccc_values
            else:
                for definition in np.flatnonzero(complete):
                    valid = finite[:, definition]
                    feature_values = values[valid, :, definition][:, :, None]
                    icc[phase, family_position, definition] = icc_a1_matrix(feature_values)[0]
                    reference = feature_values[:, 0, :]
                    ccc_values = [lin_ccc_matrix(reference, feature_values[:, index, :])[0] for index in range(1, feature_values.shape[1])]
                    ccc_q10[phase, family_position, definition] = float(np.quantile(ccc_values, 0.1))
            valid_score = np.minimum(np.clip(icc[phase, family_position], 0.0, 1.0), np.clip(ccc_q10[phase, family_position], 0.0, 1.0))
            valid_score[~complete] = 0.0
            score[phase, family_position] = np.nan_to_num(valid_score, nan=0.0)
    joint = score.min(axis=(0, 1))
    return StabilityAudit(joint_score=joint, phase_family_score=score, phase_family_icc=icc, phase_family_ccc_q10=ccc_q10, coverage=coverage, families=families)


def percentile_rank(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    safe = np.nan_to_num(array, nan=-np.inf)
    order = np.argsort(safe, kind='mergesort')
    result = np.zeros(len(safe), dtype=np.float64)
    if len(safe) == 1:
        result[0] = 1.0
        return result
    position = 0
    while position < len(order):
        stop = position + 1
        while stop < len(order) and safe[order[stop]] == safe[order[position]]:
            stop += 1
        result[order[position:stop]] = 0.5 * (position + stop - 1) / (len(order) - 1)
        position = stop
    return result


def expanded_columns(definitions: np.ndarray, n_definitions: int) -> np.ndarray:
    definitions = np.asarray(definitions, dtype=np.int64)
    return np.concatenate([phase * n_definitions + definitions for phase in range(len(PHASES))]).astype(np.int64)


def flatten_clean(cube: FeatureCube, indices: np.ndarray, definitions: np.ndarray) -> np.ndarray:
    values = cube.clean[np.asarray(indices, dtype=np.int64)][:, :, definitions]
    return values.reshape(len(indices), -1).astype(np.float64, copy=False)


def flatten_view(cube: FeatureCube, indices: np.ndarray, view: int, definitions: np.ndarray) -> np.ndarray:
    values = cube.values[np.asarray(indices, dtype=np.int64), int(view)][:, :, definitions]
    return values.reshape(len(indices), -1).astype(np.float64, copy=False)


def fit_selection_state(cube: FeatureCube, labels: np.ndarray, population: np.ndarray, config: dict, backend: ModelBackend, seed: int, trace: list[dict] | None=None, context: str='selection') -> SelectionState:
    population = np.asarray(population, dtype=np.int64)
    if trace is not None:
        trace.append({'event': 'selection_fit', 'context': context, 'indices': population.copy()})
    (pool, consensus_frequency, _) = consensus_selector(cube.clean, labels, population, float(config['correlation_threshold']), int(config['consensus_folds']), float(config['consensus_fraction']), int(seed) + 1000)
    max_k = max(map(int, config['k_values']))
    if len(pool) < max_k:
        raise RuntimeError(f'Consensus pool has {len(pool)} definitions, below requested K={max_k}')
    ranking = backend.rank(cube.clean, labels, population, pool, config, int(seed) + 2000)
    if ranking.importance.shape != (len(pool),) or ranking.topk_frequency.shape != (len(pool),):
        raise RuntimeError('Ranking backend returned incompatible arrays')
    stability = compute_stability(cube, population, float(config.get('minimum_stability_coverage', 0.8)))
    q_importance = percentile_rank(ranking.importance)
    q_perturbation = percentile_rank(stability.joint_score[pool])
    return SelectionState(population=population.copy(), pool=pool, consensus_frequency=consensus_frequency, importance=ranking.importance, rank_frequency=np.clip(ranking.topk_frequency, 0.0, 1.0), perturbation_stability=stability.joint_score[pool], score_components={'importance_percentile': q_importance, 'perturbation_percentile': q_perturbation, 'rank_frequency': np.clip(ranking.topk_frequency, 0.0, 1.0)}, stability_audit=stability)


def _combined_selection_scores(state: SelectionState, candidate: Candidate) -> np.ndarray:
    q_importance = state.score_components['importance_percentile']
    q_perturbation = state.score_components['perturbation_percentile']
    rank_frequency = state.score_components['rank_frequency']
    return q_importance + candidate.stability_lambda * 0.5 * (q_perturbation + rank_frequency)


def select_definitions(state: SelectionState, candidate: Candidate) -> tuple[np.ndarray, np.ndarray]:
    score = _combined_selection_scores(state, candidate)
    order = np.lexsort((state.pool, -state.importance, -state.consensus_frequency, -score))
    if len(order) < candidate.k:
        raise RuntimeError(f'Candidate {candidate.name} exceeds selector pool')
    chosen = state.pool[order[:candidate.k]]
    return (chosen.astype(np.int64), score[order[:candidate.k]])


class XGBoostBackend:
    """Lazy server backend; importing this module does not require XGBoost."""

    @staticmethod
    def _module():
        import xgboost as xgb
        return xgb

    @staticmethod
    def _weights(labels: np.ndarray, exponent: float) -> np.ndarray:
        labels = np.asarray(labels, dtype=np.int64)
        counts = np.bincount(labels, minlength=len(LABELS)).astype(np.float64)
        weights = np.power(len(labels) / (len(LABELS) * np.maximum(counts, 1.0)), exponent)
        sample = weights[labels]
        return sample / sample.mean()

    def fit(self, values: np.ndarray, labels: np.ndarray, seed: int, config: dict) -> Any:
        xgb = self._module()
        spec = config['xgboost']
        model = xgb.XGBClassifier(objective='multi:softprob', num_class=len(LABELS), eval_metric='mlogloss', random_state=int(seed), n_jobs=int(spec.get('cpu_threads', 16)), tree_method=spec.get('tree_method', 'hist'), n_estimators=int(spec.get('n_estimators', 500)), max_depth=int(spec.get('max_depth', 3)), learning_rate=float(spec.get('learning_rate', 0.03)), subsample=float(spec.get('subsample', 0.8)), colsample_bytree=float(spec.get('colsample_bytree', 0.7)), reg_lambda=float(spec.get('reg_lambda', 1.0)))
        weights = self._weights(labels, float(config.get('class_weight_exponent', 0.5)))
        model.fit(values, labels, sample_weight=weights)
        return model

    def predict(self, model: Any, values: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict_proba(values), dtype=np.float64)

    def _definition_importance(self, model: Any, values: np.ndarray, n_pool: int) -> np.ndarray:
        xgb = self._module()
        contributions = model.get_booster().predict(xgb.DMatrix(values), pred_contribs=True, strict_shape=True)
        array = np.asarray(contributions, dtype=np.float64)
        n_inputs = values.shape[1]
        if array.ndim == 2:
            array = array.reshape(len(values), len(LABELS), n_inputs + 1)
        elif array.ndim == 4 and array.shape[2] == 1:
            array = array[:, :, 0, :]
        if array.shape != (len(values), len(LABELS), n_inputs + 1):
            raise RuntimeError(f'Unexpected native TreeSHAP shape {array.shape}')
        expanded = np.mean(np.abs(array[:, :, :-1]), axis=(0, 1))
        return expanded.reshape(len(PHASES), n_pool).mean(axis=0)

    def rank(self, clean: np.ndarray, labels: np.ndarray, population: np.ndarray, pool: np.ndarray, config: dict, seed: int) -> RankingAudit:
        population = np.asarray(population, dtype=np.int64)
        local_folds = stratified_folds(labels[population], int(config['inner_folds']), int(seed))
        ranking_seeds = [int(value) for value in config['ranking_seeds']]
        replicates = []
        importance_weighted = np.zeros(len(pool), dtype=np.float64)
        importance_weight = 0
        for fold in range(int(config['inner_folds'])):
            validation_relative = np.flatnonzero(local_folds == fold)
            training_relative = np.flatnonzero(local_folds != fold)
            training = population[training_relative]
            validation = population[validation_relative]
            x_train = clean[training][:, :, pool].reshape(len(training), -1)
            x_validation = clean[validation][:, :, pool].reshape(len(validation), -1)
            standardizer = Standardizer.fit(x_train)
            for ranking_seed in ranking_seeds:
                model = self.fit(standardizer.transform(x_train), labels[training], int(seed) + fold * 10000 + ranking_seed, config)
                importance = self._definition_importance(model, standardizer.transform(x_validation), len(pool))
                replicates.append(importance)
                importance_weighted += importance * len(validation)
                importance_weight += len(validation)
        replicate_array = np.stack(replicates)
        max_k = max(map(int, config['k_values']))
        frequency = np.zeros(len(pool), dtype=np.float64)
        for importance in replicate_array:
            frequency[np.argsort(-importance, kind='mergesort')[:max_k]] += 1.0
        frequency /= len(replicate_array)
        return RankingAudit(importance=importance_weighted / max(importance_weight, 1), topk_frequency=frequency, replicate_importance=replicate_array)
