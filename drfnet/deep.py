"""Computational kernels for the DRFNet research implementation."""


from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Iterable, Sequence
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold
from . import common as base
PHASES = base.PHASES
LABELS = base.LABELS


@dataclass(frozen=True)
class Candidate:
    latent_width: int
    mechanism: str
    consistency_lambda: float
    phase_dropout_probability: float
    complexity_rank: int

    @property
    def name(self) -> str:
        return f'latent_{self.latent_width}__{self.mechanism}'


def candidates(config: dict[str, Any], latent_width: int | None=None) -> list[Candidate]:
    mechanisms = config['mechanism_candidates']
    widths = [int(latent_width)] if latent_width is not None else [int(value) for value in config['capacity_latent_widths']]
    if latent_width is None:
        mechanisms = [item for item in mechanisms if item['name'] == 'base']
    return [Candidate(latent_width=width, mechanism=str(item['name']), consistency_lambda=float(item['consistency_lambda']), phase_dropout_probability=float(item['phase_dropout_probability']), complexity_rank=int(item['complexity_rank'])) for width in widths for item in mechanisms]


class RobustOmicsNet(base.OmicsNet):

    def __init__(self, n_phases: int, n_features: int, latent_width: int, phase_dropout_probability: float) -> None:
        super().__init__(n_phases=n_phases, n_features=n_features, model_type='direct', sparse_gate=False, n_latent=latent_width)
        self.phase_dropout_probability = float(phase_dropout_probability)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((x - self.feature_mean) / self.feature_std, -10.0, 10.0)
        if self.training and self.phase_dropout_probability > 0:
            keep = torch.rand(x.shape[0], x.shape[1], 1, device=x.device) >= self.phase_dropout_probability
            all_dropped = ~keep.any(dim=1, keepdim=True)
            if all_dropped.any():
                replacement = torch.zeros_like(keep)
                replacement[:, 0] = True
                keep = torch.where(all_dropped, replacement, keep)
            x = x * keep.to(dtype=x.dtype)
        x = self.input_dropout(x)
        encoded = []
        for (phase_index, private) in enumerate(self.private_encoders):
            encoded.append(torch.sigmoid(self.shared_encoder(x[:, phase_index, :])))
            encoded.append(torch.sigmoid(private(x[:, phase_index, :])))
        features = torch.cat(encoded, dim=1)
        features = self.mlp1(features) + features
        features = self.mlp2(features) + features
        return nn.functional.log_softmax(self.output(features), dim=1)


def build_model(mean: np.ndarray, std: np.ndarray, candidate: Candidate, device: torch.device, seed: int) -> RobustOmicsNet:
    base.set_seed(int(seed))
    model = RobustOmicsNet(n_phases=mean.shape[0], n_features=mean.shape[1], latent_width=candidate.latent_width, phase_dropout_probability=candidate.phase_dropout_probability).to(device)
    model.set_normalization(mean, std)
    return model


def train_epoch(model: RobustOmicsNet, raw: np.ndarray, original_index: int, labels: np.ndarray, indices: np.ndarray, optimizer: torch.optim.Optimizer, candidate: Candidate, config: dict[str, Any], device: torch.device, seed: int) -> float:
    model.train()
    spec = config['training']
    centers = np.asarray(['ZY'] * len(labels))
    weights = base.sample_weights(labels, centers, indices, float(spec['class_weight_exponent']), 0.0)
    weight_map = {int(index): float(value) for (index, value) in zip(indices, weights)}
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(indices)
    augmentations = rng.integers(0, raw.shape[1], size=len(order), endpoint=False)
    total_loss = 0.0
    total_n = 0
    batch_size = int(spec['batch_size'])
    for start in range(0, len(order), batch_size):
        case_indices = order[start:start + batch_size]
        augmentation_indices = augmentations[start:start + batch_size]
        x_aug = torch.as_tensor(raw[case_indices, augmentation_indices], dtype=torch.float32, device=device)
        y = torch.as_tensor(labels[case_indices], dtype=torch.long, device=device)
        weight = torch.as_tensor([weight_map[int(index)] for index in case_indices], dtype=torch.float32, device=device)
        optimizer.zero_grad(set_to_none=True)
        log_aug = model(x_aug)
        losses = nn.functional.nll_loss(log_aug, y, reduction='none')
        loss = (losses * weight).sum() / weight.sum()
        if candidate.consistency_lambda > 0:
            x_clean = torch.as_tensor(raw[case_indices, original_index], dtype=torch.float32, device=device)
            log_clean = model(x_clean)
            (p_aug, p_clean) = (torch.exp(log_aug), torch.exp(log_clean))
            mixture = torch.clamp(0.5 * (p_aug + p_clean), min=1e-08)
            log_mixture = torch.log(mixture)
            js = 0.5 * (torch.sum(p_aug * (log_aug - log_mixture), dim=1) + torch.sum(p_clean * (log_clean - log_mixture), dim=1)).mean()
            loss = loss + candidate.consistency_lambda * js
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), float(spec['gradient_clip_norm']))
        optimizer.step()
        total_loss += float(loss.item()) * len(case_indices)
        total_n += len(case_indices)
    return total_loss / max(total_n, 1)


def predict_values(model: RobustOmicsNet, values: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values), int(batch_size)):
            x = torch.as_tensor(values[start:start + int(batch_size)], dtype=torch.float32, device=device)
            outputs.append(torch.exp(model(x)).cpu().numpy())
    probability = np.concatenate(outputs, axis=0).astype(np.float64)
    probability = np.clip(probability, 1e-12, 1.0)
    return probability / probability.sum(axis=1, keepdims=True)


def predict_clean_and_perturbed(model: RobustOmicsNet, raw: np.ndarray, perturbation: np.ndarray, indices: np.ndarray, original_index: int, config: dict[str, Any], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    batch_size = int(config['training']['batch_size'])
    clean = predict_values(model, raw[indices, original_index], device, batch_size)
    by_view = np.empty((len(indices), perturbation.shape[1], len(LABELS)), dtype=np.float64)
    for view in range(perturbation.shape[1]):
        by_view[:, view] = predict_values(model, perturbation[indices, view], device, batch_size)
    return (clean, by_view)


def stress_summary(labels: np.ndarray, clean: np.ndarray, by_view: np.ndarray, view_names: Sequence[str], view_families: Sequence[str]) -> dict[str, Any]:
    clean_metrics = base.metric_summary(labels, clean)
    clean_prediction = clean.argmax(axis=1)
    view_rows: list[dict[str, Any]] = []
    for (view_index, (name, family)) in enumerate(zip(view_names, view_families)):
        metrics = base.metric_summary(labels, by_view[:, view_index])
        view_rows.append({'view': str(name), 'family': str(family), 'accuracy': metrics['accuracy'], 'balanced_accuracy': metrics['balanced_accuracy'], 'macro_ovr_auc': metrics['macro_ovr_auc'], 'kich_sensitivity': metrics['per_class']['KICH']['sensitivity'], 'prediction_flip_rate': float(np.mean(by_view[:, view_index].argmax(axis=1) != clean_prediction))})
    return {'clean': clean_metrics, 'views': view_rows, 'worst_view_balanced_accuracy': float(min((item['balanced_accuracy'] for item in view_rows))), 'worst_view_macro_ovr_auc': float(min((item['macro_ovr_auc'] for item in view_rows))), 'worst_view_kich_sensitivity': float(min((item['kich_sensitivity'] for item in view_rows))), 'max_prediction_flip_rate': float(max((item['prediction_flip_rate'] for item in view_rows)))}


def fit_with_early_stopping(candidate: Candidate, raw: np.ndarray, perturbation: np.ndarray, labels: np.ndarray, training_indices: np.ndarray, validation_indices: np.ndarray, original_index: int, view_names: list[str], view_families: list[str], config: dict[str, Any], device: torch.device, seed: int) -> dict[str, Any]:
    spec = config['training']
    (mean, std) = base.compute_normalization(raw, training_indices)
    model = build_model(mean, std, candidate, device, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(spec['learning_rate']), weight_decay=float(spec['weight_decay']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(spec['max_epochs']), eta_min=float(spec['learning_rate']) * 0.05)
    best_key = (-np.inf, -np.inf, -np.inf)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    without_improvement = 0
    history = []
    for epoch in range(1, int(spec['max_epochs']) + 1):
        loss = train_epoch(model, raw, original_index, labels, training_indices, optimizer, candidate, config, device, int(seed) + epoch * 1009)
        scheduler.step()
        clean = predict_values(model, raw[validation_indices, original_index], device, int(spec['batch_size']))
        metrics = base.metric_summary(labels[validation_indices], clean)
        key = (float(metrics['balanced_accuracy']), float(metrics['macro_ovr_auc']), -float(metrics['log_loss']))
        history.append({'epoch': epoch, 'training_loss': loss, 'validation_balanced_accuracy': metrics['balanced_accuracy'], 'validation_macro_ovr_auc': metrics['macro_ovr_auc'], 'validation_accuracy': metrics['accuracy'], 'validation_log_loss': metrics['log_loss']})
        eligible = epoch >= int(spec['min_epochs'])
        improved = eligible and (key[0] > best_key[0] + 0.0001 or (abs(key[0] - best_key[0]) <= 0.0001 and key[1:] > best_key[1:]))
        if improved:
            best_key = key
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for (name, value) in model.state_dict().items()}
            without_improvement = 0
        elif eligible:
            without_improvement += 1
        if eligible and without_improvement >= int(spec['patience']):
            break
    if best_state is None or best_epoch <= 0:
        raise RuntimeError(f'{candidate.name}: early stopping never selected an epoch')
    model.load_state_dict(best_state)
    (clean, by_view) = predict_clean_and_perturbed(model, raw, perturbation, validation_indices, original_index, config, device)
    summary = stress_summary(labels[validation_indices], clean, by_view, view_names, view_families)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return {'candidate': asdict(candidate), 'candidate_name': candidate.name, 'selected_epoch': int(best_epoch), 'history': history, 'validation_indices': validation_indices.tolist(), 'clean_probabilities': clean, 'perturbation_probabilities': by_view, 'summary': summary}


def fit_fixed_epochs(candidate: Candidate, raw: np.ndarray, labels: np.ndarray, training_indices: np.ndarray, original_index: int, config: dict[str, Any], device: torch.device, seed: int, epochs: int) -> RobustOmicsNet:
    spec = config['training']
    (mean, std) = base.compute_normalization(raw, training_indices)
    model = build_model(mean, std, candidate, device, seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(spec['learning_rate']), weight_decay=float(spec['weight_decay']))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(epochs), 1), eta_min=float(spec['learning_rate']) * 0.05)
    for epoch in range(1, int(epochs) + 1):
        train_epoch(model, raw, original_index, labels, training_indices, optimizer, candidate, config, device, int(seed) + epoch * 1009)
        scheduler.step()
    return model


def aggregate_fit_audits(candidate: Candidate, fits: list[dict[str, Any]], labels: np.ndarray, view_names: list[str], view_families: list[str]) -> dict[str, Any]:
    ordered = np.concatenate([np.asarray(item['validation_indices'], dtype=int) for item in fits])
    clean = np.concatenate([item['clean_probabilities'] for item in fits], axis=0)
    by_view = np.concatenate([item['perturbation_probabilities'] for item in fits], axis=0)
    if len(np.unique(ordered)) != len(ordered):
        raise RuntimeError(f'{candidate.name}: duplicate inner validation patient')
    summary = stress_summary(labels[ordered], clean, by_view, view_names, view_families)
    return {'candidate': asdict(candidate), 'candidate_name': candidate.name, 'selected_epochs': [int(item['selected_epoch']) for item in fits], 'selected_epoch_median': int(np.median([int(item['selected_epoch']) for item in fits])), 'summary': summary}


def candidate_passes_guardrails(current: dict[str, Any], anchor: dict[str, Any], rule: dict[str, Any]) -> bool:
    clean = current['summary']['clean']
    reference = anchor['summary']['clean']
    return bool(clean['accuracy'] >= reference['accuracy'] - float(rule['clean_accuracy_max_drop']) and clean['balanced_accuracy'] >= reference['balanced_accuracy'] - float(rule['clean_balanced_accuracy_max_drop']) and (clean['macro_ovr_auc'] >= reference['macro_ovr_auc'] - float(rule['clean_macro_auc_max_drop'])) and (clean['per_class']['KICH']['sensitivity'] >= reference['per_class']['KICH']['sensitivity'] - float(rule['clean_kich_sensitivity_max_drop'])))


def choose_candidate(audits: list[dict[str, Any]], anchor_name: str, rule: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    lookup = {item['candidate_name']: item for item in audits}
    if anchor_name not in lookup:
        raise RuntimeError(f'Selection anchor {anchor_name} is absent')
    anchor = lookup[anchor_name]
    passing = [item for item in audits if candidate_passes_guardrails(item, anchor, rule)]
    if not passing:
        passing = [anchor]
    best_bacc = max((item['summary']['worst_view_balanced_accuracy'] for item in passing))
    near_bacc = [item for item in passing if item['summary']['worst_view_balanced_accuracy'] >= best_bacc - float(rule['worst_view_balanced_accuracy_near_tolerance'])]
    best_kich = max((item['summary']['worst_view_kich_sensitivity'] for item in near_bacc))
    near_kich = [item for item in near_bacc if item['summary']['worst_view_kich_sensitivity'] >= best_kich - float(rule['worst_view_kich_sensitivity_near_tolerance'])]
    selected = sorted(near_kich, key=lambda item: (int(item['candidate']['complexity_rank']), int(item['candidate']['latent_width']), -float(item['summary']['worst_view_macro_ovr_auc']), float(item['summary']['max_prediction_flip_rate']), item['candidate_name']))[0]
    audit = {'anchor': anchor_name, 'guardrail_passing': [item['candidate_name'] for item in passing], 'near_best_worst_view_balanced_accuracy': [item['candidate_name'] for item in near_bacc], 'near_best_worst_view_kich_sensitivity': [item['candidate_name'] for item in near_kich], 'selected': selected['candidate_name'], 'rule': rule['preference']}
    return (selected['candidate_name'], audit)


def cross_validate_candidates(candidate_list: list[Candidate], population: np.ndarray, raw: np.ndarray, perturbation: np.ndarray, labels: np.ndarray, original_index: int, view_names: list[str], view_families: list[str], config: dict[str, Any], device: torch.device, reporter: 'Reporter', context_seed: int, cache: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    splitter = StratifiedKFold(n_splits=int(config['inner_folds']), shuffle=True, random_state=int(context_seed))
    relative_splits = list(splitter.split(np.zeros(len(population)), labels[population]))
    total = len(candidate_list) * len(relative_splits)
    completed = 0
    for (candidate_index, candidate) in enumerate(candidate_list):
        if candidate.name in cache:
            completed += len(relative_splits)
            continue
        fits = []
        for (inner_fold, (train_relative, validation_relative)) in enumerate(relative_splits):
            train = population[np.asarray(train_relative, dtype=int)]
            validation = population[np.asarray(validation_relative, dtype=int)]
            seed = int(config['selection_seed']) + int(context_seed) * 10 + candidate_index * 1000 + inner_fold * 100
            fit = fit_with_early_stopping(candidate, raw, perturbation, labels, train, validation, original_index, view_names, view_families, config, device, seed)
            fits.append(fit)
            completed += 1
            reporter.detail(f"candidate={candidate.name} inner={inner_fold + 1}/{len(relative_splits)} epoch={fit['selected_epoch']}", completed, total)
        cache[candidate.name] = aggregate_fit_audits(candidate, fits, labels, view_names, view_families)
    return [cache[candidate.name] for candidate in candidate_list]
