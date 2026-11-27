"""Computational kernels for the DRFNet research implementation."""


from __future__ import annotations
import random
from typing import Any, Iterable
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss, roc_auc_score
PHASES = ("t1", "t2", "t3", "t4")
LABELS = ("KICH", "KIRC", "KIRP")
LABEL_TO_INT = {label: i for i, label in enumerate(LABELS)}
N_AUGMENTATIONS = 39


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_normalization(matrix: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = matrix[indices].astype(np.float64, copy=False)
    mean = values.mean(axis=(0, 1))
    std = values.std(axis=(0, 1))
    std = np.maximum(std, 1e-06)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError('Non-finite fold normalization parameters')
    return (mean.astype(np.float32), std.astype(np.float32))


def sample_weights(labels: np.ndarray, centers: np.ndarray, indices: np.ndarray, class_weight_exponent: float=1.0, center_weight_exponent: float=0.5) -> np.ndarray:
    y = labels[indices]
    c = centers[indices]
    n = len(indices)
    class_counts = np.bincount(y, minlength=3)
    class_weight = (n / (3.0 * np.maximum(class_counts, 1))) ** class_weight_exponent
    (unique_centers, center_counts) = np.unique(c, return_counts=True)
    count_map = dict(zip(unique_centers.tolist(), center_counts.tolist()))
    center_weight = np.asarray([(n / (len(unique_centers) * count_map[item])) ** center_weight_exponent for item in c], dtype=float)
    weights = class_weight[y] * center_weight
    return (weights / weights.mean()).astype(np.float32)


class Encoder(nn.Module):

    def __init__(self, n_features: int, n_latent: int):
        super().__init__()
        self.fc1 = nn.Linear(n_features, 2 * n_latent)
        self.fc2 = nn.Linear(2 * n_latent, n_latent)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.sigmoid(self.fc1(x)))


class OmicsNet(nn.Module):

    def __init__(self, n_phases: int, n_features: int, model_type: str, sparse_gate: bool, n_latent: int=56):
        super().__init__()
        self.model_type = model_type
        self.sparse_gate = sparse_gate
        self.shared_encoder = Encoder(n_features, n_latent)
        self.private_encoders = nn.ModuleList([Encoder(n_features, n_latent) for _ in range(n_phases)])
        self.input_dropout = nn.Dropout(0.2)
        dimension = n_latent * 2 * n_phases
        self.mlp1 = self._block(dimension)
        self.mlp2 = self._block(dimension)
        self.output = nn.Linear(dimension, 3 if model_type == 'direct' else 2)
        self.register_buffer('feature_mean', torch.zeros(n_phases, n_features))
        self.register_buffer('feature_std', torch.ones(n_phases, n_features))
        if sparse_gate:
            self.gate_logits = nn.Parameter(torch.full((n_features,), 2.0))
        else:
            self.register_parameter('gate_logits', None)

    @staticmethod
    def _block(dimension: int) -> nn.Sequential:
        return nn.Sequential(nn.Linear(dimension, dimension), nn.LayerNorm(dimension), nn.ReLU(), nn.Dropout(0.3), nn.Linear(dimension, dimension), nn.LayerNorm(dimension), nn.ReLU())

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feature_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feature_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def gate_values(self) -> torch.Tensor:
        if self.gate_logits is None:
            return torch.ones(self.feature_mean.shape[-1], device=self.feature_mean.device)
        return torch.sigmoid(self.gate_logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((x - self.feature_mean) / self.feature_std, -10.0, 10.0)
        x = x * self.gate_values()[None, None, :]
        x = self.input_dropout(x)
        encoded = []
        for (phase_index, private) in enumerate(self.private_encoders):
            encoded.append(torch.sigmoid(self.shared_encoder(x[:, phase_index, :])))
            encoded.append(torch.sigmoid(private(x[:, phase_index, :])))
        features = torch.cat(encoded, dim=1)
        features = self.mlp1(features) + features
        features = self.mlp2(features) + features
        output = self.output(features)
        if self.model_type == 'direct':
            return nn.functional.log_softmax(output, dim=1)
        (kirc, kich_given_non) = (output[:, 0], output[:, 1])
        log_kirc = nn.functional.logsigmoid(kirc)
        log_non = nn.functional.logsigmoid(-kirc)
        log_kich = log_non + nn.functional.logsigmoid(kich_given_non)
        log_kirp = log_non + nn.functional.logsigmoid(-kich_given_non)
        return torch.stack([log_kich, log_kirc, log_kirp], dim=1)


def metric_summary(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    probabilities = np.clip(probabilities, 1e-12, 1.0)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    predicted = probabilities.argmax(axis=1)
    cm = confusion_matrix(y_true, predicted, labels=[0, 1, 2])
    result = {'n': int(len(y_true)), 'accuracy': float(accuracy_score(y_true, predicted)), 'balanced_accuracy': float(balanced_accuracy_score(y_true, predicted)), 'macro_f1': float(f1_score(y_true, predicted, average='macro', zero_division=0)), 'macro_ovr_auc': float(roc_auc_score(y_true, probabilities, average='macro', multi_class='ovr')), 'log_loss': float(log_loss(y_true, probabilities, labels=[0, 1, 2])), 'multiclass_brier': float(np.mean(np.sum((probabilities - np.eye(3)[y_true]) ** 2, axis=1))), 'confusion_matrix': cm.tolist(), 'per_class': {}}
    for (class_index, class_name) in enumerate(LABELS):
        binary = (y_true == class_index).astype(int)
        tp = int(cm[class_index, class_index])
        fn = int(cm[class_index].sum() - tp)
        fp = int(cm[:, class_index].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        result['per_class'][class_name] = {'n': int(binary.sum()), 'auc': float(roc_auc_score(binary, probabilities[:, class_index])), 'sensitivity': float(tp / max(tp + fn, 1)), 'specificity': float(tn / max(tn + fp, 1))}
    pair = np.isin(y_true, [LABEL_TO_INT['KICH'], LABEL_TO_INT['KIRP']])
    pair_y = (y_true[pair] == LABEL_TO_INT['KIRP']).astype(int)
    pair_score = probabilities[pair, LABEL_TO_INT['KIRP']] / np.maximum(probabilities[pair, LABEL_TO_INT['KICH']] + probabilities[pair, LABEL_TO_INT['KIRP']], 1e-12)
    result['kich_vs_kirp_auc'] = float(roc_auc_score(pair_y, pair_score))
    return result
