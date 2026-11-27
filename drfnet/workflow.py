"""Portable training and cross-fitting orchestration for caller-owned tensors.

Numerical kernels are in deep, selection, xgboost_branch, and calibration.
This module contains no institutional data adapter and never opens test labels
while fitting the training branches or their decision layers.
"""
from collections import Counter
from dataclasses import asdict
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from . import deep, selection, xgboost_branch, calibration


class Progress:
    def detail(self, message, completed, total):
        print(f"{completed}/{total}: {message}", flush=True)


def train_deep_nested(raw, perturbation, labels, outer_folds, original_index,
                      view_names, view_families, config, device='cpu', reporter=None):
    """Return OOF probabilities, final seed models, and selection metadata.

    raw: [N,39,4,F]; perturbation: [N,14,4,F]. All inputs are private,
    caller-supplied data. The original research fold assignment is not bundled.
    The capacity search and mechanism search occur inside each outer training
    partition. Internal seed count and final seed count remain distinct.
    """
    labels = np.asarray(labels, dtype=int)
    outer_folds = np.asarray(outer_folds, dtype=int)
    device = torch.device(device)
    reporter = reporter or Progress()
    if len(raw) != len(labels) or len(outer_folds) != len(labels):
        raise ValueError('Patient alignment differs between inputs')
    if set(outer_folds) != set(range(int(config['outer_folds']))):
        raise ValueError('Unexpected outer-fold identifiers')
    oof = np.empty((len(labels), 3), dtype=np.float64)
    choices = []
    for fold in range(int(config['outer_folds'])):
        training = np.flatnonzero(outer_folds != fold)
        validation = np.flatnonzero(outer_folds == fold)
        cache = {}
        context_seed = int(config['inner_fold_seed']) + fold * 10000
        capacity = deep.cross_validate_candidates(
            deep.candidates(config), training, raw, perturbation, labels,
            original_index, view_names, view_families, config, device, reporter,
            context_seed, cache)
        name, _ = deep.choose_candidate(capacity, 'latent_56__base', config['selection_rule'])
        width = int(next(v for v in capacity if v['candidate_name'] == name)['candidate']['latent_width'])
        mechanisms = deep.cross_validate_candidates(
            deep.candidates(config, width), training, raw, perturbation, labels,
            original_index, view_names, view_families, config, device, reporter,
            context_seed, cache)
        name, _ = deep.choose_candidate(mechanisms, f'latent_{width}__base', config['selection_rule'])
        result = next(v for v in mechanisms if v['candidate_name'] == name)
        candidate = deep.Candidate(**result['candidate'])
        epochs = int(result['selected_epoch_median'])
        predictions = []
        for seed in config['outer_ensemble_seeds']:
            model = deep.fit_fixed_epochs(candidate, raw, labels, training,
                original_index, config, device, int(seed) + fold * 100000, epochs)
            predictions.append(deep.predict_values(model, raw[validation, original_index],
                               device, int(config['training']['batch_size'])))
            del model
        oof[validation] = np.mean(predictions, axis=0)
        choices.append({'outer_fold':fold, 'selected_candidate_name':name,
                        'selected_candidate':asdict(candidate), 'selected_epochs':epochs})
    frequencies = Counter(v['selected_candidate_name'] for v in choices)
    highest = max(frequencies.values())
    candidates = {v['selected_candidate_name']:deep.Candidate(**v['selected_candidate']) for v in choices}
    final = sorted([candidates[name] for name,n in frequencies.items() if n == highest],
                   key=lambda v:(v.complexity_rank,v.latent_width,v.name))[0]
    epochs = int(np.median([v['selected_epochs'] for v in choices if v['selected_candidate_name'] == final.name]))
    population = np.arange(len(labels))
    models = [deep.fit_fixed_epochs(final, raw, labels, population, original_index,
              config, device, int(seed), epochs) for seed in config['final_model_seeds']]
    return {'oof':oof, 'models':models, 'outer_choices':choices,
            'final_candidate':asdict(final), 'final_epochs':epochs}


def fit_xgboost_multiview(physical, intensity, population, spec, config, seeds,
                         selection_seed, selected_definitions=None):
    """Train one branch on the specified training patients only.

    If definitions are provided they must have been selected inside this same
    training population. Supplying a set selected on all patients to an outer
    training fold would invalidate that fold's held-out evaluation.
    """
    population = np.asarray(population, dtype=int)
    if selected_definitions is None:
        state = selection.fit_selection_state(physical, physical.labels, population,
                    config, selection.XGBoostBackend(), int(selection_seed))
        candidate = selection.Candidate(k=30, stability_lambda=0.0)
        definitions, _ = selection.select_definitions(state, candidate)
    else:
        definitions = np.asarray(selected_definitions, dtype=int)
    if (definitions.shape != (30,) or len(np.unique(definitions)) != 30
            or definitions.min() < 0 or definitions.max() >= physical.values.shape[-1]):
        raise ValueError('The locked branch requires 30 distinct valid definitions')
    scaler = selection.Standardizer.fit(selection.flatten_clean(physical, population, definitions))
    values, y, weights = xgboost_branch.training_data(physical, intensity, population,
        definitions, spec, scaler, float(config['class_weight_exponent']))
    models = [xgboost_branch.fit_weighted_xgboost(values,y,weights,int(seed),config)
              for seed in seeds]
    return {'models':models, 'standardizer':scaler, 'definitions':definitions}


def fit_final_decision(xgb_oof, deep_oof, labels, seed=20260891):
    """Fit the final decision layer from pooled training-cohort base OOF predictions."""
    return _fit_decision(xgb_oof, deep_oof, labels, seed+110000, seed+790000, seed+300002)


def _fit_decision(xgb, deep_prob, y, xgb_seed, deep_seed, fusion_seed):
    xs = calibration.CalibrationSpec('temperature',0.0)
    ds = calibration.CalibrationSpec('vector',1.0)
    fs = calibration.FusionSpec('stack',(1.0,'balanced'))
    xc = calibration.fit_calibrator(xs,xgb,y,xgb_seed)
    dc = calibration.fit_calibrator(ds,deep_prob,y,deep_seed)
    values = np.stack([calibration.predict_calibrator(xs,xc,xgb),
                       calibration.predict_calibrator(ds,dc,deep_prob)],axis=1)
    head = calibration.fit_fusion(fs,values,y,fusion_seed)
    return {'xgb_spec':xs,'xgb_calibrator':xc,'deep_spec':ds,
            'deep_calibrator':dc,'fusion_spec':fs,'fusion_model':head}


def _calibrated_probabilities(assets, xgb, deep_prob):
    return np.stack([
        calibration.predict_calibrator(assets['xgb_spec'],assets['xgb_calibrator'],xgb),
        calibration.predict_calibrator(assets['deep_spec'],assets['deep_calibrator'],deep_prob)
    ],axis=1)


def predict_decision(assets, xgb, deep_prob):
    values = _calibrated_probabilities(assets, xgb, deep_prob)
    return calibration.predict_fusion(assets['fusion_spec'], assets['fusion_model'], values)


def fit_outer_heads(xgb_train, deep_train, y_train, xgb_test, deep_test, seed):
    """Score one outer split from inner OOF training probabilities and outer test probabilities."""
    assets = _fit_decision(xgb_train, deep_train, y_train, seed, seed+1, seed+4)
    train = _calibrated_probabilities(assets, xgb_train, deep_train)
    test = _calibrated_probabilities(assets, xgb_test, deep_test)
    spec = assets['fusion_spec']
    xgb_head = calibration.fit_fusion(spec, train[:, :1], y_train, seed+2)
    deep_head = calibration.fit_fusion(spec, train[:, 1:], y_train, seed+3)
    return {
        'xgboost_raw': xgb_test,
        'deep_raw': deep_test,
        'xgboost_matched_head': calibration.predict_fusion(spec, xgb_head, test[:, :1]),
        'deep_matched_head': calibration.predict_fusion(spec, deep_head, test[:, 1:]),
        'equal_average_raw': calibration.normalize_probabilities((xgb_test + deep_test) / 2),
        'equal_average_calibrated': calibration.normalize_probabilities(test.mean(axis=1)),
        'drfnet_outer_isolated': calibration.predict_fusion(spec, assets['fusion_model'], test),
    }


def predict_xgboost(clean, branch):
    values = np.take(clean, branch['definitions'], axis=2).astype(np.float64)
    values = branch['standardizer'].transform(values.reshape(len(clean), -1))
    return calibration.normalize_probabilities(np.mean([
        model.predict_proba(values) for model in branch['models']
    ], axis=0))


def _outer_inner_oof(raw, cube, choice, original_index, spec, settings, outer, device):
    """Generate meta-training inputs with every outer-test row already excluded."""
    labels = cube.labels
    meta = settings['meta_cross_validation']
    deep_config = settings['deep']
    xgb_config = {**settings['selection'], 'xgboost': settings['xgboost']}
    candidate = deep.Candidate(**choice['selected_candidate'])
    splitter = StratifiedKFold(meta['inner_folds'], shuffle=True,
                               random_state=meta['split_seed'] + outer)
    inner_xgb = np.full((len(labels), 3), np.nan)
    inner_deep = np.full_like(inner_xgb, np.nan)
    for inner, (training, validation) in enumerate(splitter.split(labels, labels)):
        seed_offset = outer * 100000 + inner * 1000
        seed_predictions = []
        for seed in deep_config['outer_ensemble_seeds']:
            model = deep.fit_fixed_epochs(
                candidate, raw, labels, training, original_index, deep_config,
                device, seed + seed_offset, choice['selected_epochs'])
            seed_predictions.append(deep.predict_values(
                model, raw[validation, original_index], device,
                deep_config['training']['batch_size']))
        inner_deep[validation] = calibration.normalize_probabilities(
            np.mean(seed_predictions, axis=0))
        branch = fit_xgboost_multiview(
            cube, raw, training, spec, xgb_config,
            [seed + seed_offset for seed in settings['classifier_seeds']],
            meta['selector_seed'] + outer * 10000 + inner * 100)
        inner_xgb[validation] = predict_xgboost(cube.clean[validation], branch)
    if not (np.isfinite(inner_xgb).all() and np.isfinite(inner_deep).all()):
        raise RuntimeError('Inner OOF predictions are incomplete')
    return inner_xgb, inner_deep


def train(raw, physical, outer_folds, original_index, shifts_hu, settings,
          device='cpu', reporter=None):
    """Train from patient-aligned feature cubes, and return OOF and final fitted objects.

    The caller supplies one row per patient and an outer-fold assignment.
    Every outer meta head uses fresh inner OOF predictions from its own
    training population. The separate final head uses pooled training OOF.
    """
    raw = np.asarray(raw)
    folds = np.asarray(outer_folds)
    labels = np.asarray(physical.labels)
    if raw.ndim != 4 or raw.shape != (len(labels), 39, 4, physical.values.shape[-1]):
        raise ValueError('Expected raw shape [patients, 39, 4, definitions]')
    if not isinstance(original_index, (int, np.integer)) or not 0 <= original_index < 39:
        raise ValueError('Supply the index of the original intensity view')
    if (physical.values.shape[1] != 15 or physical.clean_index != 0
            or not np.array_equal(raw[:, original_index], physical.clean)):
        raise ValueError('The first physical view must match the original intensity view')
    if folds.shape != labels.shape or not np.issubdtype(folds.dtype, np.integer):
        raise ValueError('Supply one integer outer fold per patient')
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) or set(labels) != {0, 1, 2}:
        raise ValueError('Expected integer labels for all three classes')
    if any(set(labels[folds == fold]) != {0, 1, 2} for fold in np.unique(folds)):
        raise ValueError('Every outer validation fold must contain all three classes')
    if not np.isfinite(raw).all():
        raise ValueError('Intensity features must be finite')
    xgb_config = {**settings['selection'], 'xgboost': settings['xgboost']}
    deep_config = settings['deep']
    augment = settings['augmentation']
    spec = next(s for s in xgboost_branch.candidate_specs(augment, shifts_hu, original_index)
                if s.max_abs_shift_hu == augment['locked_xgboost_max_abs_shift_hu'])
    device = torch.device(device)
    fitted_deep = train_deep_nested(
        raw, physical.values[:, 1:], labels, folds, original_index,
        physical.view_names[1:], physical.view_families[1:], deep_config, device, reporter)
    xgb_oof = np.empty((len(labels), 3))
    outputs = {}
    for choice in fitted_deep['outer_choices']:
        outer = choice['outer_fold']
        training = np.flatnonzero(folds != outer)
        test = np.flatnonzero(folds == outer)
        branch = fit_xgboost_multiview(
            physical, raw, training, spec, xgb_config, settings['classifier_seeds'],
            xgb_config['outer_fold_seed'] + outer * 100000 + 90000)
        xgb_oof[test] = predict_xgboost(physical.clean[test], branch)
        local = selection.FeatureCube(
            physical.public_ids[training], labels[training], physical.values[training],
            physical.view_names, physical.view_families, 0, physical.feature_names)
        inner_xgb, inner_deep = _outer_inner_oof(
            raw[training], local, choice, original_index, spec, settings, outer, device)
        fold_outputs = fit_outer_heads(
            inner_xgb, inner_deep, labels[training], xgb_oof[test],
            fitted_deep['oof'][test], settings['meta_cross_validation']['head_seed'] + outer)
        for name, values in fold_outputs.items():
            outputs.setdefault(name, np.empty((len(labels), 3)))[test] = values
    final_branch = fit_xgboost_multiview(
        physical, raw, np.arange(len(labels)), spec, xgb_config,
        settings['classifier_seeds'], xgb_config['outer_fold_seed'] + 9900000)
    final_decision = fit_final_decision(
        xgb_oof, fitted_deep['oof'], labels, settings['fusion']['final_decision_seed'])
    return {'oof': outputs, 'deep_models': fitted_deep['models'], 'xgb_branch': final_branch,
            'decision_assets': final_decision, 'outer_choices': fitted_deep['outer_choices'],
            'final_deep_candidate': fitted_deep['final_candidate'],
            'final_deep_epochs': fitted_deep['final_epochs']}
