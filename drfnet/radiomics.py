"""Computational kernels for the DRFNet research implementation."""


from __future__ import annotations
from hashlib import sha256
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import SimpleITK as sitk
from radiomics import featureextractor
from . import physical_views

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
PHASES = ('t1', 't2', 't3', 't4')
ROI_SHIFTS = tuple(range(-60, 61, 10))
ROI_CONTRASTS = (0.8, 1.0, 1.2)
REFERENCE_COLUMNS = []
PARAMETER_FILE = ""


def validate_geometry(image: sitk.Image, mask: sitk.Image) -> int:
    return physical_views.validate_geometry(image, mask)


def make_extractor() -> featureextractor.RadiomicsFeatureExtractor:
    if not REFERENCE_COLUMNS:
        configure()
    extractor = featureextractor.RadiomicsFeatureExtractor(PARAMETER_FILE)
    logging.getLogger('radiomics').setLevel(logging.ERROR)
    return extractor


def extract_phase(ct_path: Path, mask_path: Path) -> tuple[pd.DataFrame, int]:
    image = sitk.ReadImage(str(ct_path))
    mask = sitk.ReadImage(str(mask_path))
    foreground = validate_geometry(image, mask)
    binary_mask = sitk.Cast(mask != 0, sitk.sitkUInt8)
    binary_mask.CopyInformation(mask)
    features = _extract_vector(make_extractor(), image, binary_mask)
    return pd.DataFrame([features], columns=REFERENCE_COLUMNS), foreground


def _extract_vector(extractor, image, binary_mask):
    values = extractor.execute(image, binary_mask, label=1)
    features = {key: value for (key, value) in values.items() if not key.startswith('diagnostics_')}
    if set(features) != set(REFERENCE_COLUMNS):
        missing = sorted(set(REFERENCE_COLUMNS) - set(features))
        extra = sorted(set(features) - set(REFERENCE_COLUMNS))
        raise RuntimeError(f'feature column mismatch: found={len(features)} expected={len(REFERENCE_COLUMNS)} missing={missing[:8]} extra={extra[:8]}')
    numeric = np.asarray([features[column] for column in REFERENCE_COLUMNS], dtype=np.float64)
    if numeric.shape != (len(REFERENCE_COLUMNS),) or not np.isfinite(numeric).all():
        bad = [REFERENCE_COLUMNS[index] for index in np.flatnonzero(~np.isfinite(numeric))[:8]]
        raise RuntimeError(f'non-finite features: {bad}')
    return numeric


def augmentation_name(shift: int, contrast: float) -> str:
    if shift == 0 and contrast == 1.0:
        return 'original'
    if shift == 0:
        return f'contrast_{contrast:.1f}'.replace('.', 'p')
    direction = 'p' if shift > 0 else 'm'
    if contrast == 1.0:
        return f'enhance_{direction}{abs(shift)}'
    contrast_text = f'{contrast:.1f}'.replace('.', 'p')
    return f'enhance_{direction}{abs(shift)}_contrast_{contrast_text}'


def apply_legacy_augmentation(image_array: np.ndarray, mask_array: np.ndarray, shift: int, contrast: float) -> np.ndarray:
    """Reproduce the integer-HU arithmetic used by the prior study code."""
    enhanced = image_array.copy()
    if shift != 0:
        enhanced[mask_array] += shift
    if contrast != 1.0:
        roi = enhanced[mask_array]
        roi_mean = roi.mean(dtype=np.float64)
        enhanced[mask_array] = roi_mean + (roi - roi_mean) * contrast
    return enhanced


def augmentation_metadata():
    names, shifts = zip(*[(augmentation_name(shift, contrast), shift)
                          for shift in ROI_SHIFTS for contrast in ROI_CONTRASTS])
    return names, np.asarray(shifts), names.index('original')


def deterministic_view_seed(patient_key, phase, view_name):
    if phase not in PHASES or view_name not in physical_views.VIEW_NAMES:
        raise ValueError('Unknown phase or physical view')
    namespace = 'renal_3cttypes/zy_stage03/physical_perturbation14/v1'
    token = '\\0'.join((namespace, str(patient_key), phase, view_name))
    return int.from_bytes(sha256(token.encode('utf-8')).digest()[:8], 'big')


def extract_training_phase(ct_path, mask_path, patient_key, phase):
    """Extract one phase into [39,F] intensity and [15,F] physical views."""
    if phase not in PHASES:
        raise ValueError('Expected phase t1, t2, t3 or t4')
    image = sitk.ReadImage(str(ct_path))
    mask = sitk.ReadImage(str(mask_path))
    validate_geometry(image, mask)
    mask = physical_views.binary_mask(mask)
    extractor = make_extractor()
    clean = _extract_vector(extractor, image, mask).astype(np.float32)
    image_array = sitk.GetArrayFromImage(image)
    foreground = sitk.GetArrayViewFromImage(mask) != 0
    intensity = []
    for shift in ROI_SHIFTS:
        for contrast in ROI_CONTRASTS:
            if shift == 0 and contrast == 1.0:
                intensity.append(clean)
                continue
            array = apply_legacy_augmentation(image_array, foreground, shift, contrast)
            augmented = sitk.GetImageFromArray(array)
            augmented.CopyInformation(image)
            intensity.append(_extract_vector(extractor, augmented, mask).astype(np.float32))
    physical = [clean]
    for spec in physical_views.VIEW_SPECS:
        seed = deterministic_view_seed(patient_key, phase, spec['name'])
        augmented, roi, _ = physical_views.materialize_view(image, mask, spec, seed)
        physical.append(_extract_vector(extractor, augmented, roi).astype(np.float32))
    return np.stack(intensity), np.stack(physical)


def configure(parameters=None, feature_names=None):
    """Set caller-owned extraction settings and immutable feature order."""
    global PARAMETER_FILE, REFERENCE_COLUMNS
    columns = (CONFIGS / 'feature_definitions.txt').read_text().splitlines() if feature_names is None else list(feature_names)
    if len(columns) != 1502 or len(set(columns)) != 1502 or any(not c for c in columns):
        raise ValueError("Expected 1502 unique feature definitions")
    PARAMETER_FILE = str(parameters if parameters is not None else CONFIGS / 'pyradiomics_full1502_1mm.yaml')
    REFERENCE_COLUMNS = columns
