# DRFNet

Code-only research implementation of dual-branch late fusion of four-phase CT
radiomics for renal cell carcinoma subtype classification.

This repository contains the core computational pipeline, extraction and
model settings, and a documented input interface for research use. Reproducing
the study's numerical results requires the original authorized inputs.

## Scope

| Component | Module |
|---|---|
| CT/mask geometry and 1502-feature extraction | `drfnet.radiomics`, extraction YAML |
| Physical perturbations and legacy ROI-HU arithmetic | `drfnet.physical_views`, `drfnet.radiomics` |
| Shared/private phase encoders and residual classifier | `drfnet.common`, `drfnet.deep` |
| Training-only definition screening and TreeSHAP ranking | `drfnet.selection` |
| Patient-weighted augmented XGBoost fitting | `drfnet.xgboost_branch` |
| Calibration, log-ratio transformation and late fusion | `drfnet.calibration`, `drfnet.workflow` |
| Internal cross-validation with outer-fold isolation for fusion | `drfnet.workflow` |
| Frozen inference for an independent cohort | `drfnet.inference` |
| Per-cohort metrics, patient bootstrap and paired differences | `drfnet.evaluation`, `drfnet.calibration` |

The class order is **KICH, KIRC, KIRP**. Phase order is **unenhanced, arterial,
venous/nephrographic, delayed**, represented by t1 through t4. The Deep input
contains 1502 definitions per phase (6008 coordinates). The locked XGBoost
branch uses 30 definitions, with all four phases retained (120 coordinates).

## Installation

Use Python 3.10. Install an appropriate PyTorch 2.6 build for your platform,
then install the other dependencies:

```bash
python -m pip install -r requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1 python -m unittest discover -s tests
```

The study used PyTorch 2.6.0 with CUDA 11.8. The included tests exercise feature
extraction, training, inference and evaluation on generated inputs on CPU.
PyRadiomics may require a C compiler and Python development headers if a
compatible wheel is unavailable for your platform.

## Inputs and use

See [the input contract](docs/INPUTS.md) and [workflow notes](docs/WORKFLOW.md).
Users must supply legally obtained CT/VOIs or consistently extracted feature
tensors, patient-level training folds, and labels for training/evaluation.
Model objects used for inference must be trained by the user or obtained under
separate, explicitly authorized arrangements.

```python
from drfnet.inference import predict

# Caller-supplied features and fitted objects, not files in this repository.
probabilities = predict(clean_features, deep_models, xgb_branch, decision_assets)
```

Training functions do not use external labels. Inference accepts no labels.
Evaluate each independent cohort separately with `drfnet.evaluation`; do not
pool cohorts to choose calibrators, seed combinations, or decision rules.

## Availability

No CT, masks, clinical/pathology records, feature values, patient identifiers,
fold lists, patient-level predictions, or trained/fitted artifacts are bundled.
This also excludes neural checkpoints, tree models, selected-feature assets,
normalization statistics, calibration coefficients and fusion coefficients.
This repository does not imply that any such asset can be requested or shared.
Any controlled access must follow the finalized manuscript availability terms.

Third-party comparison systems and nnU-Net segmentation weights are not
redistributed. This package begins from supplied, reviewed tumor VOIs; see
[implementation coverage](docs/COVERAGE.md) for the remaining scope boundaries.

## Third-party software

Dependencies retain their respective licenses. See
[third-party notices](THIRD_PARTY_NOTICES.md).
