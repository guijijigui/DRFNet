# DRFNet

DRFNet is a dual-branch late-fusion model for renal cell carcinoma subtype
classification using four-phase CT radiomics. This repository contains the core
pipeline, feature extraction and model settings, and input documentation.

## Scope

| Component | Module |
|---|---|
| CT/mask geometry and 1502-feature extraction | `drfnet.radiomics`, extraction YAML |
| Physical perturbations and tumor-VOI intensity augmentation | `drfnet.physical_views`, `drfnet.radiomics` |
| Shared/private phase encoders and residual classifier | `drfnet.common`, `drfnet.deep` |
| Training-only definition screening and TreeSHAP ranking | `drfnet.selection` |
| Patient-weighted augmented XGBoost fitting | `drfnet.xgboost_branch` |
| Calibration, log-ratio transformation and late fusion | `drfnet.calibration`, `drfnet.workflow` |
| Internal cross-validation with outer-fold isolation for fusion | `drfnet.workflow` |
| Frozen inference for an independent cohort | `drfnet.inference` |
| Per-cohort metrics, patient bootstrap and paired differences | `drfnet.evaluation`, `drfnet.calibration` |

The class order is **KICH, KIRC, KIRP**. Phase order is **unenhanced, arterial,
venous/nephrographic, delayed**, represented by t1 through t4. The Deep input
contains 1502 definitions per phase (6008 coordinates). The XGBoost branch uses
30 definitions across all four phases (120 coordinates).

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

The pipeline starts from four-phase CT with reviewed tumor VOIs, or from
consistently extracted radiomic features. Training requires patient-level fold
assignments and subtype labels. See the [input contract](docs/INPUTS.md),
[workflow notes](docs/WORKFLOW.md), and [implementation coverage](docs/COVERAGE.md).

For inference, pass the feature tensor and fitted model objects:

```python
from drfnet.inference import predict

probabilities = predict(clean_features, deep_models, xgb_branch, decision_assets)
```

For external evaluation, apply the fitted models and decision rules and compute
metrics separately for each cohort using `drfnet.evaluation`.

## Third-party software

Dependencies retain their respective licenses. See
[third-party notices](THIRD_PARTY_NOTICES.md).
