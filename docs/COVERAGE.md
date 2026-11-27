# Implementation coverage

This repository provides the core computational implementation of DRFNet.

Included: ordered radiomics extraction, physical and ROI-HU augmentation,
Deep architecture and nested selection, XGBoost screening and augmented
fitting, outer-isolated internal fusion with matched single-branch heads,
final refitting and frozen independent-cohort inference, and statistical
evaluation.

Not bundled: clinical data, masks, feature matrices, training/test identities,
predictions, any fitted models/parameters, database adapters, portal code,
manual-review tables, logs, manuscript files, original experimental results,
or private filesystem paths.

The final-model attribution, ablation, adapted comparison methods, and final
figure-generation scripts are outside the scope of this repository.

The nnU-Net segmentation software is an upstream component, not the proposed
classifier. Follow its original software/license documentation and the
manuscript segmentation protocol when producing input VOIs. No segmentation
model or new segmentation-performance claim is part of this code package.
