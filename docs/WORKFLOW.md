# Workflow

1. Supply matched CT and reviewed tumor VOIs, or feature arrays prepared using
   the [input contract](INPUTS.md). Use patient-level outer folds and keep every
   view of a patient in the same partition.
2. In each outer training set, the Deep branch selects encoder capacity and
   then training mechanism in three-fold cross-validation. It refits three
   seed models to predict the outer test fold. The final Deep ensemble uses
   five seeds. Its configuration follows the modal/complexity rule, and its
   epoch count is the median for folds selecting that configuration.
3. Within each XGBoost training population, screen definitions using five-fold
   consensus and rank them using five folds by three TreeSHAP fits. Use the
   four-phase blocks for the 30 selected definitions. The branch fits five
   seed models and normalizes augmented-view weights per patient.
4. To evaluate fusion internally, generate three-fold inner OOF predictions
   separately for each outer training set. All models generating these
   probabilities are fitted within that outer training set. Fit the
   calibrators and logistic decision heads on these probabilities, then
   score the corresponding outer test fold using its held-out base
   probabilities. The seven returned OOF configurations cover each raw branch,
   each matched single-branch head, raw and calibrated equal averages, and
   DRFNet. This evaluation is conditional on the fixed K and intensity range.
5. For final inference, fit the decision layer from all training-cohort
   base OOF probabilities. Refit both base ensembles on all training patients
   and use the resulting objects for frozen inference on a new cohort.

Execute the workflow from the repository root with caller-supplied arrays:

```python
import json
from pathlib import Path

from drfnet import inference, physical_views, radiomics, selection, workflow

settings = json.loads(Path("configs/model_settings.json").read_text())
feature_names = tuple(Path("configs/feature_definitions.txt").read_text().splitlines())
_, shifts_hu, original = radiomics.augmentation_metadata()

# Supply raw, physical_values, patient_keys, labels, and outer_folds
# aligned to the same patients and to the documented phase/view orders.
cube = selection.FeatureCube(
    patient_keys, labels, physical_values,
    ("original", *physical_views.VIEW_NAMES),
    ("clean", *physical_views.VIEW_FAMILIES), 0, feature_names,
)
fit = workflow.train(raw, cube, outer_folds, original, shifts_hu, settings)
external = inference.predict(
    clean_external, fit["deep_models"], fit["xgb_branch"], fit["decision_assets"],
)
```

Evaluate each cohort separately with `drfnet.evaluation`. Use subtype-stratified
patient bootstrap intervals and paired resampling for method differences
(`evaluation.stratified_bootstrap`, `calibration.paired_bootstrap`).
These intervals condition on fixed predictions and quantify patient resampling
variation. Original patient inputs and fold assignments are needed for exact
study-number reproduction.
