# Input contract

No example clinical dataset is included. The tests generate unrelated toy
arrays in memory solely to check interfaces; they do not represent study data.

- `clean_features`: finite numeric tensor `[N,4,1502]`, consistent feature order
  across all patients/phases. No fitted standardization is applied before
  passing it to branch objects that already contain training-only transforms.
- `raw`: original 39 ROI intensity-augmentation tensor `[N,39,4,1502]`.
  Preserve the extraction arithmetic and record the original-view index.
- `FeatureCube`: combine the clean image and 14 physical views as
  `[N,15,4,1502]`. Use clean_index=0 for the training workflow. The clean
  features must match the original view in `raw`. Patient IDs are
  caller-local alignment keys; they are not copied into this repository.
- `labels`: integers 0/1/2 corresponding to KICH/KIRC/KIRP.
- `outer_folds`: caller-owned patient-disjoint fold assignments 0 through 4.
  A patient and every augmented view must remain in the same partition.

The default extraction settings and the ordered list of 1502 feature names
are supplied under `configs/`. Use `radiomics.extract_phase` to extract the
clean vector from a matching three-dimensional CT/mask pair. Use
`radiomics.extract_training_phase` for the 39 intensity views and 15 physical
views (including the clean view). Stack the four phase arrays along the phase
axis in `t1,t2,t3,t4` order, then stack patients on the first axis.
Nonzero mask values are treated
as tumor; a kidney-only or mixed kidney/tumor mask is not a valid tumor VOI.
Geometry and nonempty foreground are checked before extraction. The YAML
controls image resampling and discretization; raw CT values are in HU.

Do not replace physical or intensity perturbation features by multiplying or
shifting previously extracted radiomic values. Perturb the image/mask first,
then extract features. Do not add external features or labels when fitting
normalization, definition screening, calibration, or fusion.
