"""End-to-end checks on generated arrays and a synthetic CT volume."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import SimpleITK as sitk
from sklearn.model_selection import StratifiedKFold
import torch

from drfnet import calibration, evaluation, inference, physical_views, radiomics, selection, workflow


SETTINGS = Path(__file__).resolve().parents[1] / 'configs' / 'model_settings.json'


class WorkflowTests(unittest.TestCase):
    def test_ordered_radiomics_extraction(self):
        rng = np.random.default_rng(113)
        volume = rng.integers(-80, 200, size=(20, 20, 20), dtype=np.int16)
        mask = np.zeros(volume.shape, dtype=np.uint8)
        mask[4:16, 4:16, 4:16] = 1
        with TemporaryDirectory() as folder:
            ct_path, mask_path = Path(folder)/'ct.nii.gz', Path(folder)/'mask.nii.gz'
            sitk.WriteImage(sitk.GetImageFromArray(volume), str(ct_path))
            sitk.WriteImage(sitk.GetImageFromArray(mask), str(mask_path))
            frame, foreground = radiomics.extract_phase(ct_path, mask_path)
            features = (SETTINGS.parent/'feature_definitions.txt').read_text().splitlines()
            self.assertEqual(list(frame.columns), features)
            self.assertEqual(foreground, int(mask.sum()))
            self.assertTrue(np.isfinite(frame.to_numpy()).all())
            image = sitk.GetImageFromArray(volume)
            roi = sitk.GetImageFromArray(mask)
            for spec in physical_views.VIEW_SPECS:
                view, changed_roi, _ = physical_views.materialize_view(image, roi, spec, 1234)
                self.assertGreater(physical_views.validate_geometry(view, changed_roi), 0)

    def test_training_to_frozen_prediction(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(164)
        settings = json.loads(SETTINGS.read_text())
        settings['deep']['training'].update(max_epochs=1, min_epochs=1, patience=1)
        settings['xgboost']['n_estimators'] = 2
        labels = np.repeat(np.arange(3), 15)
        raw = rng.normal(size=(len(labels), 39, 4, 44)).astype(np.float32)
        _, shifts, original = radiomics.augmentation_metadata()
        perturbation = raw[:, original:original+1] + rng.normal(
            0, 0.1, size=(len(labels), 14, 4, 44)).astype(np.float32)
        physical = selection.FeatureCube(
            np.arange(len(labels)), labels,
            np.concatenate([raw[:, original:original+1], perturbation], axis=1),
            ('original', *physical_views.VIEW_NAMES), ('clean', *physical_views.VIEW_FAMILIES),
            0, tuple(f'feature_{i}' for i in range(44)))
        folds = np.full(len(labels), -1)
        for fold, (_, test) in enumerate(StratifiedKFold(5).split(labels, labels)):
            folds[test] = fold

        class QuietProgress:
            def detail(self, message, completed, total):
                pass

        result = workflow.train(raw, physical, folds, original, shifts, settings,
                                reporter=QuietProgress())
        self.assertEqual(len(result['oof']), 7)
        self.assertEqual(len(result['deep_models']), 5)
        self.assertEqual(len(result['xgb_branch']['models']), 5)
        self.assertEqual(len(result['xgb_branch']['definitions']), 30)
        oof = result['oof']['drfnet_outer_isolated']
        np.testing.assert_allclose(oof.sum(axis=1), 1.0)
        held_out = rng.normal(size=(9, 4, 44)).astype(np.float32)
        probabilities = inference.predict(held_out, result['deep_models'], result['xgb_branch'],
                                          result['decision_assets'])
        for values in probabilities.values():
            self.assertEqual(values.shape, (9, 3))
            np.testing.assert_allclose(values.sum(axis=1), 1.0)
        scores = evaluation.metric_summary(np.repeat(np.arange(3), 3), probabilities['DRFNet'],
                                           settings['labels'], ece_bins=10)
        self.assertTrue(0 <= scores['macro_ovr_auc'] <= 1)
        self.assertIsNotNone(calibration.paired_bootstrap(
            labels, oof, {'xgb': result['oof']['xgboost_raw']}, 10, 7))


if __name__ == '__main__':
    unittest.main()
