"""Small interface checks using generated toy arrays, never clinical data."""
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from drfnet import common, deep, selection, calibration, evaluation, physical_views


class Interfaces(unittest.TestCase):
    def test_train_only_normalization(self):
        rng = np.random.default_rng(1)
        values = rng.normal(size=(9,39,4,12)).astype(np.float32)
        first = np.arange(6)
        mean,std = common.compute_normalization(values,first)
        values[6:] = 1e6
        new_mean,new_std = common.compute_normalization(values,first)
        np.testing.assert_array_equal(mean,new_mean)
        np.testing.assert_array_equal(std,new_std)

    def test_phase_model_output(self):
        model = deep.RobustOmicsNet(4,12,16,0.0)
        model.eval()
        result = deep.predict_values(model,np.zeros((2,4,12),np.float32),torch.device('cpu'),2)
        self.assertEqual(result.shape,(2,3))
        np.testing.assert_allclose(result.sum(axis=1),1.0,atol=1e-7)

    def test_any_phase_variance_failure(self):
        rng = np.random.default_rng(2)
        values = rng.normal(size=(12,4,4))
        values[:,2,0] = 5
        kept = selection.fit_corr_selector(values,np.arange(12),0.999)
        self.assertNotIn(0,kept)

    def test_reference_class_log_ratios(self):
        rng = np.random.default_rng(3)
        values = rng.uniform(0.1,1,size=(9,2,3))
        values /= values.sum(axis=2,keepdims=True)
        result = calibration.fusion_features(values).reshape(9,2,2)
        np.testing.assert_allclose(result[:,:,0],np.log(values[:,:,0]/values[:,:,1]))
        np.testing.assert_allclose(result[:,:,1],np.log(values[:,:,2]/values[:,:,1]))

    def test_paired_bootstrap_identical_inputs(self):
        rng = np.random.default_rng(4)
        y = np.tile(np.arange(3),6)
        p = rng.uniform(0.1,1,size=(18,3));p /= p.sum(axis=1,keepdims=True)
        result = calibration.paired_bootstrap(y,p,{'same':p},12,5)
        for item in result['same'].values():
            self.assertEqual(item['difference'],0.0)
            np.testing.assert_array_equal(item['ci95'],[0.0,0.0])

    def test_physical_view_count_and_configuration(self):
        self.assertEqual(len(physical_views.VIEW_SPECS),14)
        self.assertEqual(len(set(physical_views.VIEW_NAMES)),14)
        settings = json.loads((Path(__file__).resolve().parents[1]/'configs/model_settings.json').read_text())
        self.assertEqual(len(settings['deep']['outer_ensemble_seeds']),3)
        self.assertEqual(len(settings['deep']['final_model_seeds']),5)
        self.assertEqual(settings['selection']['consensus_fraction'],0.8)


if __name__ == '__main__':
    unittest.main()
