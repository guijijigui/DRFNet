"""Frozen inference on caller-owned four-phase feature tensors, without labels."""
import numpy as np
import torch
from . import deep, calibration
from .workflow import predict_decision, predict_xgboost


def predict(clean_features, deep_models, xgb_branch, decision_assets,
            device='cpu', batch_size=128):
    """Return Deep, XGBoost, and DRFNet probabilities in KICH/KIRC/KIRP order.

    All model objects must be fitted beforehand on training patients. No
    calibration, feature selection, or threshold adjustment occurs here.
    Data and model objects are supplied by the caller; none are bundled.
    """
    x = np.asarray(clean_features)
    if x.ndim != 3 or x.shape[1] != 4 or not np.isfinite(x).all():
        raise ValueError('Expected finite [patients,4,definitions] features')
    if len(x) == 0 or not deep_models or not xgb_branch['models']:
        raise ValueError('Empty patients or model ensemble')
    device = torch.device(device)
    dp = calibration.normalize_probabilities(np.mean([
        deep.predict_values(model.to(device),x,device,batch_size) for model in deep_models
    ],axis=0))
    xp = predict_xgboost(x, xgb_branch)
    return {'Deep':dp,'XGBoost':xp,'DRFNet':predict_decision(decision_assets,xp,dp)}
