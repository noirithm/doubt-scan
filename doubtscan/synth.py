"""Synthetic two-hospital scores so the whole pipeline runs without PhysioNet/BIMCV access."""
import numpy as np

LABELS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion", "Emphysema",
          "Fibrosis", "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Pleural_Thickening"]
PREV = np.array([.10, .14, .07, .05, .12, .03, .04, .03, .06, .08, .02, .06])


def make(n, site, seed):
    """site 'A' = source hospital; 'B' = shifted hospital (weaker separation, bias)."""
    rng = np.random.default_rng(seed)
    sep, sig, bias = (3.2, 1.0, 0.0) if site == "A" else (2.4, 1.3, -0.5)
    Y = (rng.random((n, len(PREV))) < PREV).astype(int)
    z = (2 * Y - 1) * sep + rng.normal(0, sig, Y.shape) + bias
    S = 1 / (1 + np.exp(-z))
    return S, Y
