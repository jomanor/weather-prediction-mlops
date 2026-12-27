"""Serializable convex MOS residual blend regressor (HGB + Ridge).

Kept in its own lightweight module (numpy + sklearn.base only, zero pymongo or
training-loop side effects) so ``joblib.load`` inside ``pipeline.inference``
can deserialise blended temperature artifacts cleanly without importing
``pipeline.train``.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


def solve_convex_blend_weight(
    pred_primary,
    pred_linear,
    y_true,
    *,
    min_weight: float = 0.5,
    max_weight: float = 1.0,
) -> float:
    """Closed-form bounded convex weight ``w in [min_weight, max_weight]``.

    Minimises ``||w * pred_primary + (1 - w) * pred_linear - y_true||_2^2``
    on the purged validation split. Returns ``1.0`` (pure primary) whenever
    the two models are indistinguishable or inputs contain non-finite rows.
    """
    p_prim = np.asarray(pred_primary, dtype=np.float64)
    p_lin = np.asarray(pred_linear, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)

    valid = np.isfinite(p_prim) & np.isfinite(p_lin) & np.isfinite(y)
    if not np.any(valid):
        return 1.0

    diff = p_prim[valid] - p_lin[valid]
    denom = float(np.dot(diff, diff))
    if denom <= 1e-12:
        return 1.0

    residual = y[valid] - p_lin[valid]
    w_star = float(np.dot(diff, residual) / denom)
    return float(np.clip(w_star, float(min_weight), float(max_weight)))


class ResidualBlendRegressor(BaseEstimator, RegressorMixin):
    """Convex MOS blend of a primary tree estimator and a linear Ridge estimator.

    Computes ``weight * primary.predict(X) + (1 - weight) * linear.predict(X)``.
    Adding a small linear Ridge component prevents tree leaf-boundary clipping
    on extreme heatwaves and cold snaps outside the training range while
    retaining the non-linear accuracy of ``HistGradientBoostingRegressor``.
    """

    def __init__(self, primary, linear, weight: float = 0.85):
        self.primary = primary
        self.linear = linear
        self.weight = float(weight)

    def fit(self, X, y):
        self.primary.fit(X, y)
        self.linear.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict(self, X) -> np.ndarray:
        p_primary = np.asarray(self.primary.predict(X), dtype=np.float64)
        p_linear = np.asarray(self.linear.predict(X), dtype=np.float64)
        w = float(self.weight)
        return w * p_primary + (1.0 - w) * p_linear


#: Public alias so callers referencing either name find the same picklable class.
RidgeBlendRegressor = ResidualBlendRegressor
