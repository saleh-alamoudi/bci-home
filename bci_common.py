"""Shared pieces for the counting BCI, so the saved model can be reloaded anywhere."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class TraceNorm(BaseEstimator, TransformerMixin):
    """Divide each covariance by its trace - makes the model blind to overall
    amplitude, so live data in different units still classifies correctly."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        tr = np.trace(X, axis1=1, axis2=2)[:, None, None]
        return X / np.where(tr == 0, 1.0, tr)
