import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class ZeroToOneReplacer(BaseEstimator, TransformerMixin):
    def __init__(self, cols=None):
        self.cols = cols or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cols:
            if col in X.columns:
                X[col] = X[col].replace(0, 1)
        return X


class BasicTypeFixer(BaseEstimator, TransformerMixin):
    def __init__(self, numeric_as_str=None):
        self.numeric_as_str = numeric_as_str or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.numeric_as_str:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce")
        return X
