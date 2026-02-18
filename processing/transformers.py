import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from typing import List, Optional


# =====================================================
# 1. WALIDACJA WEJŚCIA
# =====================================================

class SanityChecker(BaseEstimator, TransformerMixin):
    """
    Podstawowa walidacja danych wejściowych
    """
    def __init__(self, forbidden_cols: Optional[List[str]] = None):
        self.forbidden_cols = forbidden_cols or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        for col in self.forbidden_cols:
            if col in X.columns:
                raise ValueError(f"❌ Niedozwolona kolumna w danych: {col}")

        if X.shape[0] == 0:
            raise ValueError("❌ Pusty DataFrame")

        return X


# =====================================================
# 2. NAPRAWY TYPOW
# =====================================================

class NumericStringConverter(BaseEstimator, TransformerMixin):
    """
    Konwertuje kolumny numeryczne zapisane jako string
    """
    def __init__(self, cols: Optional[List[str]] = None):
        self.cols = cols or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cols:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce")
        return X


class ForceCategorical(BaseEstimator, TransformerMixin):
    """
    Wymusza typ kategoryczny (string)
    """
    def __init__(self, cols: Optional[List[str]] = None):
        self.cols = cols or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cols:
            if col in X.columns:
                X[col] = X[col].astype(str)
        return X


# =====================================================
# 3. NAPRAWY WARTOŚCI
# =====================================================

class ZeroToOneReplacer(BaseEstimator, TransformerMixin):
    """
    Zamienia 0 → 1 w wybranych kolumnach
    (np. tenure przed logarytmem)
    """
    def __init__(self, cols: Optional[List[str]] = None):
        self.cols = cols or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.cols:
            if col in X.columns:
                X[col] = X[col].replace(0, 1)
        return X


# =====================================================
# 4. SELEKTORY KOLUMN (AUTOMAT)
# =====================================================

class ColumnSelector(BaseEstimator, TransformerMixin):
    """
    Zwraca tylko wskazane kolumny
    """
    def __init__(self, cols: Optional[List[str]] = None):
        self.cols = cols or []

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not self.cols:
            return X
        return X[self.cols]
