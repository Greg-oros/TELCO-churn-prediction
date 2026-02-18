import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from processing.transformers import (
    SanityChecker,
    NumericStringConverter,
    ForceCategorical,
    ZeroToOneReplacer
)


# =====================================================
# KONFIGURACJA DOMYŚLNA (MOŻE BYĆ NADPISANA)
# =====================================================

DEFAULT_FORCE_CATEGORICAL = ["SeniorCitizen"]
DEFAULT_NUMERIC_AS_STR = ["TotalCharges"]
DEFAULT_ZERO_FIX = ["tenure"]


# =====================================================
# PIPELINE FABRYKA
# =====================================================

def build_preprocessing_pipeline(
    X: pd.DataFrame,
    *,
    force_categorical=None,
    numeric_as_str=None,
    zero_fix=None
) -> Pipeline:
    """
    Buduje preprocessing pipeline na podstawie danych wejściowych
    """

    force_categorical = force_categorical or DEFAULT_FORCE_CATEGORICAL
    numeric_as_str = numeric_as_str or DEFAULT_NUMERIC_AS_STR
    zero_fix = zero_fix or DEFAULT_ZERO_FIX

    # -------------------------------------------------
    # 1. Wymuszenie semantyki
    # -------------------------------------------------
    X_tmp = X.copy()

    for col in force_categorical:
        if col in X_tmp.columns:
            X_tmp[col] = X_tmp[col].astype(str)

    for col in numeric_as_str:
        if col in X_tmp.columns:
            X_tmp[col] = pd.to_numeric(X_tmp[col], errors="coerce")

    # -------------------------------------------------
    # 2. Automatyczne wykrywanie typów
    # -------------------------------------------------
    num_features = X_tmp.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_features = X_tmp.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    if not num_features and not cat_features:
        raise ValueError("❌ Brak cech do preprocessing")

    # -------------------------------------------------
    # 3. Sub-pipeline numeryczny
    # -------------------------------------------------
    num_pipeline = Pipeline(steps=[
        ("zero_fix", ZeroToOneReplacer(cols=zero_fix)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # -------------------------------------------------
    # 4. Sub-pipeline kategoryczny
    # -------------------------------------------------
    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(
            handle_unknown="ignore",
            drop="if_binary",
            sparse_output=False
        ))
    ])

    # -------------------------------------------------
    # 5. ColumnTransformer
    # -------------------------------------------------
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_features),
            ("cat", cat_pipeline, cat_features)
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )

    # -------------------------------------------------
    # 6. GŁÓWNY PIPELINE
    # -------------------------------------------------
    preprocessing_pipeline = Pipeline(steps=[
        ("sanity_check", SanityChecker()),
        ("type_fix_numeric", NumericStringConverter(cols=numeric_as_str)),
        ("force_categorical", ForceCategorical(cols=force_categorical)),
        ("column_transform", column_transformer)
    ])

    return preprocessing_pipeline
