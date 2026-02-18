from sklearn.pipeline import Pipeline

from processing.preprocessing_pipeline import build_preprocessing_pipeline


def build_modeling_pipeline(X, model, *, preprocessing_kwargs=None):
    """
    Składa preprocessing + model w jeden pipeline sklearn
    """

    preprocessing_kwargs = preprocessing_kwargs or {}

    preprocessing = build_preprocessing_pipeline(
        X,
        **preprocessing_kwargs
    )

    modeling_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", model)
    ])

    return modeling_pipeline
