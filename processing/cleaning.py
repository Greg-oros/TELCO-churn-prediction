import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Podstawowe czyszczenie danych surowych
    (bez feature engineeringu i bez skalowania)
    """
    df = df.copy()

    # TotalCharges: str -> numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Usunięcie customerID (identyfikator)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    return df
