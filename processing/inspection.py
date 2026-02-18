import pandas as pd


def inspect_data(df: pd.DataFrame) -> None:
    print("Nagłówek:")
    print(df.head())
    print("\nOgon:")
    print(df.tail())

    print("\nTypy danych:")
    print(df.dtypes)

    nan_counts = df.isna().sum()
    print("\nKolumny z NaN:")
    print(nan_counts[nan_counts > 0])

    zero_counts = (df.select_dtypes("number") == 0).sum()
    print("\nKolumny z zerami:")
    print(zero_counts[zero_counts > 0])


def column_summary(df: pd.DataFrame) -> None:
    summary = pd.DataFrame({
        "Kolumna": df.columns,
        "Typ": df.dtypes.values,
        "Unikalne": [df[col].nunique() for col in df.columns],
        "Brakujące": df.isnull().sum().values,
        "Brakujące %": (df.isnull().sum() / len(df) * 100).values
    })

    print(summary)

    if "Contract" in df.columns and "Churn" in df.columns:
        print("\nChurn wg Contract:")
        print(pd.crosstab(df["Contract"], df["Churn"]))
