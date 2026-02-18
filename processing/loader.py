import pandas as pd
from config import DATA_DIR


def load_csv(filename: str) -> pd.DataFrame:
    file_path = DATA_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku: {file_path}")


    return pd.read_csv(file_path)
