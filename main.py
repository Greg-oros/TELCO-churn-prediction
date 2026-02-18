import time
import pandas as pd

from processing.loader import load_csv
from processing.inspection import inspect_data, column_summary
from processing.cleaning import clean_data
from modeling.train import train_model
from processing.preprocessing_pipeline import build_preprocessing_pipeline


# =====================================================
# TRYBY PRACY APLIKACJI
# =====================================================

DEV_MODE = True
DEBUG_PREPROCESSING = False
TRAIN_MODE = True

assert not (DEBUG_PREPROCESSING and TRAIN_MODE), \
    "DEBUG_PREPROCESSING i TRAIN_MODE nie powinny być włączone jednocześnie"


# =====================================================
# USTAWIENIA WYŚWIETLANIA
# =====================================================

pd.set_option("display.width", None)
pd.set_option("display.max_columns", None)


# =====================================================
# MAIN
# =====================================================

def main():
    start_time = time.time()

    # -----------------------------------------
    # 1. Load
    # -----------------------------------------
    df = load_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

    # -----------------------------------------
    # 2. DEV: inspekcja danych
    # -----------------------------------------
    if DEV_MODE:
        inspect_data(df)
        column_summary(df)

    # -----------------------------------------
    # 3. Cleaning
    # -----------------------------------------
    df_clean = clean_data(df)
    print("\nPo czyszczeniu:")
    print(df_clean.head())

    # -----------------------------------------
    # 4. DEBUG: tylko preprocessing
    # -----------------------------------------
    if DEBUG_PREPROCESSING:
        print("\n🧪 DEBUG PREPROCESSING")

        X = df_clean.drop(columns=["Churn"])
        preprocessor = build_preprocessing_pipeline(X)
        X_ready = preprocessor.fit_transform(X)

        print("Shape po preprocessing:", X_ready.shape)
        print("⏱️ Czas wykonania:", round(time.time() - start_time, 2), "sek")
        return

    # -----------------------------------------
    # 5. TRAIN
    # -----------------------------------------
    if TRAIN_MODE:
        train_model(df_clean)

    # -----------------------------------------
    # 6. Czas całkowity
    # -----------------------------------------
    total_time = time.time() - start_time
    print(f"\n⏱️ Całkowity czas wykonania programu: {total_time:.2f} s")


# =====================================================
# ENTRYPOINT
# =====================================================

if __name__ == "__main__":
    main()
