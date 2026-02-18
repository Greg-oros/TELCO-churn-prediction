import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.linear_model import LogisticRegression

from modeling.model_pipeline import build_modeling_pipeline
from sklearn.linear_model import RidgeClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COL = "Churn"


def train_model(df: pd.DataFrame):
    # -----------------------------------------
    # 1. Split X / y
    # -----------------------------------------
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # -----------------------------------------
    # 2. Model (łatwa podmiana)
    # -----------------------------------------
    # model = LogisticRegression(
    #     max_iter=1000,
    #     random_state=RANDOM_STATE
    # )
    # model = RidgeClassifier()
    # model = SGDClassifier(random_state=42)
    # model = DecisionTreeClassifier(max_depth=5, random_state=42)
    # model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model = GradientBoostingClassifier(random_state=42)
    # -----------------------------------------
    # 3. Pipeline
    # -----------------------------------------
    pipeline = build_modeling_pipeline(X_train, model)

    print("🔄 Trening modelu...")
    pipeline.fit(X_train, y_train)
    print("✅ Model wytrenowany")

    # -----------------------------------------
    # 4. Predykcja
    # -----------------------------------------
    y_pred = pipeline.predict(X_test)

    # -----------------------------------------
    # 5. Metryki
    # -----------------------------------------
    print("\n📊 Accuracy:")
    print(accuracy_score(y_test, y_pred))

    print("\n📄 Classification report:")
    print(classification_report(y_test, y_pred))

    print("\n🧩 Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    return pipeline
