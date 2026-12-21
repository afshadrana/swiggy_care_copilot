
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

from src.text import preprocess

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "tickets.csv"
MODEL_PATH = BASE_DIR / "models" / "ticket_tfidf_v1.pkl"


def main():

    df = pd.read_csv(DATA_PATH)

    X = df["ticket_text"].apply(preprocess)
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Training tickets:", len(X_train))
    print("Testing tickets:", len(X_test))

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                random_state=42
            )
        )
    ])

    print("\nTraining TF-IDF Logistic Regression...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    labels = sorted(y.unique())

    print("\nACCURACY:", round(accuracy_score(y_test, predictions), 4))

    print(
        "\nMACRO F1:",
        round(f1_score(y_test, predictions, average="macro"), 4)
    )

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        predictions,
        labels=labels,
        zero_division=0
    ))

    print("\nCONFUSION MATRIX")
    print("Class order:", labels)
    print(confusion_matrix(y_test, predictions, labels=labels))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)
    print("Training vocabulary size:",
          len(model.named_steps["tfidf"].vocabulary_))


if __name__ == "__main__":
    main()
