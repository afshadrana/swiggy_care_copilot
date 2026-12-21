
import pandas as pd
import joblib

from pathlib import Path

from src.features import (
    create_delivery_features,
    create_delay_categories,
    create_customer_features,
    create_time_features
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"


def load_model(version=2):
    """Load a saved refund-risk model."""

    if version not in [1, 2]:
        raise ValueError("Model version must be 1 or 2.")

    model_path = MODEL_DIR / f"model_v{version}.pkl"

    saved_model = joblib.load(model_path)

    if version == 1:
        return {
            "model": saved_model,
            "risk_threshold": 0.5,
            "model_name": "Baseline XGBoost"
        }

    return saved_model


def prepare_features(df):
    """Create the same features used during model training."""

    df = df.copy()

    df = create_delivery_features(df)
    df = create_delay_categories(df)
    df = create_customer_features(df)
    df = create_time_features(df)

    return df


def add_customer_segments(df):
    """Add saved customer segments or predict for new customers."""

    df = df.copy()

    mapping_path = DATA_DIR / "customer_segments.csv"
    mapping = pd.read_csv(mapping_path)

    df = df.drop(columns=["segment"], errors="ignore")

    df = df.merge(
        mapping,
        on="customer_id",
        how="left"
    )

    # Find customers without an existing segment
    missing_mask = df["segment"].isna()

    if missing_mask.any():

        segmenter = joblib.load(
            MODEL_DIR / "segmenter.pkl"
        )

        features = segmenter["features"]
        scaler = segmenter["scaler"]
        kmeans = segmenter["model"]

        new_customers = (
            df.loc[missing_mask, ["customer_id"] + features]
            .drop_duplicates(subset="customer_id")
            .copy()
        )

        scaled_features = scaler.transform(
            new_customers[features]
        )

        new_customers["segment"] = kmeans.predict(
            scaled_features
        )

        new_mapping = new_customers[
            ["customer_id", "segment"]
        ]

        df = df.drop(columns=["segment"])

        df = df.merge(
            pd.concat([mapping, new_mapping], ignore_index=True)
            .drop_duplicates(subset="customer_id"),
            on="customer_id",
            how="left"
        )

    return df


def prepare_prediction_data(df, model):
    """Prepare model inputs in the exact training column order."""

    df = prepare_features(df)
    df = add_customer_segments(df)

    model_columns = list(model.feature_names_in_)

    missing_columns = [
        col for col in model_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing model features: {missing_columns}"
        )

    return df[model_columns]


def predict_one(order_dict, version=2):
    """Predict refund risk for one order."""

    saved_model = load_model(version)

    model = saved_model["model"]
    threshold = saved_model["risk_threshold"]

    order_df = pd.DataFrame([order_dict])

    X = prepare_prediction_data(order_df, model)

    probability = model.predict_proba(X)[0, 1]

    return {
        "refund_probability": round(float(probability), 4),
        "risk_level": (
            "HIGH" if probability >= threshold else "LOW"
        ),
        "risk_threshold": threshold,
        "model_version": version,
        "model_name": saved_model["model_name"]
    }


def predict_batch(input_csv, output_csv, version=2):
    """Predict refund risk for multiple orders from a CSV."""

    saved_model = load_model(version)

    model = saved_model["model"]
    threshold = saved_model["risk_threshold"]

    df = pd.read_csv(input_csv)

    X = prepare_prediction_data(df, model)

    probabilities = model.predict_proba(X)[:, 1]

    results = pd.DataFrame({
        "order_id": df["order_id"],
        "customer_id": df["customer_id"],
        "refund_probability": probabilities.round(4),
        "risk_level": [
            "HIGH" if p >= threshold else "LOW"
            for p in probabilities
        ],
        "risk_threshold": threshold,
        "model_version": version
    })

    output_path = Path(output_csv)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(output_path, index=False)

    print("Batch prediction completed.")
    print("Orders processed:", len(results))
    print("High-risk orders:", (results["risk_level"] == "HIGH").sum())
    print("Output saved:", output_path)

    return results
