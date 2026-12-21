
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days"
]


def create_customer_table(df):
    """Create one row per customer using three customer features."""

    customer_df = (
        df[["customer_id"] + FEATURES]
        .drop_duplicates(subset="customer_id")
        .reset_index(drop=True)
    )

    return customer_df



def evaluate_kmeans(customer_df):
    """Compare K-Means models and return the selected K=3 model."""

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(customer_df[FEATURES])

    results = []

    for k in range(2, 7):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X_scaled)

        results.append({
            "K": k,
            "Inertia": model.inertia_,
            "Silhouette Score": silhouette_score(X_scaled, labels)
        })

    results_df = pd.DataFrame(results)

    # Select K=3 based on the evaluation results.
    final_model = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    customer_df = customer_df.copy()
    customer_df["segment"] = final_model.fit_predict(X_scaled)

    return scaler, final_model, customer_df, results_df



if __name__ == "__main__":

    df = pd.read_csv("data/processed/featured_orders.csv")

    customer_df = create_customer_table(df)

    print("\n========== CUSTOMER TABLE ==========")
    print("Unique customers:", len(customer_df))
    print(customer_df.head())

    scaler, final_model, customer_df, results_df = evaluate_kmeans(customer_df)

    print("\n========== K-MEANS EVALUATION ==========")
    print(results_df.round(3).to_string(index=False))

if __name__ == "__main__":

    df = pd.read_csv("data/processed/featured_orders.csv")

    # Step 1: Create one row per customer
    customer_df = create_customer_table(df)

    # Step 2: Evaluate K-Means and fit final K=3 model
    scaler, final_model, customer_df, results_df = evaluate_kmeans(
        customer_df
    )

    print("\n========== K-MEANS EVALUATION ==========")
    print(results_df.round(3).to_string(index=False))

    # Step 3: Create customer-to-segment mapping
    customer_mapping = customer_df[["customer_id", "segment"]]

    # Step 4: Join segment information to all orders
    orders_model = df.merge(
        customer_mapping,
        on="customer_id",
        how="left"
    )

    # Step 5: Create customer segment profiles
    customer_profiles = (
        customer_df.groupby("segment")
        .agg(
            customer_count=("customer_id", "nunique"),
            avg_orders_90d=("orders_last_90d", "mean"),
            avg_order_value=("avg_order_value_inr", "mean"),
            avg_tenure_days=("customer_tenure_days", "mean")
        )
        .reset_index()
    )

    # Calculate refund rate using order-level data
    refund_profiles = (
        orders_model.groupby("segment")["refund_requested"]
        .mean()
        .mul(100)
        .reset_index(name="refund_rate_percent")
    )

    segment_profiles = customer_profiles.merge(
        refund_profiles,
        on="segment"
    )

    print("\n========== CUSTOMER SEGMENT PROFILES ==========")
    print(segment_profiles.round(2).to_string(index=False))

    # Step 6: Save processed datasets
    import os
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    orders_model.to_csv(
        "data/processed/orders_model.csv",
        index=False
    )

    customer_mapping.to_csv(
        "data/processed/customer_segments.csv",
        index=False
    )

    # Step 7: Save scaler and K-Means model
    joblib.dump(
        {
            "scaler": scaler,
            "model": final_model,
            "features": FEATURES,
            "selected_k": 3
        },
        "models/segmenter.pkl"
    )

    print("\n========== SAVED FILES ==========")
    print("Orders model:", orders_model.shape)
    print("Customer mapping:", customer_mapping.shape)
    print("Model saved: models/segmenter.pkl")
