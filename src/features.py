import pandas as pd


def create_delivery_features(df):
    """Create delivery-related features."""

    df = df.copy()

    # Calculate delivery delay
    df["delivery_delay_min"] = (
        df["actual_delivery_min"] - df["promised_eta_min"]
    )

    # Identify delayed orders
    df["is_delayed"] = (
        df["delivery_delay_min"] > 0
    ).astype(int)

    return df
def create_delay_categories(df):
    """Categorize orders based on delivery delay."""

    df = df.copy()

    conditions = [
        df["delivery_delay_min"] <= 0,
        df["delivery_delay_min"].between(1, 15),
        df["delivery_delay_min"].between(16, 30),
        df["delivery_delay_min"] > 30
    ]

    categories = [
        "On Time",
        "Slight Delay",
        "Moderate Delay",
        "Severe Delay"
    ]

    df["delay_category"] = pd.Series(
        "On Time",
        index=df.index,
        dtype="object"
    )

    df.loc[conditions[1], "delay_category"] = categories[1]
    df.loc[conditions[2], "delay_category"] = categories[2]
    df.loc[conditions[3], "delay_category"] = categories[3]

    return df
    """Categorize orders based on delivery delay."""

    df = df.copy()

    conditions = [
        df["delivery_delay_min"] <= 0,
        df["delivery_delay_min"].between(1, 15),
        df["delivery_delay_min"].between(16, 30),
        df["delivery_delay_min"] > 30
    ]

    categories = [
        "On Time",
        "Slight Delay",
        "Moderate Delay",
        "Severe Delay"
    ]

    df["delay_category"] = pd.Series(
        pd.Categorical(
            pd.cut(
                df["delivery_delay_min"],
                bins=[-float("inf"), 0, 15, 30, float("inf")],
                labels=categories
            ),
            index=df.index
        ),
        index=df.index
    )

    return df
def create_customer_features(df):
    """Categorize customers based on recent order activity."""

    df = df.copy()

    conditions = [
        df["orders_last_90d"] <= 5,
        df["orders_last_90d"].between(6, 12),
        df["orders_last_90d"] > 12
    ]

    categories = [
        "Low Activity",
        "Medium Activity",
        "High Activity"
    ]

    df["customer_activity"] = "Low Activity"

    df.loc[conditions[1], "customer_activity"] = categories[1]
    df.loc[conditions[2], "customer_activity"] = categories[2]

    return df
def create_time_features(df):
    """Categorize orders based on order hour."""

    df = df.copy()

    conditions = [
        df["order_hour"].between(10, 11),
        df["order_hour"].between(12, 16),
        df["order_hour"].between(17, 23)
    ]

    categories = [
        "Morning",
        "Afternoon",
        "Evening/Night"
    ]

    df["order_time_category"] = "Other"

    df.loc[conditions[0], "order_time_category"] = categories[0]
    df.loc[conditions[1], "order_time_category"] = categories[1]
    df.loc[conditions[2], "order_time_category"] = categories[2]

    return df
if __name__ == "__main__":
    df = pd.read_csv("data/processed/cleaned_orders.csv")
    
    featured_df = create_delivery_features(df)
    featured_df = create_delay_categories(featured_df)

    print("\n========== DELAY CATEGORIES ==========")
    print(featured_df["delay_category"].value_counts())
    
    featured_df = create_customer_features(featured_df)
    featured_df = create_time_features(featured_df)

    print("\n========== ORDER TIME CATEGORY ==========")
    print(featured_df["order_time_category"].value_counts())
    print("\n========== CUSTOMER ACTIVITY ==========")
    print(featured_df["customer_activity"].value_counts())
    print("\n========== DELIVERY FEATURES ==========")
    print(
        featured_df[
            [
                "actual_delivery_min",
                "promised_eta_min",
                "delivery_delay_min",
                "is_delayed"
            ]
        ].head(10)
    )

    print("\nDelayed orders:", featured_df["is_delayed"].sum())
    # Save engineered dataset
    featured_df.to_csv(
        "data/processed/featured_orders.csv",
        index=False
    )

    print("\nEngineered dataset saved successfully!")
    print("Final shape:", featured_df.shape)
    print("\n========== REFUND RATE BY DELAY CATEGORY ==========")

    refund_by_delay = (
         featured_df.groupby("delay_category")["refund_requested"]
        .mean() * 100
)

    print(refund_by_delay.round(2))