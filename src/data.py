
import pandas as pd


def read_orders():
    """Load the raw orders dataset."""
    file_path = "data/raw/orders.csv"
    df = pd.read_csv(file_path)
    return df


def read_tickets():
    """Load the raw customer tickets dataset."""
    file_path = "data/raw/tickets.csv"
    df = pd.read_csv(file_path)
    return df


def audit_orders(df):
    """Display a basic audit of the orders dataset."""

    print("\n========== DATASET SHAPE ==========")
    print(df.shape)

    print("\n========== COLUMN DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== DUPLICATE ROWS ==========")
    print(df.duplicated().sum())

    print("\n========== NUMERICAL SUMMARY ==========")
    print(df.describe())


def explore_orders(df):
    """Explore numerical patterns and refund behaviour."""

    # 1. Five-number summaries
    columns = [
        "order_value_inr",
        "delivery_distance_km",
        "actual_delivery_min",
        "restaurant_rating"
    ]

    print("\n========== FIVE-NUMBER SUMMARY ==========")
    print(
        df[columns].describe()
        .loc[["min", "25%", "50%", "75%", "max"]]
    )

    # 2. Most skewed numerical features
    numeric = df.select_dtypes(include="number")
    numeric = numeric.drop(columns=["refund_requested"])

    skewness = numeric.skew().sort_values(
        key=lambda x: x.abs(),
        ascending=False
    )

    print("\n========== NUMERICAL SKEWNESS ==========")
    print(skewness)

    # 3. IQR outlier counts
    print("\n========== IQR OUTLIER COUNTS ==========")

    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)

        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        outliers = ((df[col] < lower) | (df[col] > upper)).sum()

        print(f"{col}: {outliers}")

    # 4. Correlation with refund target
    print("\n========== CORRELATION WITH REFUND ==========")

    correlations = (
        numeric.join(df["refund_requested"])
        .corr()["refund_requested"]
        .drop("refund_requested")
        .sort_values(key=lambda x: x.abs(), ascending=False)
    )

    print(correlations)

    # 5. Refund rates by categories
    print("\n========== REFUND RATE BY CITY TIER ==========")
    print(df.groupby("city_tier")["refund_requested"].mean() * 100)

    print("\n========== REFUND RATE BY PAYMENT MODE ==========")
    print(df.groupby("payment_mode")["refund_requested"].mean() * 100)

    print("\n========== REFUND RATE BY WEATHER ==========")
    print(df.groupby("weather")["refund_requested"].mean() * 100)

def clean_orders(df):
    """Clean raw order data without modifying the original dataset."""

    # 1. Create a copy of the raw dataset
    df = df.copy()

    # 2. Remove exact duplicate rows
    df = df.drop_duplicates()

    # 3. Convert date from DD-MM-YYYY to datetime
    df["order_date"] = pd.to_datetime(
        df["order_date"],
        format="%d-%m-%Y"
    )

    # 4. Fill missing restaurant ratings with median
    rating_median = df["restaurant_rating"].median()
    df["restaurant_rating"] = df["restaurant_rating"].fillna(
        rating_median
    )

    # 5. Fill missing customer ages with median
    age_median = df["customer_age"].median()
    df["customer_age"] = df["customer_age"].fillna(
        age_median
    )

    # 6. Identify high-value orders using IQR
    q1 = df["order_value_inr"].quantile(0.25)
    q3 = df["order_value_inr"].quantile(0.75)

    iqr = q3 - q1
    upper_limit = q3 + (1.5 * iqr)

    df["is_high_value_order"] = (
        df["order_value_inr"] > upper_limit
    )

    return df


if __name__ == "__main__":
    orders = read_orders()
    tickets = read_tickets()

    print("Orders dataset:", orders.shape)
    print("Tickets dataset:", tickets.shape)

    audit_orders(orders)
    explore_orders(orders)

    # Clean the orders dataset
    cleaned_orders = clean_orders(orders)

    print("\n========== CLEANED DATA ==========")
    print("Shape:", cleaned_orders.shape)
    print("Missing values:", cleaned_orders.isnull().sum().sum())
    print("Duplicates:", cleaned_orders.duplicated().sum())
    print(
        "High-value orders:",
        cleaned_orders["is_high_value_order"].sum()
    )

    # Save cleaned data
    cleaned_orders.to_csv(
        "data/processed/cleaned_orders.csv",
        index=False
    )

    print("\nCleaned dataset saved successfully!")