
import pandas as pd
import re
from pathlib import Path
from src.predict import predict_one
from src.rag import retrieve

DATA_PATH = Path("data/processed/cleaned_orders.csv")


def get_order_details(order_id):
    """Retrieve essential details for a customer order."""

    # Validate order ID format
    if not isinstance(order_id, str) or not re.fullmatch(r"ORD\d{6}", order_id):
        return {
            "success": False,
            "error": "Invalid order ID format. Expected ORD followed by 6 digits."
        }

    # Load cleaned order data
    orders = pd.read_csv(DATA_PATH)

    # Find the requested order
    order = orders[orders["order_id"] == order_id]

    if order.empty:
        return {
            "success": False,
            "error": f"Order {order_id} was not found."
        }

    row = order.iloc[0]

    delay = int(row["actual_delivery_min"] - row["promised_eta_min"])

    return {
        "success": True,
        "order_id": order_id,
        "city": row["city"],
        "payment_mode": row["payment_mode"],
        "promised_delivery_min": int(row["promised_eta_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": delay,
        "order_value_inr": float(row["order_value_inr"]),
        "membership_level": row["membership_level"]
    }
def check_delay_compensation(order_id):
    """Calculate late delivery compensation using policy P01."""

    order_details = get_order_details(order_id)

    if not order_details["success"]:
        return order_details

    delay = order_details["delay_min"]

    if delay >= 60:
        compensation = 100
    elif delay >= 30:
        compensation = 50
    else:
        compensation = 0

    return {
        "success": True,
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": compensation,
        "policy_id": "P01"
    }
def predict_refund_risk(order_id):
    """Predict refund risk for a given order."""

    order_details = get_order_details(order_id)

    if not order_details["success"]:
        return order_details

    orders = pd.read_csv(DATA_PATH)

    order = orders[orders["order_id"] == order_id]

    order_dict = order.iloc[0].to_dict()

    prediction = predict_one(order_dict, version=2)

    return {
        "success": True,
        "order_id": order_id,
        "refund_probability": prediction["refund_probability"],
        "risk_level": prediction["risk_level"],
        "risk_threshold": prediction["risk_threshold"],
        "model_name": prediction["model_name"]
    }
def search_policy(query):
    """Search the policy handbook using semantic retrieval."""

    if not isinstance(query, str) or not query.strip():
        return {
            "success": False,
            "error": "Policy search query cannot be empty."
        }

    results = retrieve(query, k=3)

    return {
        "success": True,
        "query": query,
        "results": [
            {
                "policy_id": result["policy_id"],
                "text": result["text"],
                "similarity_score": round(float(result["score"]), 4)
            }
            for result in results
        ]
    }