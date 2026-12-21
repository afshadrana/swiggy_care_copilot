
import logging
import tempfile
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import Response
from pydantic import BaseModel, Field

from src.agent import run_agent, classify_customer_ticket
from src.memory import Memory
from src.tools import get_order_details, predict_refund_risk
from src.predict import predict_batch


# --------------------------------------------------
# APPLICATION SETUP
# --------------------------------------------------

app = FastAPI(
    title="Swiggy Care Copilot API",
    description=(
        "AI-powered customer care assistant for "
        "refund risk prediction, ticket triage and "
        "policy-based answers."
    ),
    version="1.0.0"
)

BASE_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=LOG_DIR / "api.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)

# Temporary in-memory sessions for this API demo.
sessions = {}


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1, max_length=2000)


class TicketRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


# --------------------------------------------------
# REQUEST LOGGING
# --------------------------------------------------

@app.middleware("http")
async def log_requests(request, call_next):
    start_time = time.time()

    try:
        response = await call_next(request)
        duration = round(time.time() - start_time, 3)

        logger.info(
            "%s %s | status=%s | duration=%ss",
            request.method,
            request.url.path,
            response.status_code,
            duration
        )

        return response

    except Exception:
        logger.exception(
            "Request failed: %s %s",
            request.method,
            request.url.path
        )
        raise


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "Swiggy Care Copilot API"
    }


# --------------------------------------------------
# CUSTOMER CARE AGENT
# --------------------------------------------------

@app.post("/agent/chat")
def chat_with_agent(request: ChatRequest):

    session_id = request.session_id.strip()
    message = request.message.strip()

    if not session_id or not message:
        raise HTTPException(
            status_code=400,
            detail="Session ID and message cannot be empty."
        )

    if session_id not in sessions:
        sessions[session_id] = Memory()

    try:
        result = run_agent(
            message,
            sessions[session_id]
        )

        return {
            "session_id": session_id,
            **result
        }

    except Exception:
        logger.exception("Agent execution failed")
        raise HTTPException(
            status_code=500,
            detail="The customer care agent encountered an error."
        )


# --------------------------------------------------
# REAL-TIME REFUND RISK PREDICTION
# --------------------------------------------------

@app.post("/predict/refund/{order_id}")
def refund_prediction(order_id: str):

    try:
        result = predict_refund_risk(order_id.upper())

        if not result["success"]:
            raise HTTPException(
                status_code=404,
                detail=result["error"]
            )

        return result

    except HTTPException:
        raise

    except Exception:
        logger.exception("Refund prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Refund prediction could not be completed."
        )


# --------------------------------------------------
# ORDER DETAILS
# --------------------------------------------------

@app.get("/tools/order/{order_id}")
def order_details(order_id: str):

    result = get_order_details(order_id.upper())

    if not result["success"]:
        raise HTTPException(
            status_code=404,
            detail=result["error"]
        )

    return result


# --------------------------------------------------
# TICKET CLASSIFICATION
# --------------------------------------------------

@app.post("/tickets/classify")
def classify_ticket_api(request: TicketRequest):

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Ticket message cannot be empty."
        )

    try:
        return classify_customer_ticket(message)

    except Exception:
        logger.exception("Ticket classification failed")
        raise HTTPException(
            status_code=500,
            detail="Ticket classification could not be completed."
        )


# --------------------------------------------------
# BATCH REFUND PREDICTION
# --------------------------------------------------

@app.post("/predict/batch")
async def batch_prediction(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file."
        )

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded CSV file is empty."
            )

        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="File size must not exceed 10 MB."
            )

        with tempfile.TemporaryDirectory() as temp_dir:

            input_path = Path(temp_dir) / "input.csv"
            output_path = Path(temp_dir) / "predictions.csv"

            input_path.write_bytes(contents)

            # Validate CSV before prediction.
            input_df = pd.read_csv(input_path)

            required_columns = {
                "order_id",
                "customer_id"
            }

            if not required_columns.issubset(input_df.columns):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "CSV must contain order_id and customer_id "
                        "and all required model input columns."
                    )
                )

            results = predict_batch(
                input_path,
                output_path,
                version=2
            )

            csv_content = output_path.read_bytes()

        logger.info(
            "Batch prediction completed | orders=%s",
            len(results)
        )

        return Response(
            content=csv_content,
            media_type="text/csv",
            headers={
                "Content-Disposition":
                "attachment; filename=refund_predictions.csv"
            }
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Batch prediction failed")
        raise HTTPException(
            status_code=400,
            detail="Batch prediction failed. Please check the CSV format and data."
        )

