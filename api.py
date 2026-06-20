# Import FastAPI — the ASGI web framework that handles HTTP request routing, serialization, and OpenAPI schema generation
from fastapi import FastAPI

# Import BaseModel from Pydantic v2 — provides runtime type validation and automatic JSON schema coercion for request bodies
from pydantic import BaseModel

# Import Literal to restrict the 'type' field to exactly the five known PaySim transaction categories at the type-system level
from typing import Literal

# Import pandas for constructing a feature DataFrame from the incoming JSON payload before feeding it to the XGBoost booster
import pandas as pd

# Import XGBClassifier to load the pre-trained model artifact and invoke its predict_proba method for probability scoring
from xgboost import XGBClassifier

# Import os to resolve the absolute path of the model file relative to the deployment working directory
import os

# Define the Pydantic schema for an incoming transaction; FastAPI uses this to auto-validate and parse the JSON body
# Each field maps to a column the model was trained on (excluding one-hot encoded type variants, which we derive below)
class Transaction(BaseModel):
    # step: integer hour-slice representing the simulation time window (1–744 in PaySim)
    step: int
    # type: the transaction category string; Literal enforces only valid PaySim types are accepted at the API boundary
    type: Literal['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN']
    # amount: float64 transaction value in the local currency unit
    amount: float
    # oldbalanceOrg: originator account balance before the transaction is applied
    oldbalanceOrg: float
    # newbalanceOrig: originator account balance after the transaction is applied
    newbalanceOrig: float
    # oldbalanceDest: destination account balance before the transaction is applied
    oldbalanceDest: float
    # newbalanceDest: destination account balance after the transaction is applied
    newbalanceDest: float

# Instantiate the FastAPI application object — this is the ASGI callable that Uvicorn will mount on the event loop
app = FastAPI(title="AML Fraud Detection API", version="1.0.0")

# Resolve the absolute filesystem path to the serialized XGBoost model artifact; this decouples the API from the CWD
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'aml_model.json')

# Allocate a global reference for the XGBClassifier instance; it will be populated at startup and reused across all requests
model: XGBClassifier = None

# Define the ordered list of feature column names exactly as the model expects them (extracted from the booster metadata)
FEATURE_COLUMNS = [
    'step', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
    'oldbalanceDest', 'newbalanceDest',
    'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER'
]

# Register a FastAPI startup event handler — this coroutine runs once when the Uvicorn server begins accepting connections
@app.on_event("startup")
async def load_model():
    # Pull the module-level 'model' variable into the closure so we can mutate the global reference
    global model
    # Instantiate a fresh XGBClassifier shell object in memory; no trees are allocated yet
    model = XGBClassifier()
    # Deserialize the JSON model file from disk into the booster's internal C++ data structures; this is a blocking I/O call
    model.load_model(MODEL_PATH)
    # Log to stdout (captured by the container runtime) confirming the model artifact was loaded and is ready for inference
    print(f"Model loaded from {MODEL_PATH}")

# Define a GET endpoint at the root path — serves as a health-check probe for container orchestrators (Kubernetes liveness/readiness)
@app.get("/")
async def root():
    # Return a minimal JSON response confirming the service process is alive and the event loop is responsive
    return {"status": "healthy", "model": "AML XGBoost Fraud Detector"}

# Define the POST endpoint at /predict — this is the core inference API that accepts a transaction and returns a fraud probability
@app.post("/predict")
async def predict(transaction: Transaction):
    # Convert the Pydantic model instance into a Python dict; this triggers any final validation and coercion before we process it
    tx_dict = transaction.model_dump()

    # Extract the raw transaction type string from the dict, then remove it — we will replace it with one-hot encoded columns
    tx_type = tx_dict.pop('type')

    # Initialize all four one-hot type columns to 0 (False); this matches the model's expectation of binary indicator variables
    tx_dict['type_CASH_OUT'] = 0
    tx_dict['type_DEBIT'] = 0
    tx_dict['type_PAYMENT'] = 0
    tx_dict['type_TRANSFER'] = 0

    # Set the matching one-hot column to 1 based on the transaction type string; CASH_IN maps to all zeros (the dropped reference category)
    if tx_type == 'CASH_OUT':
        tx_dict['type_CASH_OUT'] = 1
    elif tx_type == 'DEBIT':
        tx_dict['type_DEBIT'] = 1
    elif tx_type == 'PAYMENT':
        tx_dict['type_PAYMENT'] = 1
    elif tx_type == 'TRANSFER':
        tx_dict['type_TRANSFER'] = 1
    # CASH_IN: all four columns remain 0 (it was the reference category dropped during training via drop_first=True)

    # Construct a single-row pandas DataFrame with columns ordered exactly as FEATURE_COLUMNS; this ensures the booster receives features in the correct positional index
    df = pd.DataFrame([tx_dict], columns=FEATURE_COLUMNS)

    # Invoke predict_proba on the booster; returns a 2D numpy array of shape (1, 2) where column 0 = P(legitimate), column 1 = P(fraud)
    proba = model.predict_proba(df)

    # Extract the fraud probability (second column, index 1) and cast to a native Python float for JSON serialization
    fraud_probability = float(proba[0][1])

    # Return a JSON response containing the fraud probability and the original transaction type for audit traceability
    return {
        "fraud_probability": fraud_probability,
        "transaction_type": tx_type
    }
