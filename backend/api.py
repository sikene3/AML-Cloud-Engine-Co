from fastapi import FastAPI, Depends, HTTPException, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from typing import Literal
import pandas as pd
from xgboost import XGBClassifier
import os
from pathlib import Path
from datetime import datetime, timezone

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DATABASE_PATH = Path(os.getenv("DATABASE_PATH", "database/transactions.db"))
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


class Base(DeclarativeBase):
    pass


class FraudLog(Base):
    __tablename__ = "fraud_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_type = Column(String, nullable=False)
    amount = Column(Float, nullable=False)
    fraud_probability = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)


Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


API_KEY_NAME = "X-API-Key"
API_SECRET_KEY = os.getenv("API_SECRET_KEY")

api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    if not API_SECRET_KEY:
        raise HTTPException(
            status_code=500,
            detail="API_SECRET_KEY environment variable is not configured on the server.",
        )
    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="Missing X-API-Key header. Include your API key in the request headers.",
        )
    if api_key != API_SECRET_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key. The provided X-API-Key is not authorized.",
        )


class Transaction(BaseModel):
    step: int
    type: Literal['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN']
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float


app = FastAPI(title="AML Fraud Detection API", version="1.0.0")

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'aml_model.json')

model: XGBClassifier = None

FEATURE_COLUMNS = [
    'step', 'amount', 'oldbalanceOrg', 'newbalanceOrig',
    'oldbalanceDest', 'newbalanceDest',
    'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER'
]


@app.on_event("startup")
async def load_model():
    global model
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")


@app.get("/")
async def root():
    return {"status": "healthy", "model": "AML XGBoost Fraud Detector"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/predict")
async def predict(transaction: Transaction, db: Session = Depends(get_db), _: str = Depends(verify_api_key)):
    tx_dict = transaction.model_dump()

    tx_type = tx_dict.pop('type')

    tx_dict['type_CASH_OUT'] = 0
    tx_dict['type_DEBIT'] = 0
    tx_dict['type_PAYMENT'] = 0
    tx_dict['type_TRANSFER'] = 0

    if tx_type == 'CASH_OUT':
        tx_dict['type_CASH_OUT'] = 1
    elif tx_type == 'DEBIT':
        tx_dict['type_DEBIT'] = 1
    elif tx_type == 'PAYMENT':
        tx_dict['type_PAYMENT'] = 1
    elif tx_type == 'TRANSFER':
        tx_dict['type_TRANSFER'] = 1

    df = pd.DataFrame([tx_dict], columns=FEATURE_COLUMNS)

    proba = model.predict_proba(df)

    fraud_probability = float(proba[0][1])

    log_entry = FraudLog(
        transaction_type=tx_type,
        amount=transaction.amount,
        fraud_probability=fraud_probability,
    )
    db.add(log_entry)
    db.commit()

    return {
        "fraud_probability": fraud_probability,
        "transaction_type": tx_type
    }


@app.get("/logs")
async def get_logs(db: Session = Depends(get_db), _: str = Depends(verify_api_key)):
    logs = (
        db.query(FraudLog)
        .order_by(FraudLog.timestamp.desc())
        .limit(10)
        .all()
    )
    return [
        {
            "id": log.id,
            "transaction_type": log.transaction_type,
            "amount": log.amount,
            "fraud_probability": log.fraud_probability,
            "timestamp": log.timestamp.isoformat(),
        }
        for log in logs
    ]
