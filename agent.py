"""
Agentic ReAct Layer
Project 2: Fraud Detection Investigator

Agent decides, per transaction: clear it, request more info, or escalate
to a human investigator -- demonstrating judgment under uncertainty
rather than a single one-shot model call.
"""
import json
import joblib
import numpy as np
import pandas as pd

BUNDLE_PATH = "fraud_model.joblib"

MOCK_TRANSACTIONS = {
    "TXN-9001": dict(amount=812.50, hour=3, merchant_risk_score=0.81,
                      txns_last_hour=4, distance_from_home_km=540),
    "TXN-9002": dict(amount=42.10, hour=14, merchant_risk_score=0.12,
                      txns_last_hour=1, distance_from_home_km=3),
}

MOCK_ACCOUNT_HISTORY = {
    "TXN-9001": {"account_age_days": 900, "prior_fraud_flags": 0, "avg_txn_amount": 60},
    "TXN-9002": {"account_age_days": 30, "prior_fraud_flags": 0, "avg_txn_amount": 50},
}


def _engineer(row: dict) -> dict:
    row = dict(row)
    row["is_night_txn"] = int(row["hour"] < 5 or row["hour"] > 22)
    row["velocity_flag"] = int(row["txns_last_hour"] >= 3)
    row["far_from_home"] = int(row["distance_from_home_km"] > 100)
    row["amount_log"] = float(np.log1p(row["amount"]))
    return row


def flag_transaction(txn_id: str) -> dict:
    return {"txn_id": txn_id, "raw": MOCK_TRANSACTIONS.get(txn_id, {"error": "not found"})}


def pull_account_history(txn_id: str) -> dict:
    return MOCK_ACCOUNT_HISTORY.get(txn_id, {"error": "no history"})


def compute_risk_score(txn_id: str) -> dict:
    raw = MOCK_TRANSACTIONS.get(txn_id)
    if raw is None:
        return {"error": "not found"}
    bundle = joblib.load(BUNDLE_PATH)
    model, scaler, cols = bundle["model"], bundle["scaler"], bundle["cols"]
    feat = _engineer(raw)
    X = pd.DataFrame([feat])[cols]
    X_s = scaler.transform(X)
    proba = float(model.predict_proba(X_s)[0, 1])
    return {"txn_id": txn_id, "fraud_probability": round(proba, 3)}


def draft_investigation_report(txn_id: str, fraud_probability: float, decision: str) -> dict:
    return {
        "txn_id": txn_id,
        "report": (f"Transaction {txn_id}: model fraud probability "
                    f"{fraud_probability:.0%}. Decision: {decision}.")
    }


TOOL_SPECS = [
    {"name": "flag_transaction", "description": "Retrieve raw transaction fields.",
     "input_schema": {"type": "object", "properties": {"txn_id": {"type": "string"}}, "required": ["txn_id"]}},
    {"name": "pull_account_history", "description": "Get the account's history/context.",
     "input_schema": {"type": "object", "properties": {"txn_id": {"type": "string"}}, "required": ["txn_id"]}},
    {"name": "compute_risk_score", "description": "Run the ML model to score fraud probability.",
     "input_schema": {"type": "object", "properties": {"txn_id": {"type": "string"}}, "required": ["txn_id"]}},
    {"name": "draft_investigation_report", "description": "Write up the final decision.",
     "input_schema": {"type": "object", "properties": {
         "txn_id": {"type": "string"}, "fraud_probability": {"type": "number"},
         "decision": {"type": "string"}}, "required": ["txn_id", "fraud_probability", "decision"]}},
]

SYSTEM_PROMPT = """You are a fraud investigation agent. Follow ReAct:
Thought / Action / Observation, repeated, then a Final Answer.
Decision policy: probability > 0.7 -> escalate to human investigator;
0.3-0.7 -> request more info (pull_account_history) before deciding;
< 0.3 -> clear the transaction.
"""


def offline_brain(txn_id: str):
    trace = [("Thought", f"First I'll pull the raw transaction {txn_id} and score it.")]
    trace.append(("Action", {"tool": "compute_risk_score", "args": {"txn_id": txn_id}}))
    risk = compute_risk_score(txn_id)
    trace.append(("Observation", risk))

    if "error" in risk:
        trace.append(("Final Answer", f"No such transaction: {txn_id}"))
        return trace

    p = risk["fraud_probability"]
    if p > 0.7:
        decision = "escalate to human investigator"
    elif p > 0.3:
        trace.append(("Thought", "Risk is in the ambiguous zone -- pulling account history before deciding."))
        trace.append(("Action", {"tool": "pull_account_history", "args": {"txn_id": txn_id}}))
        hist = pull_account_history(txn_id)
        trace.append(("Observation", hist))
        decision = "escalate to human investigator" if hist.get("prior_fraud_flags", 0) > 0 else "request more info from cardholder"
    else:
        decision = "clear transaction"

    trace.append(("Thought", "Decision reached -- drafting the investigation report."))
    trace.append(("Action", {"tool": "draft_investigation_report",
                              "args": {"txn_id": txn_id, "fraud_probability": p, "decision": decision}}))
    report = draft_investigation_report(txn_id, p, decision)
    trace.append(("Observation", report))
    trace.append(("Final Answer", report["report"]))
    return trace


def run_agent(txn_id: str):
    trace = offline_brain(txn_id)
    for step, content in trace:
        print(f"\n[{step}] {json.dumps(content) if not isinstance(content, str) else content}")
    return trace


if __name__ == "__main__":
    run_agent("TXN-9001")
