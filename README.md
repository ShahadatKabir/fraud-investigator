# Fraud Detection Investigator

CPU-only fraud pipeline + a ReAct agent that makes an actual
clear / request-info / escalate decision instead of just returning a score.

## Pipeline
1. `data_pipeline.py` — synthetic, imbalanced transaction data (~3% fraud
   rate) with velocity, geo-distance, and time-of-day features.
2. `train_model.py` — RandomForest, evaluated with precision/recall/F1,
   ROC-AUC, and PR-AUC (the right metric for imbalanced fraud data).
3. `agent.py` — ReAct loop with a decision policy: escalate above 0.7,
   gather more evidence between 0.3–0.7, clear below 0.3.

## Run it
```bash
pip install -r requirements.txt
python data_pipeline.py
python train_model.py
python agent.py
```

## Resume bullet (example)
"Trained a fraud-detection classifier on imbalanced transaction data
(PR-AUC-optimized) and built a ReAct agent that autonomously escalates,
investigates, or clears transactions based on model output and account
history."
