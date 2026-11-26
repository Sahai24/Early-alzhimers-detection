import os
import json
import sqlite3
import datetime
import pandas as pd
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Dict, List, Optional

# Initialize FastAPI App
app = FastAPI(title="Alzheimer's Diagnostic API", version="1.0.0")

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WORKSPACE_PATH = os.path.dirname(os.path.abspath(__file__))  # the app/ folder (holds frontend/)
ROOT_DIR = os.path.dirname(WORKSPACE_PATH)                   # project root
MODEL_PATH = os.path.join(ROOT_DIR, "models", "alzheimers_xgboost_model.json")
METADATA_PATH = os.path.join(ROOT_DIR, "models", "biomarkers_metadata.json")
DB_PATH = os.path.join(ROOT_DIR, "data", "predictions.db")

# Load model and metadata
model = None
metadata = None
feature_names = []

def init_resources():
    global model, metadata, feature_names
    if not os.path.exists(MODEL_PATH) or not os.path.exists(METADATA_PATH):
        raise RuntimeError("Model or metadata file is missing. Please run model export first.")
    
    # Load metadata
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    
    # Extract biomarker names in correct order
    feature_names = list(metadata["biomarkers"].keys())
    
    # Load XGBoost model
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    print("XGBoost model and biomarker metadata loaded successfully!")

# Initialize Database Schema
def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            patient_name TEXT NOT NULL,
            patient_age INTEGER NOT NULL,
            predicted_class TEXT NOT NULL,
            probability_cn REAL NOT NULL,
            probability_mci REAL NOT NULL,
            probability_ad REAL NOT NULL,
            biomarkers_input TEXT NOT NULL,
            contributions TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()
    print("SQLite database initialized successfully!")

# Pydantic Schemas for Requests/Responses
class PredictionRequest(BaseModel):
    patient_name: str = Field(..., example="John Doe")
    patient_age: int = Field(..., ge=18, le=120, example=65)
    biomarkers: Dict[str, float]

class PredictionResponse(BaseModel):
    id: int
    timestamp: str
    patient_name: str
    patient_age: int
    predicted_class: str
    probabilities: Dict[str, float]
    contributions: Dict[str, Dict[str, float]] # Contributions for each class: {"CN": {...}, "MCI": {...}, "AD": {...}}

# API Endpoints

@app.on_event("startup")
def startup_event():
    init_db()
    init_resources()

@app.get("/api/metadata")
def get_metadata():
    if metadata is None:
        raise HTTPException(status_code=500, detail="Metadata not loaded.")
    return metadata

@app.post("/api/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")
    
    # 1. Align inputs to correct feature order
    input_data = {}
    missing_features = []
    
    for feat in feature_names:
        if feat in request.biomarkers:
            input_data[feat] = request.biomarkers[feat]
        else:
            missing_features.append(feat)
            
    if missing_features:
        raise HTTPException(
            status_code=400, 
            detail=f"Missing required biomarker values: {missing_features}"
        )
    
    # 2. Run prediction
    # Convert input to DataFrame for correct naming integration with XGBoost
    df_input = pd.DataFrame([input_data], columns=feature_names)
    
    # Predict probabilities
    prob = model.predict_proba(df_input)[0]
    prob_cn = float(prob[0])
    prob_mci = float(prob[1])
    prob_ad = float(prob[2])
    
    # Determine class
    class_idx = int(np.argmax(prob))
    class_labels = {0: "CN", 1: "MCI", 2: "AD"}
    pred_label = class_labels[class_idx]
    
    # 3. Calculate native SHAP contributions (XAI)
    # Convert input to DMatrix for prediction contributions
    dmat = xgb.DMatrix(df_input)
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    
    # Shape of contributions for multiclass: (num_samples, num_classes, num_features + 1)
    # For a single sample, shape is (1, 3, 36) -> we extract index 0
    contribs_sample = contribs[0]
    
    contributions = {}
    classes = ["CN", "MCI", "AD"]
    
    for c_idx, c_name in enumerate(classes):
        contrib_dict = {}
        # elements 0 to 34 correspond to features, element 35 is bias (base margin)
        for f_idx, f_name in enumerate(feature_names):
            contrib_dict[f_name] = float(contribs_sample[c_idx, f_idx])
        # Add baseline bias contribution
        contrib_dict["_bias"] = float(contribs_sample[c_idx, len(feature_names)])
        contributions[c_name] = contrib_dict
        
    # 4. Save to SQLite database
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO records (
            timestamp, patient_name, patient_age, predicted_class,
            probability_cn, probability_mci, probability_ad,
            biomarkers_input, contributions
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        timestamp, request.patient_name, request.patient_age, pred_label,
        prob_cn, prob_mci, prob_ad,
        json.dumps(input_data), json.dumps(contributions)
    ))
    record_id = cursor.lastrowid
    conn.commit()
    conn.close()
    
    return {
        "id": record_id,
        "timestamp": timestamp,
        "patient_name": request.patient_name,
        "patient_age": request.patient_age,
        "predicted_class": pred_label,
        "probabilities": {
            "CN": prob_cn,
            "MCI": prob_mci,
            "AD": prob_ad
        },
        "contributions": contributions
    }

@app.get("/api/history")
def get_history():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM records ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    conn.close()
    
    history = []
    for r in rows:
        history.append({
            "id": r["id"],
            "timestamp": r["timestamp"],
            "patient_name": r["patient_name"],
            "patient_age": r["patient_age"],
            "predicted_class": r["predicted_class"],
            "probabilities": {
                "CN": r["probability_cn"],
                "MCI": r["probability_mci"],
                "AD": r["probability_ad"]
            },
            "biomarkers": json.loads(r["biomarkers_input"]),
            "contributions": json.loads(r["contributions"])
        })
    return history

@app.delete("/api/history/{record_id}")
def delete_record(record_id: int):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM records WHERE id = ?", (record_id,))
    deleted = cursor.rowcount
    conn.commit()
    conn.close()
    
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Record not found.")
    return {"message": f"Record {record_id} successfully deleted."}

# Mount static frontend files
frontend_dir = os.path.join(WORKSPACE_PATH, "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")
    
    @app.get("/")
    def serve_frontend():
        return FileResponse(os.path.join(frontend_dir, "index.html"))
else:
    print(f"Warning: Frontend directory not found at {frontend_dir}. Serving API endpoints only.")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8002))
    print(f"Starting server on http://127.0.0.1:{port}")
    uvicorn.run("server:app", host="127.0.0.1", port=port, reload=True)
