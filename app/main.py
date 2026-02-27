from fastapi import FastAPI
import joblib
import random
import pandas as pd
from pydantic import BaseModel
import datetime
import os

app = FastAPI(title="ReviewSentinel AI Service")

# Load models and vectorizer once on startup
vectorizer = joblib.load('models/vectorizer.joblib')
model_a = joblib.load('models/model_a.joblib')
model_b = joblib.load('models/model_b.joblib')

# In-memory or file-based logging for monitoring
LOG_FILE = 'data/production_logs.csv'

class ReviewRequest(BaseModel):
    review: str

@app.post("/predict")
async def predict(request: ReviewRequest):
    # 1. Traffic Routing (A/B Testing: 50/50 Split)
    model_variant = random.choice(['A', 'B'])
    selected_model = model_a if model_variant == 'A' else model_b
    
    # 2. Inference
    vec_text = vectorizer.transform([request.review])
    prediction = int(selected_model.predict(vec_text)[0])
    
    # 3. Log data for later Drift Detection
    log_entry = {
        'timestamp': datetime.datetime.now().isoformat(),
        'review': request.review,
        'prediction': prediction,
        'model_variant': model_variant
    }
    
    # Save log (Append to CSV)
    log_df = pd.DataFrame([log_entry])
    if not os.path.isfile(LOG_FILE):
        log_df.to_csv(LOG_FILE, index=False)
    else:
        log_df.to_csv(LOG_FILE, mode='a', header=False, index=False)
    
    return {
        "prediction": "Positive" if prediction == 1 else "Negative",
        "model_used": f"Model {model_variant}"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}
