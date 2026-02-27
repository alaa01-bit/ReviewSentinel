import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
import datetime

def retrain_pipeline():
    print(f"[{datetime.datetime.now()}] Starting Automated Retraining Pipeline...")
    
    # 1. Load Data
    # In a real MLOps system, we would fetch newly labeled data.
    # Here, we'll combine our original training data with the "new" production data.
    train_df = pd.read_csv('data/train.csv')
    new_data_df = pd.read_csv('data/production.csv') # Simulated newly labeled data
    
    combined_df = pd.concat([train_df, new_data_df], ignore_index=True)
    X = combined_df['review'].fillna("")
    y = combined_df['sentiment']
    
    print(f"Training on combined dataset: {len(combined_df)} samples (Original: {len(train_df)}, New: {len(new_data_df)})")
    
    # 2. Re-vectorization
    # We retrain the vectorizer too, as the vocabulary might have evolved (e.g., new slang)
    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)
    
    # 3. Retrain Model A (Baseline)
    print("Retraining Model A...")
    model_a = LogisticRegression()
    model_a.fit(X_vec, y)
    
    # 4. Retrain Model B (Challenger)
    print("Retraining Model B...")
    model_b = RandomForestClassifier(n_estimators=50)
    model_b.fit(X_vec, y)
    
    # 5. Update Training Baseline (IMPORTANT for Monitoring)
    # We overwrite train.csv so the monitoring script compares against the latest training state.
    combined_df.to_csv('data/train.csv', index=False)
    
    # 6. Atomic Update of Models
    os.makedirs('models', exist_ok=True)
    joblib.dump(vectorizer, 'models/vectorizer.joblib')
    joblib.dump(model_a, 'models/model_a.joblib')
    joblib.dump(model_b, 'models/model_b.joblib')
    
    # 7. Clear old logs (Reset Monitoring)
    # Since we have new models, the old logs are no longer relevant for the new baseline.
    if os.path.exists('data/production_logs.csv'):
        os.remove('data/production_logs.csv')
        print("Production logs cleared to reset monitoring for new models.")
    
    print(f"[{datetime.datetime.now()}] Retraining Complete. Training baseline updated and new models deployed.")

if __name__ == "__main__":
    retrain_pipeline()
