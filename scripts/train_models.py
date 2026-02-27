import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# Create models directory
os.makedirs('models', exist_ok=True)

# Load data
train_df = pd.read_csv('data/train.csv')
X_train = train_df['review']
y_train = train_df['sentiment']

# Vectorization (Standard for text models)
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)

# Save vectorizer - MUST be the same one used for inference!
joblib.dump(vectorizer, 'models/vectorizer.joblib')

# Model A: Baseline (Logistic Regression)
print("Training Model A (Baseline)...")
model_a = LogisticRegression()
model_a.fit(X_train_vec, y_train)
joblib.dump(model_a, 'models/model_a.joblib')

# Model B: Challenger (Random Forest - often performs differently)
print("Training Model B (Challenger)...")
model_b = RandomForestClassifier(n_estimators=50)
model_b.fit(X_train_vec, y_train)
joblib.dump(model_b, 'models/model_b.joblib')

print("Models trained and saved in 'models/'")
