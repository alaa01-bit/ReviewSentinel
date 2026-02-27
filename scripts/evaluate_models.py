import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import os

def evaluate_models():
    print("Starting Offline Model Evaluation...")
    
    # 1. Load Data
    if not os.path.exists('data/test.csv'):
        print("Error: data/test.csv not found. Please run prepare_data.py first.")
        return
        
    test_df = pd.read_csv('data/test.csv')
    X_test = test_df['review'].fillna("") # Handle potential NaN values
    y_test = test_df['sentiment']
    
    # 2. Load Pipeline
    try:
        vectorizer = joblib.load('models/vectorizer.joblib')
        model_a = joblib.load('models/model_a.joblib')
        model_b = joblib.load('models/model_b.joblib')
    except Exception as e:
        print(f"Error loading models: {e}")
        return

    # 3. Transform Text
    X_test_vec = vectorizer.transform(X_test)
    
    # 4. Evaluate Model A
    print("\n--- Model A: Logistic Regression (Baseline) ---")
    preds_a = model_a.predict(X_test_vec)
    acc_a = accuracy_score(y_test, preds_a)
    prec_a = precision_score(y_test, preds_a)
    rec_a = recall_score(y_test, preds_a)
    f1_a = f1_score(y_test, preds_a)
    print(f"Accuracy:  {acc_a:.4f}")
    print(f"Precision: {prec_a:.4f}")
    print(f"Recall:    {rec_a:.4f}")
    print(f"F1 Score:  {f1_a:.4f}")
    
    # 5. Evaluate Model B
    print("\n--- Model B: Random Forest (Challenger) ---")
    preds_b = model_b.predict(X_test_vec)
    acc_b = accuracy_score(y_test, preds_b)
    prec_b = precision_score(y_test, preds_b)
    rec_b = recall_score(y_test, preds_b)
    f1_b = f1_score(y_test, preds_b)
    print(f"Accuracy:  {acc_b:.4f}")
    print(f"Precision: {prec_b:.4f}")
    print(f"Recall:    {rec_b:.4f}")
    print(f"F1 Score:  {f1_b:.4f}")
    
    # Summary Table
    comparison = pd.DataFrame({
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'Model A (Baseline)': [acc_a, prec_a, rec_a, f1_a],
        'Model B (Challenger)': [acc_b, prec_b, rec_b, f1_b]
    })
    
    print("\nComparison Table:")
    print(comparison.to_string(index=False))
    
    # Save the evaluation results for the dashboard or reports
    os.makedirs('reports', exist_ok=True)
    comparison.to_csv('reports/model_comparison.csv', index=False)
    print("\nDetailed comparison saved to reports/model_comparison.csv")

if __name__ == "__main__":
    evaluate_models()
