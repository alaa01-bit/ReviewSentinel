# 🛡️ ReviewSentinel: End-to-End MLOps Pipeline

ReviewSentinel is a robust sentiment analysis system designed to demonstrate modern MLOps practices, including A/B testing, real-time drift detection, and automated model retraining.

## 🚀 Key Features
- **A/B Testing**: Implements a "Champion vs. Challenger" strategy using FastAPI to route live traffic between Logistic Regression and Random Forest models.
- **Drift Detection**: Uses the **Kolmogorov-Smirnov (KS) test** to statistically identify shifts in prediction distributions (Target Drift).
- **Automated Retraining**: A feedback loop that automatically merges new production data with the training set and redeploys models when drift exceeds the threshold.
- **Monitoring Dashboard**: A comprehensive Streamlit interface for visualizing model performance, traffic split, and system health.

## 📁 Project Structure
- `app/`: FastAPI service logic and monitoring scripts.
- `dashboard/`: Streamlit visualization app.
- `scripts/`: Data preparation, training, evaluation, and retraining pipelines.
- `data/`: Versioned datasets and production logs.
- `models/`: Saved model artifacts (.joblib).
- `reports/`: Statistical drift reports and evaluation metrics.

## 🛠️ Installation & Usage

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare & Train**:
   ```bash
   python scripts/prepare_data.py
   python scripts/train_models.py
   ```

3. **Run the Service**:
   ```bash
   uvicorn app.main:app --reload
   ```

4. **Simulate Traffic & Monitor**:
   ```bash
   python scripts/simulate_traffic.py
   python app/monitoring.py
   streamlit run dashboard/app.py
   ```

## 🧠 MLOps Concept: Why "Drift" Matters?
Machine learning models are not "set and forget." In this project, we simulate how real-world language shifts (like new slang or changing restaurant quality) can degrade model performance. By using a statistical KS-test (p-value < 0.05), we ensure the system knows *exactly* when it needs to learn again.
