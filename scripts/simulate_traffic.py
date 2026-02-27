import requests
import pandas as pd
import time

# Load the 'production' data (which has drift)
prod_data = pd.read_csv('data/production.csv')

print("Starting production traffic simulation...")
print("Note: Ensure the FastAPI app is running (uvicorn app.main:app) before starting this.")

URL = "http://127.0.0.1:8000/predict"

for index, row in prod_data.iterrows():
    try:
        payload = {"review": row['review']}
        response = requests.post(URL, json=payload)
        
        if response.status_code == 200:
            result = response.json()
            print(f"[{index}] Text: {row['review'][:30]}... -> {result['prediction']} ({result['model_used']})")
        
        # Small sleep to simulate realistic traffic
        time.sleep(0.1)
        
        if index >= 50: # Just do 50 for the demo
            break
            
    except Exception as e:
        print(f"Error: {e}. Is the server running?")
        break

print("Simulation finished.")
