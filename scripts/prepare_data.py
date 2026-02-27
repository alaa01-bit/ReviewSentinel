import pandas as pd
from sklearn.model_selection import train_test_split
import os

def prepare_real_data(file_path):
    print(f"Loading dataset from {file_path}...")
    # Using low_memory=False to handle potential mixed types in large CSV
    df = pd.read_csv(file_path, low_memory=False)
    
    # 1. Cleaning: Rename columns and select relevant ones
    # The CSV has columns: Restaurant,Reviewer,Review,Rating,Metadata,Time,Pictures
    # We only need 'Review' and 'Rating'
    df = df[['Review', 'Rating']].dropna()
    
    # 2. Labeling: Rating >= 4 is Positive (1), else Negative (0)
    # Convert 'Rating' to numeric just in case there are strings
    df['Rating'] = pd.to_numeric(df['Rating'], errors='coerce')
    df = df.dropna(subset=['Rating'])
    df['sentiment'] = (df['Rating'] >= 4).astype(int)
    
    # Rename 'Review' to 'review' to match previous pipeline expectations
    df = df.rename(columns={'Review': 'review'})
    
    # 3. Splitting
    # Split into Base (Train/Test) and Production
    # We'll use 80% for Base, 20% for Production simulation
    base_df, production_df = train_test_split(df, test_size=0.2, random_state=42)
    
    # Split Base into Train and Test
    train_df, test_df = train_test_split(base_df, test_size=0.2, random_state=42)
    
    # Save datasets in 'data' directory
    os.makedirs('data', exist_ok=True)
    train_df.to_csv('data/train.csv', index=False)
    test_df.to_csv('data/test.csv', index=False)
    production_df.to_csv('data/production.csv', index=False)
    
    print(f"Data prepared successfully:")
    print(f" - Train samples: {len(train_df)}")
    print(f" - Test samples: {len(test_df)}")
    print(f" - Production samples: {len(production_df)}")
    print("Files saved: data/train.csv, data/test.csv, data/production.csv")

if __name__ == "__main__":
    # Path to the real dataset provided by the user
    dataset_path = r'c:\Users\Aln37\Downloads\Linkedin\ReviewSentinel\restaurant_reviews.csv'
    if os.path.exists(dataset_path):
        prepare_real_data(dataset_path)
    else:
        print(f"Error: Dataset not found at {dataset_path}")
