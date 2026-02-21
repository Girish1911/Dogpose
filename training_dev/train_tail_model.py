import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# --- CONFIGURATION ---
# --- CONFIGURATION (Dynamic Paths) ---
BASE_DIR = os.path.dirname(__file__) # The folder where this script lives (training_dev)
PARENT_DIR = os.path.dirname(BASE_DIR) # The main Dogpose folder

CSV_FILE = os.path.join(BASE_DIR, 'tail_training_data.csv')
MODEL_FILENAME = os.path.join(PARENT_DIR, 'models', 'dog_tail_model.pkl')

def train_model():
    print(f"Loading data from {CSV_FILE}...")
    
    # 1. Load Data
    try:
        df = pd.read_csv(CSV_FILE)
    except FileNotFoundError:
        print("Error: CSV file not found. Run data_collector.py first!")
        return

    # 2. Filter Garbage Data
    # Remove rows where manual_label is empty, 'ignore', or NaN
    df_clean = df[df['manual_label'].notna()] # Remove empty cells
    df_clean = df_clean[df_clean['manual_label'] != ''] # Remove empty strings
    df_clean = df_clean[df_clean['manual_label'] != 'ignore'] # Remove 'ignore' tag
    
    print(f"Original rows: {len(df)}. Cleaned rows for training: {len(df_clean)}")
    
    # 3. Define Features (X) and Target (y)
    # These MUST match the keys in data_collector.py -> get_features()
    feature_cols = [
        'tail_lateral_power', 
        'tail_lateral_freq', 
        'tail_vertical_power', 
        'spine_sway_power', 
        'limb_energy', 
        'body_bounce_power',
        'tail_spine_angle_mean', 
        'tail_spine_angle_std', 
        'tail_tip_height_mean', 
        'tail_visibility_score'
    ]
    
    X = df_clean[feature_cols]
    y = df_clean['manual_label']
    
    # Check for NaN values in features (e.g. if an analyzer failed) and fill them
    X = X.fillna(0)

    # 4. Split Data (80% for training, 20% for testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 5. Initialize and Train Random Forest
    # n_estimators=100 means it builds 100 decision trees and votes on the result
    print("Training Random Forest...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    clf.fit(X_train, y_train)
    
    # 6. Evaluate
    print("\n--- Model Evaluation ---")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # 7. Feature Importance (Debug: What is the AI actually looking at?)
    print("\n--- Feature Importance ---")
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    for f in range(X.shape[1]):
        print(f"{feature_cols[indices[f]]}: {importances[indices[f]]:.4f}")

    # 8. Save the Model
    print(f"\nSaving model to {MODEL_FILENAME}...")
    joblib.dump(clf, MODEL_FILENAME)
    print("Done! You can now use this model in your main application.")

if __name__ == "__main__":
    train_model()