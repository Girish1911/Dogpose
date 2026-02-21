import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# --- CONFIGURATION (Dynamic Paths) ---
BASE_DIR = os.path.dirname(__file__) # The folder where this script lives (training_dev)
PARENT_DIR = os.path.dirname(BASE_DIR) # The main Dogpose folder

# CHANGED: Point to Head Data
CSV_FILE = os.path.join(BASE_DIR, 'head_training_data.csv')
# CHANGED: Save as Head Model
MODEL_FILENAME = os.path.join(PARENT_DIR, 'models', 'dog_head_model.pkl')

def train_model():
    print(f"Loading data from {CSV_FILE}...")
    
    # 1. Load Data
    try:
        df = pd.read_csv(CSV_FILE)
    except FileNotFoundError:
        print("Error: CSV file not found. Run collect_head_data.py first!")
        return

    # 2. Filter Garbage Data
    # Remove rows where manual_label is empty, 'ignore', or NaN
    df_clean = df[df['manual_label'].notna()] # Remove empty cells
    df_clean = df_clean[df_clean['manual_label'] != ''] # Remove empty strings
    df_clean = df_clean[df_clean['manual_label'] != 'ignore'] # Remove 'ignore' tag
    
    print(f"Original rows: {len(df)}. Cleaned rows for training: {len(df_clean)}")
    
    # 3. Define Features (X) and Target (y)
    # CHANGED: These match head_analyzer.py -> get_features()
    feature_cols = [
        'head_pitch_mean', 
        'head_roll_mean', 
        'head_roll_std', 
        'head_visibility_score'
    ]
    
    # Check if columns exist (safety check)
    missing_cols = [col for col in feature_cols if col not in df_clean.columns]
    if missing_cols:
        print(f"Error: The following columns are missing from the CSV: {missing_cols}")
        print("Check your collect_head_data.py or CSV header.")
        return

    X = df_clean[feature_cols]
    y = df_clean['manual_label']
    
    # Check for NaN values in features (e.g. if an analyzer failed) and fill them
    X = X.fillna(0)

    # 4. Split Data (80% for training, 20% for testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 5. Initialize and Train Random Forest
    print("Training Random Forest for Head Analysis...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    clf.fit(X_train, y_train)
    
    # 6. Evaluate
    print("\n--- Model Evaluation ---")
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # 7. Feature Importance
    print("\n--- Feature Importance ---")
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    for f in range(X.shape[1]):
        print(f"{feature_cols[indices[f]]}: {importances[indices[f]]:.4f}")

    # 8. Save the Model
    # Ensure models directory exists
    os.makedirs(os.path.dirname(MODEL_FILENAME), exist_ok=True)
    
    print(f"\nSaving model to {MODEL_FILENAME}...")
    joblib.dump(clf, MODEL_FILENAME)
    print("Done! Head model saved.")

if __name__ == "__main__":
    train_model()