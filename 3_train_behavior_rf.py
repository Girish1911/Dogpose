import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# 1. Load your newly uploaded dataset
data = pd.read_csv("ear_training_data_new.csv")

# 2. Clean the Data (Drop rows without labels and non-math columns)
data = data.dropna(subset=['manual_label']) 
X = data.drop(['manual_label', 'video_file', 'frame_number'], axis=1)
y = data['manual_label'].astype(int)

# 3. Split the Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the Model
print("Training the Random Forest on Ear Sequence Features...")
rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)

# 5. Evaluate
predictions = rf_model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")

# 6. Save the Model
joblib.dump(rf_model, 'dog_ear_behavior_rf.pkl')
print("Success! Model saved as 'dog_ear_behavior_rf.pkl'.")