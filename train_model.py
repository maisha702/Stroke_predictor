import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Load datasets
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# Preprocessing
train_df['age'] = np.ceil(train_df['age'])
test_df['age'] = np.ceil(test_df['age'])

train_df = train_df[train_df['gender'] != 'Other']
test_df = test_df[test_df['gender'] != 'Other']

# Encode categorical variables
train_df = pd.get_dummies(train_df, columns=['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status'])
test_df = pd.get_dummies(test_df, columns=['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status'])

train_df.drop('id', axis=1, inplace=True)
test_df.drop('id', axis=1, inplace=True)

train_df.fillna(train_df.mean(), inplace=True)
test_df.fillna(test_df.mean(), inplace=True)

# Split data
X = train_df.drop('stroke', axis=1)
y = train_df['stroke']
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate model
y_pred = model.predict(X_val_scaled)
print("Accuracy:", accuracy_score(y_val, y_pred))

# Save model and scaler
joblib.dump(model, "stroke_prediction_model.pkl")
joblib.dump(scaler, "scaler.pkl")