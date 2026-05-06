import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Load dataset
df = pd.read_csv("kidney_disease.csv")  # Use your path
df1 = pd.read_csv("kidney_disease.csv") 
# Keep only selected features
features = ['bu', 'sc', 'hemo', 'pcv', 'bp', 'rbc', 'htn']
target = 'classification'

df = df[features + [target]]
df = df.dropna(subset=features + [target]).reset_index(drop=True)

# Do the mapping AFTER dropping rows
df['rbc'] = df['rbc'].map({'normal': 0, 'abnormal': 1})
df['htn'] = df['htn'].map({'no': 0, 'yes': 1})
df['classification'] = df['classification'].map({'ckd': 1, 'notckd': 0})

# Now split X and y
X = df[features]
y = df[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
print(classification_report(y_test, y_pred))

# Save model and scaler
with open('ckd_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('ckd_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Create a new datafile with the same features
selected_columns = ['bu', 'sc', 'hemo', 'pcv', 'bp', 'rbc', 'htn', 'classification']

# Keep only those columns
reduced_df = df[selected_columns]

# Drop rows with missing values in any selected column
reduced_df = reduced_df.dropna().reset_index(drop=True)

# Save to new CSV file
reduced_df.to_csv('ckd_reduced_dataset.csv', index=False)     
