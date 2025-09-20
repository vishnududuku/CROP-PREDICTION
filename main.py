# Crop Prediction Project - Machine Learning Model

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Step 2: Load Dataset
# Example dataset: "Crop_recommendation.csv" (contains N, P, K, temperature, humidity, pH, rainfall, label)
# You can download from: https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
df = pd.read_csv("Crop_recommendation.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# Step 3: Data Analysis
print(df.info())
print(df['label'].value_counts())

# Step 4: Split Features and Target
X = df.drop('label', axis=1)
y = df['label']

# Step 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 7: Model Training
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 8: Predictions
y_pred = model.predict(X_test)

# Step 9: Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
plt.figure(figsize=(12,6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=False, cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# Step 10: Crop Recommendation Function
def predict_crop(N, P, K, temperature, humidity, ph, rainfall):
    features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    features = scaler.transform(features)  # scale input
    prediction = model.predict(features)
    return prediction[0]

# Example Test
print("Recommended Crop:", predict_crop(90, 40, 40, 25, 80, 6.5, 200))

