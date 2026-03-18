import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Step 1: Load dataset
data = pd.read_csv("Weather_Data.csv")

print("First 5 rows:")
print(data.head())

# Step 2: Handle missing values
data = data.dropna()

# Step 3: Convert categorical values (Yes/No → 1/0)
data['RainToday'] = data['RainToday'].map({'Yes': 1, 'No': 0})
data['RainTomorrow'] = data['RainTomorrow'].map({'Yes': 1, 'No': 0})

# Step 4: Select important features
features = ['MinTemp', 'MaxTemp', 'Humidity9am', 'Humidity3pm', 'RainToday']
X = data[features]

# Target variable
y = data['RainTomorrow']

# Step 5: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train Model (Logistic Regression)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Step 7: Predictions
y_pred = model.predict(X_test)

# Step 8: Evaluation
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("\nConfusion Matrix:\n", cm)

# Step 9: Visualization
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Rain")
plt.ylabel("Predicted Rain")
plt.title("Actual vs Predicted Rain")
plt.show()

# Step 10: Predict New Data
new_data = pd.DataFrame({
    'MinTemp': [20],
    'MaxTemp': [30],
    'Humidity9am': [80],
    'Humidity3pm': [60],
    'RainToday': [1]
})

prediction = model.predict(new_data)

print("\nNew Prediction (Rain Tomorrow):")
print("Yes" if prediction[0] == 1 else "No")