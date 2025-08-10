import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv('sample_data.csv')

# Features and target
X = df[['SleepHours', 'ScreenTime', 'ExerciseHours', 'BreaksTaken']]
y = df['Productivity']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = r2_score(y_test, y_pred) * 100
print(f"Model Accuracy: {accuracy:.2f}%")

# Example new data prediction
new_data = np.array([[7, 4, 1, 3]])
predicted_productivity = model.predict(new_data)
print(f"Predicted productivity for new input: {predicted_productivity[0]:.2f}")
