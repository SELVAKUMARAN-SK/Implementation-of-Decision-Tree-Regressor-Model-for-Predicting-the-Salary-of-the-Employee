# Implementation of Decision Tree Regressor Model for Predicting the Salary of the Employee

## AIM:

To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:

1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1. Import required libraries (`numpy`, `pandas`, `sklearn.model_selection`, `sklearn.tree`, and `sklearn.metrics`).
2. Load or create the employee dataset containing features (such as years of experience, education level, performance rating, and weekly hours) and the continuous target column (`Salary`).
3. Split the dataset into training and testing sets (for example, 75% training and 25% testing).
4. Initialize a `DecisionTreeRegressor` model, fit it on the training data, predict salaries on the test set, and evaluate performance using Mean Absolute Error (MAE), Mean Squared Error (MSE), and $R^2$ score.

## Program:

```python
"""
Program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.
Developed by:
RegisterNumber:
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, export_text

# Sample employee salary dataset
data = {
    "Years_Experience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15],
    "Education_Level": [1, 1, 2, 2, 2, 3, 2, 3, 3, 3, 4, 4],  # 1:Diploma, 2:Bachelors, 3:Masters, 4:PhD
    "Performance_Rating": [3.0, 3.2, 3.5, 3.8, 4.0, 4.2, 3.9, 4.5, 4.4, 4.7, 4.8, 4.9],
    "Salary": [32000, 38000, 46000, 54000, 65000, 78000, 74000, 92000, 98000, 112000, 128000, 150000],
}

df = pd.DataFrame(data)

# Features (X) and target (y)
X = df[["Years_Experience", "Education_Level", "Performance_Rating"]]
y = df["Salary"]

# Split dataset into training and testing sets (75% train, 25% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Initialize and train Decision Tree Regressor
model = DecisionTreeRegressor(max_depth=4, random_state=42)
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R2 Score: {r2:.4f}")
print("\nDecision Tree Rules:\n", export_text(model, feature_names=list(X.columns)))

# Predict salary for a new employee: 6 yrs experience, Bachelors (2), rating 4.1
new_employee = pd.DataFrame(
    [[6, 2, 4.1]],
    columns=["Years_Experience", "Education_Level", "Performance_Rating"],
)
pred_salary = model.predict(new_employee)[0]
print(f"\nPredicted Salary for New Employee: {pred_salary:.2f}")

```

## Output:

<img width="576" height="728" alt="image" src="https://github.com/user-attachments/assets/178c381d-a1b8-41b2-ab1c-82f889c21063" />


## Result:
