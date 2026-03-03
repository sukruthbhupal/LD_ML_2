# student_score_prediction.py
"""
End-to-end ML project predicting student exam scores based on study hours.
This script follows a simple linear regression pipeline including data generation,
visualization, model fitting, evaluation, and prediction.

Requirements:
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn

The script is beginner-friendly and contains explanatory comments for each step.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# -----------------------------------------------------------------------------
# 1. Data Generation
# -----------------------------------------------------------------------------
# We generate synthetic data for 150 students. Study hours will range from 1 to 10.
# The exam score will be approximately a linear function of study hours with some
# noise added to simulate real-world variability.
np.random.seed(42)  # for reproducibility
hours = np.random.uniform(1, 10, 150)  # independent variable
# create exam scores with a slope of ~9 and intercept ~20, plus gaussian noise
scores = 20 + 9 * hours + np.random.normal(0, 5, 150)  # dependent variable
# clip scores to 0-100 range
scores = np.clip(scores, 0, 100)

data = pd.DataFrame({'StudyHours': hours, 'ExamScore': scores})

# -----------------------------------------------------------------------------
# 2. Data Visualization
# -----------------------------------------------------------------------------
# Quick look at the dataset
print("\nFirst five rows of the dataset:\n", data.head())

# scatter plot of study hours vs exam score
sns.set(style="whitegrid")
plt.figure(figsize=(8, 5))
plt.scatter(data['StudyHours'], data['ExamScore'], color='blue', alpha=0.6)
plt.title('Study Hours vs Exam Score')
plt.xlabel('Study Hours')
plt.ylabel('Exam Score')
plt.show()

# -----------------------------------------------------------------------------
# 3. Train-test Split
# -----------------------------------------------------------------------------
X = data[['StudyHours']]  # features DataFrame
y = data['ExamScore']     # target Series

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------------------------------------------------
# 4. Model Training
# -----------------------------------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# model parameters
intercept = model.intercept_
coefficient = model.coef_[0]
print(f"\nModel intercept: {intercept:.4f}")
print(f"Model coefficient (slope): {coefficient:.4f}")

# -----------------------------------------------------------------------------
# 5. Prediction
# -----------------------------------------------------------------------------
y_pred = model.predict(X_test)

# -----------------------------------------------------------------------------
# 6. Evaluation
# -----------------------------------------------------------------------------
r2 = r2_score(y_test, y_pred)
print(f"R^2 score on test set: {r2:.4f}")

# sample predictions vs actual
comparison = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})
print("\nSample predictions:\n", comparison.head())

# predict for specific hours
hour_input = 4
predicted_score_for_4 = model.predict(np.array([[hour_input]]))[0]
print(f"\nPredicted exam score for {hour_input} study hours: {predicted_score_for_4:.2f}")

# -----------------------------------------------------------------------------
# 7. Regression Line Visualization
# -----------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
plt.scatter(data['StudyHours'], data['ExamScore'], color='blue', alpha=0.6, label='Data points')
# plot regression line using the trained model across the range
hours_range = np.linspace(data['StudyHours'].min(), data['StudyHours'].max(), 100)
predicted_range = model.predict(hours_range.reshape(-1, 1))
plt.plot(hours_range, predicted_range, color='red', linewidth=2, label='Regression line')

plt.title('Linear Regression Fit')
plt.xlabel('Study Hours')
plt.ylabel('Exam Score')
plt.legend()
plt.show()

# -----------------------------------------------------------------------------
# 8. Helper Function
# -----------------------------------------------------------------------------
def predict_score(hours: float) -> float:
    """Return predicted exam score for given study hours using the trained model."""
    return model.predict(np.array([[hours]]))[0]

# example usage of helper function
print(f"\nExample function call: predict_score(6) -> {predict_score(6):.2f}")

# -----------------------------------------------------------------------------
# 9. Explanatory Comments for beginners (printed separately)
# -----------------------------------------------------------------------------
print("\n--- Explanation Section ---")
print("Linear Regression is suitable because we are modeling a continuous target")
print("variable (exam score) as a function of a single continuous feature")
print("(study hours). It assumes a linear relationship, which is a reasonable")
print("first approximation for our synthetic dataset.")
print("\nCoefficient represents the change in predicted score for each additional")
print("hour studied. In other words, it's the slope of the line.")
print("Intercept is the predicted score when study hours is zero; it corresponds")
print("to where the regression line crosses the y-axis.")
print("R^2 (coefficient of determination) indicates how much of the variability")
print("in exam scores is explained by study hours. A value closer to 1 means")
print("better fit.")
print("\nFor an EdTech platform, this model helps identify students who may need")
print("extra support by flagging low predicted scores given their study habits.")
print("It can inform interventions before final exams.")

# suggestions for improvement
print("\n--- Suggestions for Future Improvements ---")
print("1. Incorporate additional features: sleep hours, attendance, assignment")
print("   completion, etc., to capture more factors affecting performance.")
print("2. Consider polynomial regression or other nonlinear models if the")
print("   relationship is not strictly linear.")
print("3. Deploy the model via Flask or FastAPI to serve predictions in a web")
print("   application.")
