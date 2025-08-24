import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("student-por.csv", sep=";")

# Encode categorical columns
data = df.copy()
le = LabelEncoder()
for col in data.select_dtypes(include=["object"]).columns:
    data[col] = le.fit_transform(data[col])

# Features and target
X = data[["sex","age","studytime","failures","absences","G1","G2"]]
y = (data["G3"] >= 10).astype(int)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# Function to get validated input
# -----------------------------
def get_input(prompt, type_func=int, valid=None):
    while True:
        try:
            value = type_func(input(prompt).strip())
            if valid and value not in valid:
                print(f"Invalid input. Choose from {valid}.")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter the correct type.")

# -----------------------------
# Interactive Prediction
# -----------------------------
print("\n--- Predict New Student ---")

# Sex input
while True:
    sex = input("Enter sex (F = Female / M = Male): ").strip().upper()
    if sex in ["F","M"]:
        break
    print("Invalid input. Enter F or M.")

# Other inputs with validation
age = get_input("Enter age of the student (e.g., 15): ", int)
studytime = get_input("Weekly study time (1=<2h,2=2-5h,3=5-10h,4=10-15h,5=>15h): ", int, [1,2,3,4,5])
failures = get_input("Number of past class failures (0 if none): ", int, [0,1,2,3,4])
absences = get_input("Number of school absences in the year: ", int)
G1 = get_input("Grade in the first period (G1, 0-20): ", int, list(range(0,21)))
G2 = get_input("Grade in the second period (G2, 0-20): ", int, list(range(0,21)))

# Encode sex
sex_encoded = 1 if sex=="M" else 0
new_student = np.array([sex_encoded, age, studytime, failures, absences, G1, G2]).reshape(1,-1)

# Predict
result = model.predict(new_student)
prob = model.predict_proba(new_student)[0][1]

print(f"\nPrediction for this student: {'Pass' if result[0]==1 else 'Fail'}")
print(f"Probability of passing: {prob*100:.2f}%")
