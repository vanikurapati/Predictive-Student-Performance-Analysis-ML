import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -----------------------------
# 1️⃣ Load Dataset
# -----------------------------
df = pd.read_csv("data/final_processed_data.csv")

TARGET_COLUMN = "target"

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# -----------------------------
# 2️⃣ Load Encoders
# -----------------------------
target_encoder = joblib.load("model/target_encoder.pkl")
feature_encoders = joblib.load("model/feature_encoders.pkl")

y = target_encoder.transform(y)

for col, encoder in feature_encoders.items():
    X[col] = encoder.transform(X[col])

# -----------------------------
# 3️⃣ Train–Test Split (same as Obj-3)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# 4️⃣ Load Trained Models
# -----------------------------
model_files = {
    "Decision Tree": "model/decision_tree_model.pkl",
    "Random Forest": "model/random_forest_model.pkl",
    "Logistic Regression": "model/logistic_regression_model.pkl",
    "SVM": "model/svm_model.pkl",
    "Neural Network": "model/neural_network_model.pkl"
}

results = []

# -----------------------------
# 5️⃣ Evaluate Models
# -----------------------------
for name, path in model_files.items():
    model = joblib.load(path)
    y_pred = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted"),
        "Recall": recall_score(y_test, y_pred, average="weighted"),
        "F1 Score": f1_score(y_test, y_pred, average="weighted")
    })

# -----------------------------
# 6️⃣ Comparison Table
# -----------------------------
comparison_df = pd.DataFrame(results)
comparison_df = comparison_df.sort_values(by="F1 Score", ascending=False)

print("\nModel Comparison Results:\n")
print(comparison_df)

# -----------------------------
# 7️⃣ Select Best Model
# -----------------------------
best_model = comparison_df.iloc[0]["Model"]
print(f"\n Best Model Selected: {best_model}")
