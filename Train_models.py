# ---------------------------------
# Objective 3: Model Training
# ---------------------------------

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
# from sklearn.neural_network import MLPClassifier

# -----------------------------
# 1️⃣ Load Final Selected Dataset
# -----------------------------
df = pd.read_csv("data/final_processed_data.csv")

# -----------------------------
# 2️⃣ Separate Features & Target
# -----------------------------
TARGET_COLUMN = "target"

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

# -----------------------------
# 3️⃣ Encode Target Variable
# -----------------------------
target_encoder = LabelEncoder()
y = target_encoder.fit_transform(y)

# -----------------------------
# 4️⃣ Encode Categorical Features
# -----------------------------
feature_encoders = {}

for col in X.select_dtypes(include="object").columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    feature_encoders[col] = le

# -----------------------------
# 5️⃣ Train–Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# 6️⃣ Define ML Models
# -----------------------------
models = {
    "decision_tree": DecisionTreeClassifier(random_state=42),

    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "logistic_regression": Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=3000))
    ]),

    "svm": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", probability=True))
    ]),

    # "neural_network": Pipeline([
    #     ("scaler", StandardScaler()),
    #     ("mlp", MLPClassifier(
    #         hidden_layer_sizes=(64, 32),
    #         max_iter=3000,
    #         random_state=42
    #     ))
    # ])
}

# -----------------------------
# 7️⃣ Train All Models
# -----------------------------
trained_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model
    print(f"✅ {name} model trained successfully")

# -----------------------------
# 8️⃣ Save Models & Encoders
# -----------------------------
for name, model in trained_models.items():
    joblib.dump(model, f"model/{name}_model.pkl")

joblib.dump(target_encoder, "model/target_encoder.pkl")
joblib.dump(feature_encoders, "model/feature_encoders.pkl")

print(" All models trained and saved successfully!")
