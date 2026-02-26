import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# =========================================
# 1. LOAD DATA
# =========================================
df = pd.read_csv("data/final_processed_data.csv")
print("✅ Dataset Loaded. Shape:", df.shape)

# =========================================
# 2. TARGET ENCODING
# =========================================
target_map = {"At Risk": 0, "Average": 1, "Excellent": 2}
df["target_encoded"] = df["target"].map(target_map)
y = df["target_encoded"]

# =========================================
# 3. FEATURE PREPROCESSING
# Encode categorical features if any
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
categorical_cols = [col for col in categorical_cols if col != "target"]  # exclude target

df_encoded = df.copy()
for col in categorical_cols:
    df_encoded[col] = LabelEncoder().fit_transform(df_encoded[col])

X = df_encoded.drop(columns=["target", "target_encoded"])

print("\n🔹 Features to be used for analysis:")
print(X.columns.tolist())

# =========================================
# 4. CORRELATION ANALYSIS (NUMERIC FEATURES)
# =========================================
numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
numeric_cols.append("target_encoded")  # include target for correlation

corr_matrix = df_encoded[numeric_cols].corr()

print("\n📊 Correlation of numeric features with target:\n")
print(corr_matrix["target_encoded"].sort_values(ascending=False))

# Heatmap for numeric features
plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap of Numeric Features with Target")
plt.show()

# =========================================
# 5. RANDOM FOREST FEATURE IMPORTANCE
# =========================================
rf = RandomForestClassifier(random_state=42, n_estimators=200)
rf.fit(X, y)

feature_importance = pd.Series(rf.feature_importances_, index=X.columns)
feature_importance = feature_importance.sort_values(ascending=False)

print("\nTop 10 Feature Importance:\n")
print(feature_importance.head(10))

# Bar chart for Top 10 features
plt.figure(figsize=(10, 6))
feature_importance.head(10).plot(kind="bar", color="skyblue") 
plt.title("Top 10 Feature Importance for Student Performance")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.xticks(rotation=45)  # rotate x-axis labels for readability
plt.tight_layout()       # adjust layout so labels don't cut off
plt.show()


# =========================================
# 6. CONCLUSION
# =========================================
print(" Completed Successfully")
print("Key influencing factors (Top 5):")
for f in feature_importance.head(5).index:
    print("-", f)
