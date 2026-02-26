import pandas as pd
import numpy as np

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv("data/student_data.csv")

print("\nOriginal Columns:")
print(df.columns)

# =========================
# 2. REMOVE UNNAMED COLUMNS
# =========================
df = df.loc[:, ~df.columns.str.contains("Unnamed", case=False)]

# =========================
# 3. CLEAN COLUMN NAMES
# =========================
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace("?", "", regex=False)
    .str.replace("/", "_")
    .str.replace("(", "", regex=False)
    .str.replace(")", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.replace("__+", "_", regex=True)
)

# =========================
# 4. RENAME IMPORTANT COLUMNS
# =========================
df.rename(columns={
    "student_id": "student_id",
    "college_name": "college",
    "previous_examination_score_in_per_or_cgpa": "previous_score",
    "attendance_percentage": "attendance",
    "average_study_hours_per_day": "study_hours",
    "class_participation_level": "class_participation",
    "do_you_have_practical_lab_subjects": "has_practical",
    "practical_lab_performance_level": "practical_performance",
    "self-motivation_level_towards_studies": "self_motivation",
    "do_you_use_online_resources_classes_videos_notes_for_your_studies": "online_resources",
    "do_you_actively_participate_in_sports_or_extracurricular_activities": "extracurricular"
}, inplace=True)

# =========================
# 5. CLEAN STUDENT ID
# =========================
df["student_id"] = df["student_id"].astype(str)
df["student_id"] = df["student_id"].str.extract(r"(\d+)", expand=False)

# =========================
# 6. REMOVE DUPLICATES
# =========================
df = df.drop_duplicates(subset=["student_id", "college"])

# =========================
# 7. HANDLE MISSING VALUES
# =========================
df = df.fillna({
    "assignment_completion": "Sometimes",
    "class_participation": "Medium",
    "practical_performance": "Average",
    "self_motivation": "Medium",
    "college": "Unknown",
    "online_resources": "No",
    "extracurricular": "No",
    "has_practical": "No"
})

# =========================
# 8. CONVERT CGPA TO PERCENTAGE
# =========================
def convert_to_percentage(score):
    try:
        score = float(score)
        return score * 9.5 if score <= 10 else score
    except:
        return np.nan

df["previous_score"] = df["previous_score"].apply(convert_to_percentage)
df["previous_score"].fillna(df["previous_score"].mean(), inplace=True)
df["previous_score"] = df["previous_score"].round().astype(int)

# =========================
# 9. ENCODE CATEGORICAL FEATURES
# =========================
assignment_map = {"Rarely": 0, "Sometimes": 1, "Mostly": 2, "Always": 3}
attendance_map = {"Below 60%": 0, "60–75%": 1, "75–90%": 2, "Above 90%": 3}
study_hours_map = {"Less than 1 hour": 0, "1-2 hours": 1, "2-4 hours": 2, "More than 4 hours": 3}
level_map = {"Low": 0, "Medium": 1, "Average": 1, "Good": 2, "High": 2, "Excellent": 3}
yes_no_map = {"Yes": 1, "No": 0}
education_map = {"School (Class 8–10)": 0, "Intermediate/Diploma": 1, "Undergraduate": 2, "Postgraduate": 3}

mapping_dict = {
    "assignment_completion": assignment_map,
    "attendance": attendance_map,
    "study_hours": study_hours_map,
    "class_participation": level_map,
    "practical_performance": level_map,
    "self_motivation": level_map,
    "online_resources": yes_no_map,
    "extracurricular": yes_no_map,
    "has_practical": yes_no_map,
    "education_level": education_map
}

for col, mapping in mapping_dict.items():
    if col in df.columns:
        df[col] = df[col].map(mapping)

# =========================
# 10. FILL REMAINING NaN
# =========================
int_cols = [
    "education_level","assignment_completion","attendance",
    "study_hours","class_participation","has_practical",
    "practical_performance","self_motivation",
    "online_resources","extracurricular"
]

for col in int_cols:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

# =========================
# 11. CREATE TARGET VARIABLE (REAL-WORLD LOGIC)
# =========================
def assign_target(row):
    score = row['previous_score']
    attendance = row['attendance']
    effort = (
        row['assignment_completion'] +
        row['study_hours'] +
        row['class_participation'] +
        row['self_motivation'] +
        row['online_resources']
    )
    practical = row['practical_performance']

    # Excellent conditions
    if score >= 85:
        return "Excellent"
    if score >= 75 and effort >= 6:
        return "Excellent"
    if score >= 80 and attendance <= 1 and effort >= 6:
        return "Excellent"
    if score >= 70 and practical >= 2:
        return "Excellent"

    # At Risk conditions
    if score < 40:
        return "At Risk"
    if score < 50 and effort <= 3:
        return "At Risk"
    if attendance == 0 and row['self_motivation'] == 0:
        return "At Risk"

    # Default Average
    return "Average"

df['target'] = df.apply(assign_target, axis=1)

# =========================
# 12. DROP UNUSED COLUMNS (SAFE)
# =========================
df_model = df.drop(
    columns=["student_id", "college", "timestamp"],
    errors="ignore"
)

# =========================
# 13. CONVERT TO INTEGER
# =========================
df_model[int_cols] = df_model[int_cols].astype(int)

# =========================
# 14. SAVE FINAL DATASET
# =========================
df_model.to_csv("data/final_processed_data.csv", index=False)

print("\n✅ Preprocessing & Target Creation Completed Successfully!")
print("\n🎯 Target Distribution:\n", df_model["target"].value_counts())
print("\n📊 Dataset Shape:", df_model.shape)