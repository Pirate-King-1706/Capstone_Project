"""
make_notebook.py
----------------
Builds and saves analysis_and_model.ipynb following the CRISP-DM standard
for the 45-student cohort (students.csv + 8,100 daily records).
"""

import json


def create_crispdm_notebook(filepath="analysis_and_model.ipynb"):
    cells = []

    def md(text):
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")],
        }

    def code(text):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in text.strip().split("\n")],
        }

    # Cell 1: Title & Overview
    cells.append(md("""# Student Study-Load & Burnout Check-In Dashboard (Multi-Student Cohort)
## Capstone Project | Samsung Solve for Tomorrow (Health & Education Stream)
### Structured End-to-End Analytics Workflow: CRISP-DM Framework

**Cohort Coverage:** 45 Undergraduate Engineering Students (`students.csv`), 180 Days Each = **8,100 Daily Telemetry Records**  
**Featured Case Study:** Aarav Sharma (`STU001`), 3rd Year B.Tech Computer Science & Engineering  
**Academic Period:** Fall Semester 2026 (June 1 – November 27, 2026)  
**Objective:** Early detection of academic burnout across a diverse student cohort, empirical benchmarking against healthy student guidelines, and personalized weekly recovery recommendations."""))

    # Cell 2: Phase 1 - Business Understanding
    cells.append(md("""---
## Phase 1: Business Understanding

### 1.1 Problem Context
Across engineering cohorts, students respond differently to academic crunch periods depending on sleep habits, living arrangements, and study discipline. Traditional institutional tracking observes academic decline retrospectively after exam grades drop.

### 1.2 Samsung Solve for Tomorrow Alignment (Health & Education)
By pairing daily behavioral telemetry (study hours, sleep, recreational screen time, physical activity) with student demographic profiles (`students.csv`) and group-validated machine learning, this platform serves as an **early-warning check-in system** for both individual students and campus wellness advisors."""))

    # Cell 3: Phase 2 - Data Understanding
    cells.append(md("""---
## Phase 2: Data Understanding

We load both the student metadata roster (`students.csv`, 45 students) and the longitudinal daily logs (`student_study_wellness_data.csv`, 8,100 rows), verify schema integrity, and inspect cohort demographics."""))

    # Cell 4: Imports & Data Loading
    cells.append(code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

pd.set_option('display.max_columns', 15)

students_df = pd.read_csv('students.csv')
df = pd.read_csv('student_study_wellness_data.csv')
df['date'] = pd.to_datetime(df['date'])

print(f"Students Roster Shape: {students_df.shape}")
print(f"Daily Telemetry Shape: {df.shape}")
print("\\nDepartment Distribution:")
print(students_df['department'].value_counts())
students_df.head()"""))

    # Cell 5: Data Quality & Summary Statistics
    cells.append(code("""print("=== Missing Value Audit (Daily Telemetry) ===")
print(df.isnull().sum())

print("\\n=== Cohort Telemetry Summary Statistics (n=8,100) ===")
df.describe().round(2)"""))

    # Cell 6: Phase 3 - Feature Engineering
    cells.append(md("""---
## Phase 3: Data Preparation & Feature Engineering

We engineer biomarkers across all 8,100 records:
1. **Total Academic Hours:** `study_hours + lecture_hours`
2. **Sleep Deficit Hours:** `max(0, 7.5 - sleep_hours)` (NSF young adult benchmark)
3. **Study Efficiency Ratio:** `focus_score / max(1.0, total_academic_hours)`
4. **Composite Burnout Risk Score (0–100):** Weighted index combining stress (30%), sleep deficit (30%), academic load (25%), recreational screen time (15%), minus physical activity buffer.
5. **Burnout Categories:** `Low` (<40), `Moderate` (40–69.9), `High` (>=70)."""))

    # Cell 7: Feature Engineering Code
    cells.append(code("""df['total_academic_hours'] = np.round(df['study_hours'] + df['lecture_hours'], 1)
df['sleep_deficit_hours'] = np.round(np.maximum(0.0, 7.5 - df['sleep_hours']), 2)
df['study_efficiency_ratio'] = np.round(
    df['focus_score'] / np.maximum(1.0, df['total_academic_hours']), 2
)

stress_norm = np.clip((df['self_reported_stress'] - 1.0) / 9.0, 0, 1) * 100.0
sleep_deficit_norm = np.clip(df['sleep_deficit_hours'] / 3.5, 0, 1) * 100.0
academic_norm = np.clip((df['total_academic_hours'] - 3.0) / 9.0, 0, 1) * 100.0
screen_norm = np.clip((df['screen_time_non_study_hours'] - 1.0) / 4.5, 0, 1) * 100.0
activity_bonus = np.clip(df['physical_activity_mins'] / 60.0, 0, 1) * 12.0

raw_burnout_score = (
    0.30 * stress_norm +
    0.30 * sleep_deficit_norm +
    0.25 * academic_norm +
    0.15 * screen_norm -
    activity_bonus
)
df['burnout_risk_score'] = np.round(np.clip(raw_burnout_score, 0.0, 100.0), 1)

def categorize_burnout(score):
    if score < 40.0:
        return 'Low'
    elif score < 70.0:
        return 'Moderate'
    return 'High'

df['burnout_category'] = df['burnout_risk_score'].apply(categorize_burnout)
print("Target Distribution Across Cohort (8,100 Records):")
print(df['burnout_category'].value_counts())"""))

    # Cell 8: Phase 4 - Modeling (Group-Split)
    cells.append(md("""---
## Phase 4: Predictive Modeling (Group-Aware Student Split)

To ensure zero data leakage across days belonging to the same student, we use **`GroupShuffleSplit` grouped by `student_id`** (80% training students = 36 students / 6,480 days; 20% unseen test students = 9 students / 1,620 days)."""))

    # Cell 9: Model Training Code
    cells.append(code("""feature_cols = [
    'study_hours', 'lecture_hours', 'assignment_load_score', 'sleep_hours',
    'screen_time_non_study_hours', 'caffeine_cups', 'physical_activity_mins',
    'self_reported_stress', 'focus_score', 'total_academic_hours',
    'sleep_deficit_hours', 'study_efficiency_ratio'
]

X = df[feature_cols]
y = df['burnout_category']
groups = df['student_id']

gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

rf_model = RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)

print(f"Train Students: {df.iloc[train_idx]['student_id'].nunique()} | Test Students (Unseen): {df.iloc[test_idx]['student_id'].nunique()}")
print(f"Random Forest - Test Accuracy: {accuracy_score(y_test, y_pred_rf):.3f}, Macro F1: {f1_score(y_test, y_pred_rf, average='macro'):.3f}")
print(f"Logistic Regression - Test Accuracy: {accuracy_score(y_test, y_pred_lr):.3f}, Macro F1: {f1_score(y_test, y_pred_lr, average='macro'):.3f}")"""))

    # Cell 10: Phase 5 - Evaluation
    cells.append(md("""---
## Phase 5: Evaluation

We inspect the classification report, confusion matrix on the 9 held-out students, and Random Forest feature importances."""))

    # Cell 11: Evaluation Code
    cells.append(code("""labels = ['Low', 'Moderate', 'High']
print("=== Random Forest Classification Report (Unseen Students) ===")
print(classification_report(y_test, y_pred_rf, target_names=labels))

cm_rf = confusion_matrix(y_test, y_pred_rf, labels=labels)
cm_df = pd.DataFrame(cm_rf, index=[f"Actual {l}" for l in labels], columns=[f"Pred {l}" for l in labels])
display(cm_df)

importances = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\\n=== Top Behavioral Drivers of Burnout ===")
print((importances * 100).round(2).astype(str) + '%')"""))

    # Cell 12: Phase 6 - Cohort & 7-Day Window Analysis
    cells.append(md("""---
## Phase 6: Deployment & Cohort 7-Day Window Analysis

We isolate the final 7 days across all 45 students, merge with `students.csv`, and rank the cohort by 7-day burnout risk to drive the interactive dashboard's triage roster."""))

    # Cell 13: Cohort Ranking Code
    cells.append(code("""cutoff_7d = df['date'].max() - pd.Timedelta(days=6)
last_7_all = df[df['date'] >= cutoff_7d]

student_7d = last_7_all.groupby('student_id').agg(
    avg_study=('study_hours', 'mean'),
    avg_academic=('total_academic_hours', 'mean'),
    avg_sleep=('sleep_hours', 'mean'),
    avg_efficiency=('study_efficiency_ratio', 'mean'),
    avg_burnout=('burnout_risk_score', 'mean')
).round(2).reset_index()

cohort_triage = students_df.merge(student_7d, on='student_id').sort_values('avg_burnout', ascending=False)
print("Top 10 Highest-Risk Students (Last 7 Days):")
display(cohort_triage[['student_id', 'name', 'department', 'persona_archetype', 'avg_sleep', 'avg_academic', 'avg_efficiency', 'avg_burnout']].head(10))

print("\\nArchetype Comparison (Last 7 Days):")
display(cohort_triage.groupby('persona_archetype')[['avg_sleep', 'avg_academic', 'avg_efficiency', 'avg_burnout']].mean().round(2))"""))

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbformat": 4,
                "nbformat_minor": 4,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Jupyter Notebook successfully updated at: {filepath}")


if __name__ == "__main__":
    create_crispdm_notebook()
