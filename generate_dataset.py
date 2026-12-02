"""
generate_dataset.py
-------------------
Synthesizes a 45-student cohort metadata file (`students.csv`) and 180 days
(1 full semester: June 1 - November 27, 2026) of daily study habits, sleep
duration, academic workload, and wellness telemetry (`student_study_wellness_data.csv`,
8,100 rows total).

Featured Persona (STU001): Aarav Sharma, 3rd Year B.Tech Computer Science Student.
Aligned with Samsung Solve for Tomorrow (Health & Education theme).
Follows CRISP-DM Step 2: Data Understanding & Acquisition.
"""

import datetime
import numpy as np
import pandas as pd


STUDENT_ROSTER = [
    ("STU001", "Aarav Sharma", 20, "Male", "Computer Science", "3rd Year", "Semester V", 8.6, "Hostel", 3.5, "High-Burnout Crunch"),
    ("STU002", "Ananya Iyer", 20, "Female", "Computer Science", "3rd Year", "Semester V", 9.2, "Hostel", 5.0, "Balanced Achiever"),
    ("STU003", "Rohan Verma", 19, "Male", "Electronics & Comm.", "2nd Year", "Semester III", 7.8, "Day Scholar", 4.0, "Night-Owl Procrastinator"),
    ("STU004", "Priya Nair", 21, "Female", "Data Science & AI", "4th Year", "Semester VII", 8.9, "PG / Off-Campus", 3.0, "Exam-Sensitive"),
    ("STU005", "Kabir Mehta", 19, "Male", "Mechanical Eng.", "2nd Year", "Semester III", 7.4, "Hostel", 6.5, "Steady Moderate"),
    ("STU006", "Ishita Kulkarni", 20, "Female", "Computer Science", "3rd Year", "Semester V", 8.4, "Day Scholar", 4.5, "Exam-Sensitive"),
    ("STU007", "Aditya Rao", 21, "Male", "Data Science & AI", "4th Year", "Semester VII", 8.1, "Hostel", 2.0, "High-Burnout Crunch"),
    ("STU008", "Sneha Chatterjee", 18, "Female", "Biotechnology", "1st Year", "Semester I", 8.8, "Hostel", 5.5, "Balanced Achiever"),
    ("STU009", "Vikramaditya Singh", 21, "Male", "Civil Eng.", "4th Year", "Semester VII", 7.1, "PG / Off-Campus", 7.0, "Steady Moderate"),
    ("STU010", "Meera Krishnan", 20, "Female", "Electronics & Comm.", "3rd Year", "Semester V", 9.4, "Day Scholar", 4.0, "Balanced Achiever"),
    ("STU011", "Arjun Deshmukh", 19, "Male", "Computer Science", "2nd Year", "Semester III", 7.6, "Hostel", 2.5, "Night-Owl Procrastinator"),
    ("STU012", "Diya Sengupta", 20, "Female", "Biotechnology", "3rd Year", "Semester V", 8.3, "PG / Off-Campus", 4.0, "Exam-Sensitive"),
    ("STU013", "Siddharth Joshi", 22, "Male", "Mechanical Eng.", "4th Year", "Semester VII", 7.9, "Hostel", 3.0, "High-Burnout Crunch"),
    ("STU014", "Kavya Reddy", 19, "Female", "Data Science & AI", "2nd Year", "Semester III", 9.0, "Hostel", 5.0, "Balanced Achiever"),
    ("STU015", "Nikhil Bansal", 20, "Male", "Computer Science", "3rd Year", "Semester V", 7.5, "Day Scholar", 3.5, "Night-Owl Procrastinator"),
    ("STU016", "Riya Kapoor", 18, "Female", "Electronics & Comm.", "1st Year", "Semester I", 8.2, "Hostel", 6.0, "Steady Moderate"),
    ("STU017", "Pranav Menon", 21, "Male", "Computer Science", "4th Year", "Semester VII", 8.7, "PG / Off-Campus", 2.0, "High-Burnout Crunch"),
    ("STU018", "Tanvi Malhotra", 20, "Female", "Civil Eng.", "3rd Year", "Semester V", 7.7, "Day Scholar", 5.0, "Steady Moderate"),
    ("STU019", "Yashvardhan Tiwari", 19, "Male", "Mechanical Eng.", "2nd Year", "Semester III", 6.9, "Hostel", 4.5, "Night-Owl Procrastinator"),
    ("STU020", "Aishwarya Pillai", 21, "Female", "Biotechnology", "4th Year", "Semester VII", 9.1, "Hostel", 4.5, "Balanced Achiever"),
    ("STU021", "Devansh Agarwal", 20, "Male", "Data Science & AI", "3rd Year", "Semester V", 8.0, "PG / Off-Campus", 3.0, "Exam-Sensitive"),
    ("STU022", "Nandini Bose", 19, "Female", "Computer Science", "2nd Year", "Semester III", 8.5, "Day Scholar", 5.5, "Steady Moderate"),
    ("STU023", "Harshvardhan Patel", 21, "Male", "Electronics & Comm.", "4th Year", "Semester VII", 7.3, "Hostel", 1.5, "High-Burnout Crunch"),
    ("STU024", "Sanya Mirza", 18, "Female", "Computer Science", "1st Year", "Semester I", 8.6, "Hostel", 6.0, "Balanced Achiever"),
    ("STU025", "Karanveer Gill", 20, "Male", "Civil Eng.", "3rd Year", "Semester V", 7.2, "PG / Off-Campus", 5.0, "Steady Moderate"),
    ("STU026", "Pooja Hegde", 21, "Female", "Electronics & Comm.", "4th Year", "Semester VII", 8.4, "Day Scholar", 3.5, "Exam-Sensitive"),
    ("STU027", "Vivaan Khanna", 19, "Male", "Data Science & AI", "2nd Year", "Semester III", 7.8, "Hostel", 2.5, "Night-Owl Procrastinator"),
    ("STU028", "Shruti Deshpande", 20, "Female", "Biotechnology", "3rd Year", "Semester V", 8.9, "Day Scholar", 5.0, "Balanced Achiever"),
    ("STU029", "Manav Saxena", 22, "Male", "Mechanical Eng.", "4th Year", "Semester VII", 6.8, "Hostel", 4.0, "High-Burnout Crunch"),
    ("STU030", "Aditi Gokhale", 18, "Female", "Data Science & AI", "1st Year", "Semester I", 8.7, "Hostel", 5.5, "Steady Moderate"),
    ("STU031", "Reyansh Bhatia", 20, "Male", "Computer Science", "3rd Year", "Semester V", 8.2, "PG / Off-Campus", 3.0, "Exam-Sensitive"),
    ("STU032", "Zoya Akhtar", 19, "Non-Binary", "Biotechnology", "2nd Year", "Semester III", 8.5, "Hostel", 6.0, "Balanced Achiever"),
    ("STU033", "Tushar Srivastava", 21, "Male", "Civil Eng.", "4th Year", "Semester VII", 7.0, "Day Scholar", 3.5, "Night-Owl Procrastinator"),
    ("STU034", "Neha Choudhary", 20, "Female", "Mechanical Eng.", "3rd Year", "Semester V", 8.1, "Hostel", 4.5, "Exam-Sensitive"),
    ("STU035", "Omkar Sawant", 19, "Male", "Electronics & Comm.", "2nd Year", "Semester III", 7.9, "Day Scholar", 5.0, "Steady Moderate"),
    ("STU036", "Kritika Jain", 21, "Female", "Computer Science", "4th Year", "Semester VII", 9.3, "PG / Off-Campus", 4.0, "Balanced Achiever"),
    ("STU037", "Shaurya Mishra", 20, "Male", "Data Science & AI", "3rd Year", "Semester V", 7.4, "Hostel", 2.0, "High-Burnout Crunch"),
    ("STU038", "Palak Bhardwaj", 18, "Female", "Civil Eng.", "1st Year", "Semester I", 8.0, "Hostel", 5.5, "Steady Moderate"),
    ("STU039", "Varun Nambiar", 21, "Male", "Biotechnology", "4th Year", "Semester VII", 7.6, "PG / Off-Campus", 3.0, "Night-Owl Procrastinator"),
    ("STU040", "Anjali Mukherjee", 20, "Female", "Computer Science", "3rd Year", "Semester V", 8.8, "Hostel", 3.5, "Exam-Sensitive"),
    ("STU041", "Rishabh Dubey", 19, "Male", "Mechanical Eng.", "2nd Year", "Semester III", 7.5, "Day Scholar", 4.5, "Steady Moderate"),
    ("STU042", "Tara Subramanian", 21, "Female", "Data Science & AI", "4th Year", "Semester VII", 9.0, "Hostel", 5.0, "Balanced Achiever"),
    ("STU043", "Kunal Goswami", 20, "Male", "Electronics & Comm.", "3rd Year", "Semester V", 7.1, "Hostel", 2.0, "High-Burnout Crunch"),
    ("STU044", "Mihika Sinha", 19, "Non-Binary", "Computer Science", "2nd Year", "Semester III", 8.3, "PG / Off-Campus", 4.0, "Exam-Sensitive"),
    ("STU045", "Aryan Kulkarni", 22, "Male", "Civil Eng.", "4th Year", "Semester VII", 7.7, "Day Scholar", 5.0, "Steady Moderate"),
]

# Archetype behavioral offsets (study_offset, sleep_offset, screen_offset, stress_offset, focus_offset, crunch_severity)
ARCHETYPE_PARAMS = {
    "High-Burnout Crunch": {
        "study_mult": 1.15,
        "sleep_bias": -0.4,
        "screen_bias": 0.6,
        "stress_bias": 0.8,
        "focus_bias": -0.3,
        "crunch_mult": 1.25,
        "caffeine_bias": 1,
        "activity_mult": 0.65,
    },
    "Balanced Achiever": {
        "study_mult": 0.95,
        "sleep_bias": 0.5,
        "screen_bias": -0.7,
        "stress_bias": -1.1,
        "focus_bias": 1.0,
        "crunch_mult": 0.35,
        "caffeine_bias": -1,
        "activity_mult": 1.35,
    },
    "Night-Owl Procrastinator": {
        "study_mult": 0.92,
        "sleep_bias": -0.7,
        "screen_bias": 1.4,
        "stress_bias": 0.4,
        "focus_bias": -0.6,
        "crunch_mult": 0.90,
        "caffeine_bias": 1,
        "activity_mult": 0.80,
    },
    "Steady Moderate": {
        "study_mult": 1.00,
        "sleep_bias": 0.1,
        "screen_bias": 0.0,
        "stress_bias": -0.3,
        "focus_bias": 0.2,
        "crunch_mult": 0.55,
        "caffeine_bias": 0,
        "activity_mult": 1.05,
    },
    "Exam-Sensitive": {
        "study_mult": 1.08,
        "sleep_bias": 0.0,
        "screen_bias": 0.2,
        "stress_bias": 0.5,
        "focus_bias": 0.1,
        "crunch_mult": 1.05,
        "caffeine_bias": 0,
        "activity_mult": 0.90,
    },
}


def build_students_dataframe():
    columns = [
        "student_id",
        "name",
        "age",
        "gender",
        "department",
        "year_of_study",
        "semester",
        "gpa_previous_sem",
        "living_arrangement",
        "extracurricular_hours_weekly",
        "persona_archetype",
    ]
    return pd.DataFrame(STUDENT_ROSTER, columns=columns)


def generate_student_dataset(
    students_output_path="students.csv",
    wellness_output_path="student_study_wellness_data.csv",
    seed=42,
):
    rng = np.random.default_rng(seed)

    students_df = build_students_dataframe()
    students_df.to_csv(students_output_path, index=False)

    num_days = 180
    start_date = datetime.date(2026, 6, 1)
    dates = [start_date + datetime.timedelta(days=i) for i in range(num_days)]

    # Shared academic calendar crunch periods
    midterm_indices = set(range(70, 77))
    project_sprint_indices = set(range(120, 127))
    final_crunch_indices = set(range(166, 180))

    records = []

    for _, student in students_df.iterrows():
        sid = student["student_id"]
        archetype = student["persona_archetype"]
        params = ARCHETYPE_PARAMS[archetype]

        # Small individual variation across students sharing the same archetype
        indiv_sleep_shift = float(rng.normal(0.0, 0.2)) if sid != "STU001" else 0.0
        indiv_study_shift = float(rng.normal(0.0, 0.25)) if sid != "STU001" else 0.0
        indiv_stress_shift = float(rng.normal(0.0, 0.3)) if sid != "STU001" else 0.0

        # Preserve Aarav Sharma (STU001) with crisp pre-exam burnout signature
        is_featured_aarav = sid == "STU001"
        crunch_mult = 1.0 if is_featured_aarav else params["crunch_mult"]

        # Hostel students tend to have slightly more late-night screen/social activity
        living_sleep_adj = -0.15 if student["living_arrangement"] == "Hostel" else 0.10

        for idx, d in enumerate(dates):
            dow = d.strftime("%A")
            is_weekend = dow in ["Saturday", "Sunday"]
            is_sunday = dow == "Sunday"

            is_midterm = idx in midterm_indices
            is_sprint = idx in project_sprint_indices
            is_final_crunch = idx in final_crunch_indices
            is_exam_week = is_midterm or is_sprint or is_final_crunch

            # 1. Lecture Hours
            if is_sunday:
                lecture_hours = 0.0
            elif dow == "Saturday":
                lecture_hours = float(np.round(rng.uniform(0.5, 2.0), 1))
            else:
                lecture_hours = float(np.round(np.clip(rng.normal(4.1, 0.5), 2.5, 5.5), 1))

            # 2. Study Hours & Assignment Load
            if is_final_crunch:
                severity_factor = min(1.0, (idx - 166) / 13.0) * crunch_mult
                base_study = (5.8 + 1.8 * severity_factor) if is_featured_aarav else (
                    3.6 + 3.4 * severity_factor
                )
                study_hours = float(
                    np.round(
                        np.clip(
                            rng.normal(base_study * (1.0 if is_featured_aarav else params["study_mult"]) + indiv_study_shift, 0.6),
                            2.5,
                            8.8,
                        ),
                        1,
                    )
                )
                if crunch_mult >= 0.85:
                    assignment_load = int(np.clip(rng.choice([7, 8, 9, 10], p=[0.1, 0.25, 0.4, 0.25]), 1, 10))
                elif crunch_mult >= 0.5:
                    assignment_load = int(np.clip(rng.choice([5, 6, 7, 8], p=[0.2, 0.35, 0.3, 0.15]), 1, 10))
                else:
                    assignment_load = int(np.clip(rng.choice([4, 5, 6, 7], p=[0.25, 0.4, 0.25, 0.1]), 1, 10))
            elif is_midterm or is_sprint:
                base_study = 5.4 if is_featured_aarav else 4.5 * params["study_mult"]
                study_hours = float(np.round(np.clip(rng.normal(base_study + indiv_study_shift, 0.65), 2.5, 7.8), 1))
                assignment_load = int(np.clip(rng.integers(6, 10) if crunch_mult > 0.6 else rng.integers(5, 8), 1, 10))
            elif is_weekend:
                base_study = 3.5 if is_featured_aarav else 3.2 * params["study_mult"]
                study_hours = float(np.round(np.clip(rng.normal(base_study + indiv_study_shift, 0.9), 1.0, 6.2), 1))
                assignment_load = int(np.clip(rng.integers(2, 6), 1, 10))
            else:
                base_study = 3.2 if is_featured_aarav else 3.1 * params["study_mult"]
                study_hours = float(np.round(np.clip(rng.normal(base_study + indiv_study_shift, 0.65), 1.5, 5.8), 1))
                assignment_load = int(np.clip(rng.integers(3, 7), 1, 10))

            # 3. Sleep Hours
            if is_final_crunch:
                severity_factor = min(1.0, (idx - 166) / 13.0) * crunch_mult
                sleep_mean = (5.4 - 0.5 * severity_factor) if is_featured_aarav else (
                    7.2 + params["sleep_bias"] + living_sleep_adj + indiv_sleep_shift - 1.8 * severity_factor
                )
                sleep_hours = float(np.round(np.clip(rng.normal(sleep_mean, 0.42), 4.1, 8.6), 1))
            elif is_midterm or is_sprint:
                sleep_mean = 5.8 if is_featured_aarav else (
                    6.8 + params["sleep_bias"] + living_sleep_adj + indiv_sleep_shift - 0.6 * crunch_mult
                )
                sleep_hours = float(np.round(np.clip(rng.normal(sleep_mean, 0.48), 4.5, 8.5), 1))
            elif is_weekend:
                sleep_mean = 7.8 if is_featured_aarav else (7.7 + params["sleep_bias"] + indiv_sleep_shift)
                sleep_hours = float(np.round(np.clip(rng.normal(sleep_mean, 0.55), 5.8, 9.4), 1))
            else:
                sleep_mean = 7.1 if is_featured_aarav else (7.1 + params["sleep_bias"] + living_sleep_adj + indiv_sleep_shift)
                sleep_hours = float(np.round(np.clip(rng.normal(sleep_mean, 0.48), 5.2, 8.8), 1))

            # 4. Non-Study Recreational Screen Time (Hours)
            if is_final_crunch:
                screen_mean = 4.2 if is_featured_aarav else (2.7 + params["screen_bias"] + 1.1 * crunch_mult)
                screen_time = float(np.round(np.clip(rng.normal(screen_mean, 0.55), 1.0, 6.2), 1))
            elif is_weekend:
                screen_mean = 3.8 if is_featured_aarav else (3.4 + params["screen_bias"])
                screen_time = float(np.round(np.clip(rng.normal(screen_mean, 0.65), 1.2, 6.0), 1))
            else:
                screen_mean = 2.4 if is_featured_aarav else (2.4 + params["screen_bias"] * 0.7)
                screen_time = float(np.round(np.clip(rng.normal(screen_mean, 0.48), 0.8, 5.2), 1))

            # 5. Caffeine (Cups)
            if is_final_crunch:
                base_caf = int(rng.choice([3, 4, 5], p=[0.25, 0.5, 0.25])) if is_featured_aarav else int(
                    np.round(2.5 + 1.5 * crunch_mult + params["caffeine_bias"] * 0.7 + rng.normal(0, 0.6))
                )
            elif is_midterm or is_sprint:
                base_caf = int(rng.choice([2, 3, 4], p=[0.3, 0.5, 0.2])) if is_featured_aarav else int(
                    np.round(2.0 + 0.8 * crunch_mult + params["caffeine_bias"] * 0.5 + rng.normal(0, 0.6))
                )
            elif is_weekend:
                base_caf = int(rng.choice([1, 2], p=[0.6, 0.4])) if is_featured_aarav else int(
                    np.round(1.3 + params["caffeine_bias"] * 0.4 + rng.normal(0, 0.5))
                )
            else:
                base_caf = int(rng.choice([1, 2, 3], p=[0.45, 0.45, 0.1])) if is_featured_aarav else int(
                    np.round(1.6 + params["caffeine_bias"] * 0.5 + rng.normal(0, 0.6))
                )
            caffeine_cups = int(np.clip(base_caf, 0, 5))

            # 6. Physical Activity (Minutes)
            if is_final_crunch:
                if is_featured_aarav:
                    physical_activity_mins = int(rng.choice([0, 10, 15], p=[0.55, 0.35, 0.1]))
                else:
                    act_mean = max(5.0, 28.0 * params["activity_mult"] - 18.0 * crunch_mult)
                    physical_activity_mins = int(np.clip(np.round(rng.normal(act_mean, 8) / 5) * 5, 0, 60))
            elif is_midterm:
                act_mean = 10.0 if is_featured_aarav else max(10.0, 30.0 * params["activity_mult"] - 10.0 * crunch_mult)
                physical_activity_mins = int(np.clip(np.round(rng.normal(act_mean, 8) / 5) * 5, 0, 60))
            elif is_weekend:
                act_mean = 45.0 if is_featured_aarav else 40.0 * params["activity_mult"]
                physical_activity_mins = int(np.clip(np.round(rng.normal(act_mean, 12) / 5) * 5, 0, 60))
            else:
                act_mean = 30.0 if is_featured_aarav else 30.0 * params["activity_mult"]
                physical_activity_mins = int(np.clip(np.round(rng.normal(act_mean, 10) / 5) * 5, 0, 60))

            # 7. Self-Reported Stress (1-10)
            if is_final_crunch:
                severity_factor = min(1.0, (idx - 166) / 13.0) * crunch_mult
                stress_mean = (8.3 + 0.8 * severity_factor) if is_featured_aarav else (
                    5.2 + 3.4 * severity_factor + params["stress_bias"] * 0.6 + indiv_stress_shift
                )
                stress = int(np.clip(np.round(rng.normal(stress_mean, 0.7)), 3 if not is_featured_aarav else 7, 10))
            elif is_midterm or is_sprint:
                stress_mean = 7.4 if is_featured_aarav else (5.8 + 1.5 * crunch_mult + params["stress_bias"] * 0.5 + indiv_stress_shift)
                stress = int(np.clip(np.round(rng.normal(stress_mean, 0.8)), 3, 10))
            elif is_weekend:
                stress_mean = 3.2 if is_featured_aarav else (3.4 + params["stress_bias"] * 0.5 + indiv_stress_shift)
                stress = int(np.clip(np.round(rng.normal(stress_mean, 0.85)), 1, 7))
            else:
                stress_mean = 4.6 if is_featured_aarav else (4.5 + params["stress_bias"] * 0.6 + indiv_stress_shift)
                stress = int(np.clip(np.round(rng.normal(stress_mean, 0.9)), 1, 8))

            # 8. Focus Score (1-10)
            if is_final_crunch:
                severity_factor = min(1.0, (idx - 166) / 13.0) * crunch_mult
                focus_mean = (4.5 - 0.7 * severity_factor) if is_featured_aarav else (
                    7.2 + params["focus_bias"] * 0.6 - 2.6 * severity_factor
                )
                focus = int(np.clip(np.round(rng.normal(focus_mean, 0.8)), 2, 9 if not is_featured_aarav else 6))
            elif is_midterm or is_sprint:
                focus_mean = 6.1 if is_featured_aarav else (6.8 + params["focus_bias"] * 0.5 - 0.9 * crunch_mult)
                focus = int(np.clip(np.round(rng.normal(focus_mean, 0.85)), 3, 9))
            elif is_weekend:
                focus_mean = 6.8 if is_featured_aarav else (6.9 + params["focus_bias"] * 0.5)
                focus = int(np.clip(np.round(rng.normal(focus_mean, 1.0)), 3, 10))
            else:
                focus_mean = 7.3 if is_featured_aarav else (7.2 + params["focus_bias"] * 0.6)
                focus = int(np.clip(np.round(rng.normal(focus_mean, 0.85)), 4, 10))

            records.append(
                {
                    "student_id": sid,
                    "date": d.strftime("%Y-%m-%d"),
                    "day_of_week": dow,
                    "study_hours": study_hours,
                    "lecture_hours": lecture_hours,
                    "assignment_load_score": assignment_load,
                    "sleep_hours": sleep_hours,
                    "screen_time_non_study_hours": screen_time,
                    "caffeine_cups": caffeine_cups,
                    "physical_activity_mins": physical_activity_mins,
                    "self_reported_stress": stress,
                    "focus_score": focus,
                    "exam_week": "Yes" if is_exam_week else "No",
                }
            )

    wellness_df = pd.DataFrame(records)
    wellness_df.to_csv(wellness_output_path, index=False)

    print(f"Students roster saved to: {students_output_path} ({len(students_df)} students)")
    print(f"Daily wellness telemetry saved to: {wellness_output_path} ({len(wellness_df)} rows, {len(wellness_df.columns)} columns)")
    print("Archetype distribution across cohort:")
    print(students_df["persona_archetype"].value_counts().to_string())
    return students_df, wellness_df


if __name__ == "__main__":
    generate_student_dataset()
