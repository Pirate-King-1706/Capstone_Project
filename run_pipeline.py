"""
run_pipeline.py
---------------
Executes the complete CRISP-DM analytical and ML modeling pipeline for the
45-student cohort:
1. Loads students.csv and student_study_wellness_data.csv (8,100 daily records)
2. Performs Feature Engineering:
   - Total academic hours
   - Sleep deficit hours (relative to 7.5h healthy benchmark)
   - Study efficiency ratio (focus_score / total_academic_hours)
   - Composite Burnout Risk Score (0-100) and Burnout Category (Low, Moderate, High)
3. Trains and evaluates ML models (Random Forest & Multinomial Logistic Regression)
   using GroupShuffleSplit by student_id to ensure zero data leakage across students
4. Computes cohort-wide and per-student 7-day rolling metrics vs. semester baseline
5. Generates high-resolution visualization assets in assets/
6. Generates tailored 4-nudge coaching plans for every student & updates
   coaching_recommendations.txt
7. Exports summary_metrics.json and embeds live cohort data into
   student_burnout_dashboard.html for 100% offline browser execution
"""

import os
import re
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler


def categorize_burnout(score):
    if score < 40.0:
        return "Low"
    elif score < 70.0:
        return "Moderate"
    return "High"


def build_student_nudges(student_row, m7, mbase):
    """Generates 4 personalized, non-medical coaching nudges tailored to a student's 7-day metrics."""
    first_name = student_row["name"].split()[0]
    sleep_7d = m7["avg_sleep_hours"]
    deficit = m7["avg_sleep_deficit"]
    acad_7d = m7["avg_total_academic_hours"]
    study_7d = m7["avg_study_hours"]
    eff_7d = m7["avg_study_efficiency"]
    screen_7d = m7["avg_screen_time"]
    stress_7d = m7["avg_stress"]
    act_7d = m7["avg_physical_activity"]

    # Nudge 1: Sleep Recovery
    if deficit >= 1.5:
        n1_target = "Target: +1.5h Sleep"
        n1_tone = "border-rose"
        n1_body = (
            f"{first_name}'s nightly sleep averaged {sleep_7d:.1f}h (-{deficit:.1f}h daily deficit, "
            f"~{deficit*7:.1f}h weekly debt). Advance bedtime by 45 minutes rather than oversleeping on weekends."
        )
        n1_steps = [
            "<strong>3:00 PM Caffeine Curfew:</strong> Avoid coffee, chai, and energy drinks after 3 PM to protect deep sleep.",
            "<strong>Consistent Sleep Window:</strong> Keep lights out within a 30-minute window nightly at 19-21°C.",
        ]
    elif deficit >= 0.6:
        n1_target = "Target: 7.5h Sleep"
        n1_tone = "border-amber"
        n1_body = (
            f"Sleep averaged {sleep_7d:.1f}h, creating a mild -{deficit:.1f}h daily debt. "
            "Restoring an extra 30-45 minutes nightly will sharpen working memory during problem sets."
        )
        n1_steps = [
            "<strong>20-Min Earlier Wind-Down:</strong> Start bedtime prep 20 minutes earlier on weekdays.",
            "<strong>Caffeine Cutoff:</strong> Limit caffeine to <= 2 cups before 2:00 PM.",
        ]
    else:
        n1_target = "Maintain 7.5h+"
        n1_tone = "border-emerald"
        n1_body = (
            f"Strong sleep hygiene ({sleep_7d:.1f}h/night). Maintaining this circadian consistency "
            "protects long-term memory consolidation and emotional resilience."
        )
        n1_steps = [
            "<strong>Protect Sleep Anchor:</strong> Keep your wake time within 45 minutes even on weekends.",
            "<strong>Morning Daylight:</strong> Get 10 minutes of natural morning light to lock circadian rhythm.",
        ]

    # Nudge 2: Study Pacing & Efficiency
    if eff_7d < 0.70 or acad_7d > 8.5:
        n2_target = "Cap at 5.5h Study"
        n2_tone = "border-amber"
        n2_body = (
            f"Logging {acad_7d:.1f}h/day academic load with a {eff_7d:.2f} efficiency ratio signals "
            "diminishing returns ('Zombie Studying'). Shift from marathon hours to focused ultradian blocks."
        )
        n2_steps = [
            "<strong>50/10 Pomodoro Rhythm:</strong> 50 mins single-task deep work + 10 mins screen-free rest.",
            "<strong>Active Recall Practice:</strong> Replace passive re-reading with timed practice problems on paper.",
        ]
    else:
        n2_target = "Sustain Deep Work"
        n2_tone = "border-emerald"
        n2_body = (
            f"Academic pacing is well balanced ({acad_7d:.1f}h total load, efficiency {eff_7d:.2f}). "
            "Preserve high cognitive yield by prioritizing difficult topics in peak energy blocks."
        )
        n2_steps = [
            "<strong>Peak-Hour Scheduling:</strong> Tackle toughest coursework in your first 90-minute morning block.",
            "<strong>Weekly Buffer Slot:</strong> Keep 2 hours on Sunday open for catching up without stress.",
        ]

    # Nudge 3: Digital Detox
    if screen_7d > 3.0:
        n3_target = "Target: <= 2.2h Screen"
        n3_tone = "border-rose"
        n3_body = (
            f"Non-study screen exposure hit {screen_7d:.1f}h/day, indicating late-night decompression scrolling "
            "that suppresses melatonin and delays sleep onset."
        )
        n3_steps = [
            "<strong>60-Min Digital Sunset:</strong> Power down phones and recreational tabs 60 minutes before bed.",
            "<strong>Friction Charging:</strong> Charge your phone across the room overnight instead of on your pillow.",
        ]
    else:
        n3_target = "Screen Hygiene OK"
        n3_tone = "border-emerald"
        n3_body = (
            f"Recreational screen time is controlled at {screen_7d:.1f}h/day. "
            "Continue keeping social apps muted during active study sessions."
        )
        n3_steps = [
            "<strong>Batch Notifications:</strong> Check messaging apps only during scheduled 10-minute breaks.",
            "<strong>Blue-Light Guard:</strong> Keep night-shift filter active after 9:00 PM.",
        ]

    # Nudge 4: Stress & Movement
    if stress_7d >= 7.0 or act_7d < 20.0:
        n4_target = "15-30m Movement"
        n4_tone = "border-rose" if stress_7d >= 8.0 else "border-amber"
        n4_body = (
            f"Stress averaged {stress_7d:.1f}/10 while physical activity dropped to {act_7d:.0f} mins/day. "
            "Brief aerobic movement metabolizes cortisol and restores prefrontal focus."
        )
        n4_steps = [
            "<strong>15-Minute Sunlight Walk:</strong> Walk briskly outdoors between afternoon study blocks.",
            "<strong>Physiological Sighs:</strong> Use 3 slow double-inhale, long-exhale breaths when stress spikes.",
        ]
    else:
        n4_target = "Keep 30m+ Activity"
        n4_tone = "border-emerald"
        n4_body = (
            f"Stress is steady ({stress_7d:.1f}/10) supported by {act_7d:.0f} mins/day of movement. "
            "Regular exercise acts as a reliable buffer during upcoming deadline sprints."
        )
        n4_steps = [
            "<strong>Non-Negotiable Movement:</strong> Treat your daily 30-min workout/walk like an exam appointment.",
            "<strong>Evening Brain Dump:</strong> Jot tomorrow's top 3 tasks on paper before bed to clear mental clutter.",
        ]

    return [
        {"title": "1. Sleep Debt Recovery Protocol", "target": n1_target, "tone": n1_tone, "body": n1_body, "steps": n1_steps},
        {"title": "2. Academic Pacing & Pomodoro", "target": n2_target, "tone": n2_tone, "body": n2_body, "steps": n2_steps},
        {"title": "3. Digital Sunset & Screen Detox", "target": n3_target, "tone": n3_tone, "body": n3_body, "steps": n3_steps},
        {"title": "4. Stress Buffer & Movement", "target": n4_target, "tone": n4_tone, "body": n4_body, "steps": n4_steps},
    ]


def write_coaching_file(students_summary, output_path="coaching_recommendations.txt"):
    featured = next(s for s in students_summary if s["profile"]["student_id"] == "STU001")
    high_risk = [s for s in students_summary if categorize_burnout(s["metrics_7d"]["avg_burnout_score"]) == "High"]
    mod_risk = [s for s in students_summary if categorize_burnout(s["metrics_7d"]["avg_burnout_score"]) == "Moderate"]
    low_risk = [s for s in students_summary if categorize_burnout(s["metrics_7d"]["avg_burnout_score"]) == "Low"]

    lines = [
        "=" * 80,
        "COHORT & PERSONALIZED RECOVERY COACHING RECOMMENDATIONS",
        f"Cohort Size: {len(students_summary)} Students | High Risk: {len(high_risk)} | Moderate: {len(mod_risk)} | Low: {len(low_risk)}",
        "Evaluation Date: November 28, 2026 | Theme: Samsung Solve for Tomorrow (Health & Education)",
        "=" * 80,
        "",
        f"FEATURED CASE STUDY: {featured['profile']['name']} ({featured['profile']['student_id']}) - "
        f"{featured['profile']['department']}, {featured['profile']['year_of_study']}",
        f"7-Day Avg Burnout Score: {featured['metrics_7d']['avg_burnout_score']:.1f}/100 | "
        f"Latest Day Score: {featured['metrics_7d']['latest_burnout_score']:.1f}/100 ({featured['metrics_7d']['latest_burnout_category']} Risk)",
        "-" * 80,
    ]

    for nudge in featured["nudges"]:
        clean_body = re.sub(r"<[^>]+>", "", nudge["body"])
        lines.append(f"[{nudge['title'].upper()}] ({nudge['target']})")
        lines.append(f"Guidance: {clean_body}")
        for idx, step in enumerate(nudge["steps"], 1):
            clean_step = re.sub(r"<[^>]+>", "", step)
            lines.append(f"  {idx}. {clean_step}")
        lines.append("")

    lines.append("=" * 80)
    lines.append("TOP HIGH-RISK COHORT STUDENTS FLAGGED FOR PREVENTIVE CHECK-IN (LAST 7 DAYS)")
    lines.append("=" * 80)
    top_flagged = sorted(
        students_summary,
        key=lambda s: s["metrics_7d"]["avg_burnout_score"],
        reverse=True,
    )[:10]
    for s in top_flagged:
        p = s["profile"]
        m = s["metrics_7d"]
        lines.append(
            f"- {p['student_id']} | {p['name']:<18} | {p['department']:<19} | "
            f"7d Burnout: {m['avg_burnout_score']:>5.1f} ({categorize_burnout(m['avg_burnout_score']):<8}) | "
            f"Sleep: {m['avg_sleep_hours']:.1f}h | Study+Lec: {m['avg_total_academic_hours']:.1f}h | Eff: {m['avg_study_efficiency']:.2f}"
        )
    lines.append("=" * 80)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Updated {output_path} successfully.")


def run_crispdm_pipeline():
    os.makedirs("assets", exist_ok=True)

    # -------------------------------------------------------------------------
    # STEP 1 & 2: Business & Data Understanding
    # -------------------------------------------------------------------------
    students_path = "students.csv"
    data_path = "student_study_wellness_data.csv"
    if not os.path.exists(students_path) or not os.path.exists(data_path):
        from generate_dataset import generate_student_dataset
        generate_student_dataset(students_path, data_path)

    students_df = pd.read_csv(students_path)
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    print(f"Loaded {len(students_df)} students and {len(df)} daily telemetry records ({df.shape[1]} columns).")

    # -------------------------------------------------------------------------
    # STEP 3: Data Preparation & Feature Engineering
    # -------------------------------------------------------------------------
    df["total_academic_hours"] = np.round(df["study_hours"] + df["lecture_hours"], 1)
    df["sleep_deficit_hours"] = np.round(np.maximum(0.0, 7.5 - df["sleep_hours"]), 2)
    df["study_efficiency_ratio"] = np.round(
        df["focus_score"] / np.maximum(1.0, df["total_academic_hours"]), 2
    )

    stress_norm = np.clip((df["self_reported_stress"] - 1.0) / 9.0, 0, 1) * 100.0
    sleep_deficit_norm = np.clip(df["sleep_deficit_hours"] / 3.5, 0, 1) * 100.0
    academic_norm = np.clip((df["total_academic_hours"] - 3.0) / 9.0, 0, 1) * 100.0
    screen_norm = np.clip((df["screen_time_non_study_hours"] - 1.0) / 4.5, 0, 1) * 100.0
    activity_bonus = np.clip(df["physical_activity_mins"] / 60.0, 0, 1) * 12.0

    raw_burnout_score = (
        0.30 * stress_norm
        + 0.30 * sleep_deficit_norm
        + 0.25 * academic_norm
        + 0.15 * screen_norm
        - activity_bonus
    )
    df["burnout_risk_score"] = np.round(np.clip(raw_burnout_score, 0.0, 100.0), 1)
    df["burnout_category"] = df["burnout_risk_score"].apply(categorize_burnout)

    # Save enriched dataset
    df.to_csv("student_study_wellness_enriched.csv", index=False)
    print("Feature engineering complete. Target category distribution across all 8,100 rows:")
    print(df["burnout_category"].value_counts())

    # -------------------------------------------------------------------------
    # STEP 4: Predictive / Classification Modeling (Group-Aware Student Split)
    # -------------------------------------------------------------------------
    feature_cols = [
        "study_hours",
        "lecture_hours",
        "assignment_load_score",
        "sleep_hours",
        "screen_time_non_study_hours",
        "caffeine_cups",
        "physical_activity_mins",
        "self_reported_stress",
        "focus_score",
        "total_academic_hours",
        "sleep_deficit_hours",
        "study_efficiency_ratio",
    ]

    X = df[feature_cols]
    y = df["burnout_category"]
    groups = df["student_id"]

    # Hold out 20% of students (9 unseen students, 1,620 days) to verify generalization
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    rf_clf = RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42)
    rf_clf.fit(X_train, y_train)
    y_pred_rf = rf_clf.predict(X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    lr_clf = LogisticRegression(max_iter=1000, random_state=42)
    lr_clf.fit(X_train_scaled, y_train)
    y_pred_lr = lr_clf.predict(X_test_scaled)

    # -------------------------------------------------------------------------
    # STEP 5: Evaluation
    # -------------------------------------------------------------------------
    rf_acc = accuracy_score(y_test, y_pred_rf)
    rf_f1 = f1_score(y_test, y_pred_rf, average="macro")
    lr_acc = accuracy_score(y_test, y_pred_lr)
    lr_f1 = f1_score(y_test, y_pred_lr, average="macro")

    labels_order = ["Low", "Moderate", "High"]
    cm_rf = confusion_matrix(y_test, y_pred_rf, labels=labels_order).tolist()
    cm_lr = confusion_matrix(y_test, y_pred_lr, labels=labels_order).tolist()

    print("\n--- Model Evaluation (Group-Split on Unseen Students) ---")
    print(f"Train Rows: {len(X_train)} ({df.iloc[train_idx]['student_id'].nunique()} students) | "
          f"Test Rows: {len(X_test)} ({df.iloc[test_idx]['student_id'].nunique()} unseen students)")
    print(f"Random Forest Accuracy: {rf_acc:.3f}, Macro F1: {rf_f1:.3f}")
    print(f"Logistic Regression Accuracy: {lr_acc:.3f}, Macro F1: {lr_f1:.3f}")
    print("\nRandom Forest Classification Report:")
    print(classification_report(y_test, y_pred_rf, target_names=labels_order))

    feature_importances = sorted(
        [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(feature_cols, rf_clf.feature_importances_)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # -------------------------------------------------------------------------
    # STEP 6: Per-Student & Cohort 7-Day Window Analysis
    # -------------------------------------------------------------------------
    max_date = df["date"].max()
    cutoff_7d = max_date - pd.Timedelta(days=6)

    def summarize_window(sub_df):
        return {
            "avg_study_hours": round(float(sub_df["study_hours"].mean()), 2),
            "avg_lecture_hours": round(float(sub_df["lecture_hours"].mean()), 2),
            "avg_total_academic_hours": round(float(sub_df["total_academic_hours"].mean()), 2),
            "avg_sleep_hours": round(float(sub_df["sleep_hours"].mean()), 2),
            "avg_sleep_deficit": round(float(sub_df["sleep_deficit_hours"].mean()), 2),
            "avg_screen_time": round(float(sub_df["screen_time_non_study_hours"].mean()), 2),
            "avg_physical_activity": round(float(sub_df["physical_activity_mins"].mean()), 1),
            "avg_caffeine_cups": round(float(sub_df["caffeine_cups"].mean()), 1),
            "avg_stress": round(float(sub_df["self_reported_stress"].mean()), 1),
            "avg_focus_score": round(float(sub_df["focus_score"].mean()), 1),
            "avg_study_efficiency": round(float(sub_df["study_efficiency_ratio"].mean()), 2),
            "avg_burnout_score": round(float(sub_df["burnout_risk_score"].mean()), 1),
        }

    students_payload = []
    for _, stu in students_df.iterrows():
        sid = stu["student_id"]
        sdf = df[df["student_id"] == sid].sort_values("date")
        last_7 = sdf[sdf["date"] >= cutoff_7d]
        baseline = sdf[sdf["date"] < cutoff_7d]

        m7 = summarize_window(last_7)
        m7["high_stress_days_count"] = int((last_7["self_reported_stress"] >= 8).sum())
        m7["severe_burnout_days_count"] = int((last_7["burnout_risk_score"] >= 70).sum())
        m7["latest_burnout_score"] = round(float(last_7.iloc[-1]["burnout_risk_score"]), 1)
        m7["latest_burnout_category"] = str(last_7.iloc[-1]["burnout_category"])
        m7["avg_assignment_load"] = round(float(last_7["assignment_load_score"].mean()), 1)

        mbase = summarize_window(baseline)

        recent_records = []
        for _, row in last_7.iterrows():
            recent_records.append(
                {
                    "date": row["date"].strftime("%Y-%m-%d"),
                    "day": row["day_of_week"][:3],
                    "study_hours": float(row["study_hours"]),
                    "lecture_hours": float(row["lecture_hours"]),
                    "total_academic_hours": float(row["total_academic_hours"]),
                    "sleep_hours": float(row["sleep_hours"]),
                    "screen_time": float(row["screen_time_non_study_hours"]),
                    "stress": int(row["self_reported_stress"]),
                    "focus_score": int(row["focus_score"]),
                    "efficiency": float(row["study_efficiency_ratio"]),
                    "burnout_score": float(row["burnout_risk_score"]),
                    "category": str(row["burnout_category"]),
                }
            )

        profile = {
            "student_id": str(stu["student_id"]),
            "name": str(stu["name"]),
            "age": int(stu["age"]),
            "gender": str(stu["gender"]),
            "department": str(stu["department"]),
            "year_of_study": str(stu["year_of_study"]),
            "semester": str(stu["semester"]),
            "gpa_previous_sem": float(stu["gpa_previous_sem"]),
            "living_arrangement": str(stu["living_arrangement"]),
            "extracurricular_hours_weekly": float(stu["extracurricular_hours_weekly"]),
            "persona_archetype": str(stu["persona_archetype"]),
            "period": "Last 7 Days (Nov 21 - Nov 27, 2026)",
        }

        nudges = build_student_nudges(stu, m7, mbase)
        students_payload.append(
            {
                "profile": profile,
                "metrics_7d": m7,
                "metrics_baseline": mbase,
                "recent_records": recent_records,
                "nudges": nudges,
            }
        )

    # Cohort Aggregates (Last 7 Days vs Baseline)
    all_7d = df[df["date"] >= cutoff_7d]
    all_base = df[df["date"] < cutoff_7d]
    cohort_7d = summarize_window(all_7d)
    cohort_base = summarize_window(all_base)

    risk_counts = {"High": 0, "Moderate": 0, "Low": 0}
    for s in students_payload:
        # Categorize each student's 7-day average burnout level for cohort overview
        avg_cat = categorize_burnout(s["metrics_7d"]["avg_burnout_score"])
        s["metrics_7d"]["avg_burnout_category"] = avg_cat
        risk_counts[avg_cat] += 1

    dept_stats = []
    merged_7d = all_7d.merge(students_df[["student_id", "department"]], on="student_id")
    for dept, grp in merged_7d.groupby("department"):
        dept_stats.append(
            {
                "department": dept,
                "student_count": int(grp["student_id"].nunique()),
                "avg_burnout": round(float(grp["burnout_risk_score"].mean()), 1),
                "avg_sleep": round(float(grp["sleep_hours"].mean()), 2),
                "avg_study": round(float(grp["study_hours"].mean()), 2),
            }
        )

    cohort_overview = {
        "total_students": len(students_df),
        "total_daily_records": len(df),
        "days_per_student": int(df.groupby("student_id").size().iloc[0]),
        "risk_distribution_7d": risk_counts,
        "cohort_metrics_7d": cohort_7d,
        "cohort_metrics_baseline": cohort_base,
        "department_breakdown": sorted(dept_stats, key=lambda d: d["avg_burnout"], reverse=True),
    }

    # -------------------------------------------------------------------------
    # STEP 7: Visualization Generation (High-res 300 DPI)
    # -------------------------------------------------------------------------
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["grid.color"] = "#E2E8F0"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.7

    # Featured student STU001 (Aarav) + Cohort daily averages
    aarav_df = df[df["student_id"] == "STU001"].sort_values("date")
    cohort_daily = df.groupby("date").agg(
        total_academic_mean=("total_academic_hours", "mean"),
        sleep_mean=("sleep_hours", "mean"),
        burnout_mean=("burnout_risk_score", "mean"),
        burnout_p75=("burnout_risk_score", lambda x: np.percentile(x, 75)),
        burnout_p25=("burnout_risk_score", lambda x: np.percentile(x, 25)),
    ).reset_index()

    # CHART 1: assets/weekly_study_vs_sleep.png
    last_14_aarav = aarav_df.tail(14)
    last_14_cohort = cohort_daily.tail(14)
    dates_14 = last_14_aarav["date"].dt.strftime("%b %d")
    x = np.arange(len(dates_14))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(11, 5.5), dpi=300)
    ax1.bar(
        x - width / 2,
        last_14_aarav["total_academic_hours"],
        width,
        label="STU001 (Aarav) Academic Load",
        color="#3B82F6",
        edgecolor="#1D4ED8",
        alpha=0.9,
    )
    ax1.bar(
        x + width / 2,
        last_14_aarav["sleep_hours"],
        width,
        label="STU001 (Aarav) Sleep Hours",
        color="#10B981",
        edgecolor="#047857",
        alpha=0.9,
    )
    ax1.plot(
        x,
        last_14_cohort["total_academic_mean"],
        color="#1E3A8A",
        marker="o",
        markersize=4,
        linewidth=1.8,
        label="45-Student Cohort Avg Load",
    )
    ax1.plot(
        x,
        last_14_cohort["sleep_mean"],
        color="#065F46",
        marker="s",
        markersize=4,
        linewidth=1.8,
        label="45-Student Cohort Avg Sleep",
    )

    ax1.axhline(7.5, color="#059669", linestyle=":", linewidth=1.8, label="Sleep Benchmark (7.5h)")
    ax1.axhline(8.0, color="#EF4444", linestyle="--", linewidth=1.4, label="Fatigue Threshold (8.0h)")
    ax1.axvspan(6.5, 13.5, color="#FEE2E2", alpha=0.4, label="Final Exam Crunch Window")

    ax1.set_ylabel("Hours / Day", fontsize=11, fontweight="bold", color="#1E293B")
    ax1.set_title(
        "14-Day Academic Load vs. Sleep Duration: STU001 (Aarav) vs. 45-Student Cohort",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
        color="#0F172A",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(dates_14, rotation=35, ha="right", fontsize=9)
    ax1.set_ylim(0, 14.0)
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8)

    last_sleep = last_14_aarav["sleep_hours"].iloc[-1]
    ax1.annotate(
        f"STU001 Deficit: {7.5 - last_sleep:.1f}h",
        xy=(13 + width / 2, last_sleep),
        xytext=(10.2, last_sleep + 2.2),
        arrowprops=dict(facecolor="#DC2626", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9,
        fontweight="bold",
        color="#DC2626",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#F87171", lw=1),
    )

    plt.tight_layout()
    chart1_path = os.path.join("assets", "weekly_study_vs_sleep.png")
    fig.savefig(chart1_path, dpi=300)
    plt.close(fig)
    print(f"Generated chart 1: {chart1_path}")

    # CHART 2: assets/burnout_trend_and_drivers.png
    fig, (ax_top, ax_bottom) = plt.subplots(
        2, 1, figsize=(11, 8.5), dpi=300, gridspec_kw={"height_ratios": [1.4, 1.0]}
    )

    ax_top.fill_between(cohort_daily["date"], 0, 40, color="#DCFCE7", alpha=0.5, label="Low Risk Zone (<40)")
    ax_top.fill_between(cohort_daily["date"], 40, 70, color="#FEF3C7", alpha=0.5, label="Moderate Risk Zone (40-70)")
    ax_top.fill_between(cohort_daily["date"], 70, 100, color="#FEE2E2", alpha=0.5, label="High Risk Zone (≥70)")

    # Cohort IQR band and mean
    ax_top.fill_between(
        cohort_daily["date"],
        cohort_daily["burnout_p25"],
        cohort_daily["burnout_p75"],
        color="#94A3B8",
        alpha=0.25,
        label="45-Student Cohort IQR (25th-75th pct)",
    )
    ax_top.plot(
        cohort_daily["date"],
        cohort_daily["burnout_mean"].rolling(7, min_periods=1).mean(),
        color="#0F172A",
        linewidth=2.0,
        linestyle="--",
        label="Cohort Mean (7d MA)",
    )

    aarav_ma = aarav_df["burnout_risk_score"].rolling(7, min_periods=1).mean()
    ax_top.plot(
        aarav_df["date"],
        aarav_ma,
        color="#4338CA",
        linewidth=2.5,
        label="STU001 (Aarav) 7d MA",
    )

    ax_top.set_title(
        "180-Day Cohort Burnout Trajectory (n=45 Students) & Algorithmic Drivers",
        fontsize=13,
        fontweight="bold",
        pad=12,
        color="#0F172A",
    )
    ax_top.set_ylabel("Burnout Score (0-100)", fontsize=10, fontweight="bold", color="#1E293B")
    ax_top.set_ylim(10, 100)
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_top.xaxis.set_major_locator(mdates.MonthLocator())
    ax_top.grid(True)
    ax_top.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8)

    ax_top.annotate(
        "Final Exam Surge\n(High-Risk Subgroup >70)",
        xy=(aarav_df["date"].iloc[-1], aarav_ma.iloc[-1]),
        xytext=(aarav_df["date"].iloc[-52], 78),
        arrowprops=dict(facecolor="#B91C1C", shrink=0.08, width=1.5, headwidth=6),
        fontsize=9,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#F87171", lw=1),
    )

    top_n = 7
    top_drivers = feature_importances[:top_n][::-1]
    feats = [d["feature"].replace("_", " ").title() for d in top_drivers]
    imps = [d["importance"] * 100 for d in top_drivers]

    bars = ax_bottom.barh(feats, imps, color="#6366F1", edgecolor="#4338CA", alpha=0.85, height=0.6)
    ax_bottom.set_xlabel(
        "Relative Importance (% Contribution Across 8,100 Daily Records)",
        fontsize=10,
        fontweight="bold",
        color="#1E293B",
    )
    ax_bottom.set_title(
        "Top Predictors of Burnout Classification (Random Forest, Group-Split Evaluation)",
        fontsize=11,
        fontweight="bold",
        pad=10,
        color="#1E293B",
    )
    ax_bottom.set_xlim(0, max(imps) * 1.25)
    ax_bottom.grid(True, axis="x")

    for bar in bars:
        w = bar.get_width()
        ax_bottom.text(
            w + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color="#312E81",
        )

    plt.tight_layout()
    chart2_path = os.path.join("assets", "burnout_trend_and_drivers.png")
    fig.savefig(chart2_path, dpi=300)
    plt.close(fig)
    print(f"Generated chart 2: {chart2_path}")

    # CHART 3: assets/subject_or_activity_breakdown.png
    fig, (ax_bar, ax_diff) = plt.subplots(
        1, 2, figsize=(12.2, 5.5), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]}
    )

    activities = [
        "Sleep",
        "Self-Study",
        "Lectures",
        "Recreational Screen",
        "Physical Activity",
        "Meals & Personal Time",
    ]

    def build_24h_vec(m):
        s = m["avg_sleep_hours"]
        st = m["avg_study_hours"]
        le = m["avg_lecture_hours"]
        sc = m["avg_screen_time"]
        ph = m["avg_physical_activity"] / 60.0
        ot = max(0.0, 24.0 - (s + st + le + sc + ph))
        return [s, st, le, sc, ph, ot]

    high_risk_ids = [
        s["profile"]["student_id"] for s in students_payload if s["metrics_7d"]["avg_burnout_category"] == "High"
    ]
    high_risk_7d = summarize_window(all_7d[all_7d["student_id"].isin(high_risk_ids)]) if high_risk_ids else cohort_7d

    base_vals = build_24h_vec(cohort_base)
    cohort_crun_vals = build_24h_vec(cohort_7d)
    high_crun_vals = build_24h_vec(high_risk_7d)

    colors = ["#10B981", "#3B82F6", "#6366F1", "#F59E0B", "#EC4899", "#94A3B8"]
    y_pos = np.arange(3)
    y_labels = [
        "Cohort Baseline\n(45 Students)",
        "Cohort Last 7d\n(All 45 Students)",
        f"High-Risk Group\n(n={len(high_risk_ids)} Students)",
    ]
    rows_vals = [base_vals, cohort_crun_vals, high_crun_vals]

    lefts = [0.0, 0.0, 0.0]
    for i, act in enumerate(activities):
        for r_idx in range(3):
            val = rows_vals[r_idx][i]
            lbl = act if r_idx == 0 else None
            ax_bar.barh(r_idx, val, left=lefts[r_idx], color=colors[i], edgecolor="white", height=0.52, label=lbl)
            if val >= 2.0:
                ax_bar.text(
                    lefts[r_idx] + val / 2,
                    r_idx,
                    f"{val:.1f}h",
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=8.2,
                )
            lefts[r_idx] += val

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold")
    ax_bar.set_xlabel("Hours / 24-Hour Day", fontsize=10, fontweight="bold", color="#1E293B")
    ax_bar.set_xlim(0, 24)
    ax_bar.set_title("24-Hour Time Allocation: Cohort vs. High-Risk Group", fontsize=11, fontweight="bold", pad=12, color="#0F172A")
    ax_bar.legend(loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=True, fontsize=8)

    # Right panel: High-Risk Group shift from Cohort Baseline
    deltas = [h - b for h, b in zip(high_crun_vals, base_vals)]
    delta_colors = [
        "#EF4444"
        if (d < 0 and act in ["Sleep", "Physical Activity", "Meals & Personal Time"])
        or (d > 0 and act in ["Self-Study", "Recreational Screen", "Lectures"])
        else "#10B981"
        for d, act in zip(deltas, activities)
    ]

    y_acts = np.arange(len(activities))
    bars_diff = ax_diff.barh(y_acts, deltas, color=delta_colors, alpha=0.85, height=0.55)
    ax_diff.axvline(0, color="#64748B", linestyle="-", linewidth=1)
    ax_diff.set_xlim(-4.8, 5.0)
    ax_diff.set_yticks(y_acts)
    ax_diff.set_yticklabels(activities, fontsize=9)
    ax_diff.set_xlabel("Net Shift (High-Risk vs. Baseline)", fontsize=9, fontweight="bold", color="#1E293B")
    ax_diff.set_title("Schedule Shift (High-Risk Group)", fontsize=11, fontweight="bold", pad=12, color="#0F172A")
    ax_diff.grid(True, axis="x")

    for bar in bars_diff:
        w = bar.get_width()
        sign = "+" if w > 0 else ""
        if w >= 0:
            ax_diff.text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{sign}{w:.1f}h", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#1E293B")
        else:
            ax_diff.text(w - 0.15, bar.get_y() + bar.get_height() / 2, f"{sign}{w:.1f}h", va="center", ha="right", fontsize=8.5, fontweight="bold", color="#DC2626")

    plt.tight_layout()
    chart3_path = os.path.join("assets", "subject_or_activity_breakdown.png")
    fig.savefig(chart3_path, dpi=300)
    plt.close(fig)
    print(f"Generated chart 3: {chart3_path}")

    # -------------------------------------------------------------------------
    # STEP 8: Export Coaching Text, Summary JSON, and Embed in Dashboard
    # -------------------------------------------------------------------------
    write_coaching_file(students_payload, "coaching_recommendations.txt")

    dashboard_data = {
        "cohort_overview": cohort_overview,
        "model_performance": {
            "evaluation_strategy": "GroupShuffleSplit by student_id (80% train / 20% unseen students)",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_students": int(df.iloc[train_idx]["student_id"].nunique()),
            "test_students": int(df.iloc[test_idx]["student_id"].nunique()),
            "random_forest": {
                "accuracy": round(rf_acc, 3),
                "macro_f1": round(rf_f1, 3),
                "confusion_matrix": cm_rf,
            },
            "logistic_regression": {
                "accuracy": round(lr_acc, 3),
                "macro_f1": round(lr_f1, 3),
                "confusion_matrix": cm_lr,
            },
            "labels": labels_order,
            "feature_importances": feature_importances,
        },
        "students": students_payload,
    }

    with open("summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(dashboard_data, f, indent=2)
    print("Exported summary_metrics.json successfully.")

    # Inject into student_burnout_dashboard.html if it exists and has placeholders
    html_path = "student_burnout_dashboard.html"
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        start_marker = "/* EMBEDDED_DATA_START */"
        end_marker = "/* EMBEDDED_DATA_END */"
        if start_marker in html_content and end_marker in html_content:
            json_str = json.dumps(dashboard_data)
            replacement = f"{start_marker}\n    window.DASHBOARD_DATA = {json_str};\n    {end_marker}"
            updated_html = re.sub(
                re.escape(start_marker) + r".*?" + re.escape(end_marker),
                lambda _: replacement,
                html_content,
                flags=re.DOTALL,
            )
            with open(html_path, "w", encoding="utf-8") as f:
                f.write(updated_html)
            print(f"Embedded live 45-student dataset into {html_path}.")

    return dashboard_data


if __name__ == "__main__":
    run_crispdm_pipeline()
