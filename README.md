# Student Study-Load & Burnout Check-In Dashboard
### Samsung Solve for Tomorrow Capstone Project | Health & Education Theme (45-Student Cohort)
**Methodology:** CRISP-DM (Cross-Industry Standard Process for Data Mining)  
**Cohort Coverage:** 45 Undergraduate Engineering Students (`students.csv`), 180 Days Each = **8,100 Daily Telemetry Records** (`student_study_wellness_data.csv`)  
**Featured Case Study:** Aarav Sharma (`STU001`), 3rd Year B.Tech Computer Science & Engineering  
**Tracking Window:** Fall Semester 2026 (June 1 – November 27, 2026)

---

## 1. Executive Summary & Problem Context
Undergraduate STEM curricula impose intense cognitive workloads, rapid deadline cycles, and elevated performance pressure. Across a cohort of students, responses to exam crunches vary sharply: some students maintain balanced sleep and steady cognitive focus, while others fall into compensatory, self-destructive habits—slashing sleep below 5 hours, consuming excess caffeine, and succumbing to late-night "revenge bedtime procrastination" on smartphones.

Traditional educational monitoring systems only observe academic decline **retrospectively** (e.g., poor midterm exam scores or missed assignment deadlines). By that point, the student is already experiencing acute burnout.

The **Student Study-Load & Burnout Check-In Dashboard** shifts student wellness from **reactive remediation** to **preventive, data-driven self-regulation**. By combining student metadata (`students.csv`), daily behavioral telemetry (`student_study_wellness_data.csv`), and group-validated machine learning, the system triages an entire 45-student cohort, identifies at-risk individuals early, and delivers personalized, non-medical lifestyle realignments.

---

## 2. Alignment with Samsung Solve for Tomorrow (Health & Education)

| Dimension | Challenge Addressed | STEM / AI Solution |
| :--- | :--- | :--- |
| **Education** | Academic fatigue, "zombie studying" (long hours with low retention), exam anxiety. | Empirically quantifies the *Study Efficiency Ratio* (`focus_score / total_academic_hours`) across 45 students to demonstrate diminishing returns from marathon cramming. |
| **Health & Well-being** | Acute sleep deprivation, circadian disruption, cortisol-driven burnout. | Benchmarks daily habits against clinical consensus (AASM, NSF, WHO) to detect cumulative sleep debt across departments and living arrangements (`Hostel`, `Day Scholar`, `PG / Off-Campus`). |
| **Youth Agency & Triage** | Identifying who needs support before grades drop. | Combines a **Cohort Burnout Triage Roster** with an interactive **What-If Check-In Simulator** so any student can simulate how sleep recovery and study pacing restore equilibrium. |

---

## 3. CRISP-DM Workflow Implementation

```mermaid
flowchart LR
    A[1. Business<br/>Understanding] --> B[2. Data<br/>Understanding]
    B --> C[3. Data<br/>Preparation]
    C --> D[4. Modeling]
    D --> E[5. Evaluation]
    E --> F[6. Deployment &<br/>Cohort Triage]
```

### Phase 1: Business Understanding
- **Objective:** Build an interpretable, non-invasive early-warning and cohort triage system that detects emergent burnout and provides tailored coaching nudges.
- **Success Criteria:** >90% classification accuracy on completely unseen students (`GroupShuffleSplit` by `student_id`), zero student data leakage, and 100% offline browser accessibility.

### Phase 2: Data Understanding
- **Student Metadata Roster (`students.csv`):** 45 students (`STU001`–`STU045`) across 6 departments (`Computer Science`, `Electronics & Comm.`, `Data Science & AI`, `Mechanical Eng.`, `Civil Eng.`, `Biotechnology`), 4 academic years, 3 living arrangements, and 5 behavioral archetypes (`Steady Moderate`: 11, `Balanced Achiever`: 10, `Exam-Sensitive`: 9, `High-Burnout Crunch`: 8, `Night-Owl Procrastinator`: 7).
- **Daily Telemetry (`student_study_wellness_data.csv`):** 8,100 daily rows (45 students × 180 days) with 13 columns: `student_id`, `date`, `day_of_week`, `study_hours`, `lecture_hours`, `assignment_load_score`, `sleep_hours`, `screen_time_non_study_hours`, `caffeine_cups`, `physical_activity_mins`, `self_reported_stress`, `focus_score`, and `exam_week`.

### Phase 3: Data Preparation & Feature Engineering
Engineered across all 8,100 records (exported to `student_study_wellness_enriched.csv`):
1. **Total Academic Hours:** `study_hours + lecture_hours`
2. **Sleep Deficit Hours:** `max(0, 7.5 - sleep_hours)`
3. **Study Efficiency Ratio:** `focus_score / max(1.0, total_academic_hours)`
4. **Composite Burnout Risk Score (0–100):** Weighted index of self-reported stress (30%), sleep deficit (30%), academic load (25%), and non-study screen time (15%), minus physical activity recovery buffer.
5. **Burnout Categories:** `Low` (<40.0, 6,859 rows), `Moderate` (40.0–69.9, 1,129 rows), `High` (≥70.0, 112 rows).

### Phase 4: Modeling (Group-Aware Student Split)
- **Validation Strategy:** `GroupShuffleSplit` grouped by `student_id` (80% training = 36 students / 6,480 rows; 20% unseen test = 9 students / 1,620 rows) to prove generalization to new students.
- **Models Trained:**
  - **Random Forest Classifier** (120 trees, max depth 8)
  - **Multinomial Logistic Regression** (`StandardScaler` pipeline)

### Phase 5: Evaluation (On 9 Held-Out Unseen Students, n=1,620 Days)
- **Random Forest:** Accuracy **97.0%**, Macro F1-Score **0.935**
- **Logistic Regression:** Accuracy **99.8%**, Macro F1-Score **0.989**
- **Top Random Forest Feature Importances:**
  1. `sleep_deficit_hours` (20.8%)
  2. `self_reported_stress` (19.0%)
  3. `sleep_hours` (17.6%)
  4. `study_efficiency_ratio` (7.1%)
  5. `assignment_load_score` (6.5%)
  6. `total_academic_hours` (6.4%)

### Phase 6: Deployment & 7-Day Cohort Window Analysis
- **7-Day Cohort Triage Distribution (45 Students):**
  - **High Risk (≥70):** **12 students** (including `STU001` Aarav Sharma at **77.1/100** 7-day avg, latest day **84.9/100**)
  - **Moderate Risk (40–69.9):** **22 students**
  - **Low Risk (<40):** **11 students**
- **Cohort 7-Day Crunch vs. Baseline (173d):**
  - Cohort Avg Sleep dropped from **7.11h** to **6.08h** (High-Risk subgroup: **5.1h**)
  - Cohort Avg Academic Load rose from **6.44h** to **8.88h**
  - Cohort Avg Study Efficiency dropped from **1.26** to **0.76**
  - Cohort Avg Burnout Score more than doubled from **25.9** to **55.3**

---

## 4. Project Repository Structure

```
student_burnout_dashboard/
├── assets/
│   ├── weekly_study_vs_sleep.png          # 14-day load vs sleep: STU001 vs. 45-student cohort
│   ├── burnout_trend_and_drivers.png      # 180-day cohort IQR trajectory & RF feature drivers
│   └── subject_or_activity_breakdown.png  # 24-hour time allocation: cohort vs. high-risk group
├── students.csv                           # 45-student metadata roster (dept, year, GPA, archetype)
├── student_study_wellness_data.csv        # Raw 8,100-row longitudinal telemetry dataset
├── student_study_wellness_enriched.csv    # Enriched 8,100-row dataset with engineered features
├── generate_dataset.py                    # Generates students.csv and 8,100 daily records
├── run_pipeline.py                        # Executes CRISP-DM modeling, charts, JSON & HTML embed
├── make_notebook.py                       # Generates analysis_and_model.ipynb
├── analysis_and_model.ipynb               # Interactive CRISP-DM Jupyter Notebook
├── summary_metrics.json                   # Exported cohort, student, and ML evaluation JSON
├── healthy_student_benchmarks.txt         # Evidence-based wellness benchmarks (AASM/NSF/WHO)
├── coaching_recommendations.txt           # Cohort summary & personalized nudges
├── student_burnout_dashboard.html         # Standalone offline multi-student dashboard
└── README.md                              # Project documentation & presentation walkthrough
```

---

## 5. Quickstart & Setup Instructions

### Prerequisites
- Python 3.9+ with `pandas`, `numpy`, `scikit-learn`, and `matplotlib`:
  ```bash
  pip install pandas numpy scikit-learn matplotlib
  ```

### Step 1: Regenerate Data & Run CRISP-DM Pipeline
```bash
python generate_dataset.py
python run_pipeline.py
python make_notebook.py
```

### Step 2: Launch the Multi-Student Interactive Dashboard
No server required—open `student_burnout_dashboard.html` directly in any browser:
```powershell
Start-Process student_burnout_dashboard.html
```
Use the **Inspect Student** dropdown or click any row in the **Cohort Burnout Triage Roster (All 45 Students)** to explore individual students, adjust their What-If simulator sliders, and view tailored coaching nudges.

---

## 6. Two-Minute Live Demo Pitch & Walkthrough (Presentation Day)

### [0:00 – 0:30] Hook & Cohort Problem
> *"Good morning, judges. Across Indian engineering campuses, burnout hits silently during exam sprints. Today we present the **Student Study-Load & Burnout Check-In Dashboard**, tracking **45 students across 8,100 daily logs** under Samsung Solve for Tomorrow's Health & Education theme."*

### [0:30 – 1:00] Cohort Triage & The "Zombie Study" Paradox
*(Show the Cohort Triage Roster and filter by High Risk)*
> *"Our CRISP-DM pipeline flags **12 High-Risk** and **22 Moderate-Risk** students this week. Looking at our case study **Aarav Sharma (STU001)**, his academic load jumped to ~10h/day while sleep fell to 5.0h. Because of sleep debt, his **Study Efficiency Ratio** collapsed by more than half—proof of 'Zombie Studying', where extra desk hours produce lower retention."*

### [1:00 – 1:30] Interactive What-If Simulator
*(Adjust sleep and study sliders in the What-If Simulator)*
> *"By shifting Aarav's sliders from 5.0h sleep / 7.2h self-study to 7.5h sleep / 5.2h focused study, his predicted burnout score drops straight from High Risk into the Healthy Green Zone—showing students empirically that sleep protects exam performance."*

### [1:30 – 2:00] Group-Validated AI & Actionable Impact
*(Show the Model Footer and Personalized Coaching Plan)*
> *"Validated strictly on unseen students via `GroupShuffleSplit`, our models achieve **97.0% accuracy** (Random Forest) and **99.8% accuracy** (Logistic Regression), powering 4 tailored non-medical recovery nudges for every single student in the cohort. Thank you!"*
