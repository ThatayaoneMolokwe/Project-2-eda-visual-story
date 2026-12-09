# Student Mental Health & Academic Performance Exploratory Data Analysis (EDA)

An exploratory data analysis project examining the relationship between self-reported mental health indicators (depression, anxiety, and panic attacks), academic performance (CGPA), study stage, demographics, and specialist help-seeking behavior among university students.

---

## 📋 Overview & Problem Statement

University students face overlapping academic, financial, and life-transition pressures that can undermine emotional well-being while remaining hidden behind outward academic standing. This analysis investigates whether academic struggle and psychological distress move together or operate as distinct dimensions of student life.

### Target Audience
* **University student wellness and counseling teams**[cite: 1]
* **Academic advisors and faculty**[cite: 1]
* **Data science project reviewers and peers**[cite: 1]

---

## 📊 Dataset Information

* **Dataset:** *A Statistical Research on the Effects of Mental Health on Student's CGPA*[cite: 1]
* **Source:** [Kaggle - Student Mental Health](https://www.kaggle.com/datasets/shariful07/student-mental-health)[cite: 1]
* **Collection Context:** Survey collected via Google Forms from students at the International Islamic University Malaysia (IIUM)[cite: 1].
* **Dimensions:** 101 rows × 11 raw columns[cite: 1]
* **License:** CC0: Public Domain[cite: 1]

### Key Raw Variables
* **Demographics:** `Choose your gender`, `Age`, `Marital status`[cite: 1]
* **Academic Profile:** `What is your course?`, `Your current year of Study`, `What is your CGPA?`[cite: 1]
* **Mental Health & Support:** `Do you have Depression?`, `Do you have Anxiety?`, `Do you have Panic attack?`, `Did you seek any specialist for a treatment?`[cite: 1]
* **Metadata:** `Timestamp`[cite: 1]

---

## 🛠️ Data Cleaning & Feature Engineering Pipeline

The notebook includes an automated data ingestion and preprocessing pipeline (`pandas`, `numpy`) with fallback mirror support[cite: 1]:

1. **String & Whitespace Standardization:** Stripped leading/trailing spaces across categorical columns (e.g., `'3.50 - 4.00 '`)[cite: 1].
2. **Date/Time & Numeric Parsing:** Converted `Timestamp` to datetime (`timestamp_dt`) and coerced `Age` to numeric, imputing the single missing age value with the dataset median while tracking imputation via `age_imputed_flag`[cite: 1].
3. **Categorical Normalization:**
   * Standardized study years (`year_clean`) into an ordered categorical scale (`Year 1` to `Year 4`)[cite: 1].
   * Ordered CGPA bands (`cgpa_clean`) and mapped interval midpoints (`cgpa_midpoint`) for numeric proxy analysis[cite: 1].
   * Consolidated spelling variants and abbreviations in course names (`course_clean`, e.g., `engin`/`koe` → `Engineering`, `mathemathics` → `Mathematics`) and grouped low-frequency majors (`course_grouped`)[cite: 1].
4. **Derived Indicators:**
   * Encoded binary flags (`depression_flag`, `anxiety_flag`, `panic_flag`, `specialist_flag`, `married_flag`)[cite: 1].
   * Created cumulative burden metrics: `symptom_count` (0–3) and `any_symptom_flag` (0/1)[cite: 1].
   * Binned ages into `age_band` (`18-19`, `20-21`, `22+`)[cite: 1].

---

## 🔍 Analytical Scope & Key Questions

The notebook conducts structured aggregations and generates **10 publication-style visualizations** (`matplotlib`, `seaborn`) addressing:

* **Prevalence & Co-Occurrence (Figures 1–3):** Overall rates of depression, anxiety, and panic attacks alongside conditional co-occurrence heatmaps and cumulative symptom counts (0–3)[cite: 1].
* **Academic Standing vs. Distress (Figures 4–5):** Whether high-CGPA students (`3.50 - 4.00`) still report meaningful rates of anxiety or panic attacks, and how CGPA midpoints vary across symptom burden levels[cite: 1].
* **Academic Stage & Course Differences (Figures 6–7):** Symptom trajectories across `Year 1` through `Year 4` and prevalence comparisons across major academic programs[cite: 1].
* **Demographic Context (Figures 8–9):** Symptom prevalence and help-seeking behavior segmented by gender, age distribution, and marital status[cite: 1].
* **Help-Seeking Treatment Gap (Figure 10):** Cross-tabulation of symptom burden against specialist treatment rates, plus a survey submission timeline sanity check[cite: 1].

---

## 🚀 Getting Started

### Prerequisites
Ensure you have Python 3.8+ installed along with the required data science libraries[cite: 1]:

```bash
pip install pandas numpy matplotlib seaborn
