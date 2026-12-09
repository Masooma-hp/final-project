# Intelligent German Exam Readiness Assistant (A1 - B1)

## Overview
This machine learning project predicts German language learners' exam readiness (levels A1 to B1, such as Goethe-Zertifikat or telc) and provides personalized study topic recommendations based on individual performance metrics.

## Objectives
1. **Exam Readiness Classification:** Predict whether a learner is ready to pass the official exam (`is_ready`: 1 = Ready, 0 = Needs More Practice).
2. **Exam Score Estimation:** Predict the continuous exam score on a scale from `0` to `100` (`exam_score`).
3. **Personalized Topic Recommendation:** Identify the weakest skill or study habit for each learner using feature importance and benchmark gap analysis to prioritize their next study session.

## Dataset & Features
The synthetic dataset (`german_learners_data.csv`) contains **2,500 simulated learner records** with the following features:
- `user_level`: Current CEFR level (`1` = A1, `2` = A2, `3` = B1)
- `grammar_accuracy`: Accuracy percentage on grammar exercises (e.g., *Kasus*, *Nebensätze*)
- `vocab_retention`: Vocabulary retention rate in spaced repetition reviews (*Wortschatz*)
- `reading_score`: Average reading comprehension score (*Lesen*)
- `listening_score`: Average listening comprehension score (*Hören*)
- `avg_response_time`: Average response time per question (in seconds)
- `study_streak`: Number of consecutive daily study days
- `weekly_hours`: Total study hours per week

## Methodology & Models
- **Baseline Model:** Standardized `LogisticRegression` pipeline for binary exam readiness prediction.
- **Core Classification Model:** `GradientBoostingClassifier` for predicting passing probability.
- **Core Regression Model:** `GradientBoostingRegressor` for estimating exact exam scores.
- **Explainability & Recommendation:** Importance-weighted skill gap analysis to recommend the highest-impact study topic for each individual learner.

## Repository Structure
```text
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── german_ml_project.py         # Standalone Python script
├── german_ml_project.ipynb      # Executed Jupyter Notebook with outputs
└── german_learners_data.csv     # Generated dataset (2,500 records)
```

## How to Run
1. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Python script or open the Jupyter Notebook:
   ```bash
   python german_ml_project.py
   ```
