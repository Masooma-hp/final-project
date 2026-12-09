# ==============================================================================
# Machine Learning Project: Intelligent German Exam Readiness Assistant (A1 - B1)
# Install required libraries before running:
# pip install -r requirements.txt
# ==============================================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import classification_report, roc_auc_score, mean_absolute_error

# ------------------------------------------------------------------------------
# 1. Synthetic Data Generation
# ------------------------------------------------------------------------------
np.random.seed(42)
n_samples = 2500

data = pd.DataFrame({
    'user_level': np.random.choice([1, 2, 3], size=n_samples, p=[0.3, 0.4, 0.3]),  # 1: A1, 2: A2, 3: B1
    'grammar_accuracy': np.clip(np.random.normal(68, 15, n_samples), 20, 100),
    'vocab_retention': np.clip(np.random.normal(72, 14, n_samples), 25, 100),
    'reading_score': np.clip(np.random.normal(70, 16, n_samples), 20, 100),
    'listening_score': np.clip(np.random.normal(65, 18, n_samples), 15, 100),
    'avg_response_time': np.clip(np.random.normal(18, 5, n_samples), 5, 45),       # seconds per question
    'study_streak': np.random.poisson(14, n_samples),                              # consecutive study days
    'weekly_hours': np.clip(np.random.normal(6, 2.5, n_samples), 1, 20)
})

# Compute realistic exam score with random Gaussian noise
noise = np.random.normal(0, 3.5, n_samples)
exam_score = (
    0.30 * data['grammar_accuracy'] +
    0.25 * data['vocab_retention'] +
    0.20 * data['reading_score'] +
    0.20 * data['listening_score'] -
    0.35 * data['avg_response_time'] +
    0.25 * np.minimum(data['study_streak'], 30) +
    0.40 * data['weekly_hours'] +
    noise
)

data['exam_score'] = np.clip(exam_score, 0, 100).round(2)
# Passing threshold in standard German exams (e.g., Goethe/telc) is 60 out of 100
data['is_ready'] = (data['exam_score'] >= 60).astype(int)

# Save generated dataset to CSV
data.to_csv('german_learners_data.csv', index=False)
print(f"[1] Dataset successfully generated. Total samples: {len(data)}")
print(data.head(3), "\n")

# ------------------------------------------------------------------------------
# 2. Data Preparation & Model Training / Evaluation
# ------------------------------------------------------------------------------
features = [
    'user_level', 'grammar_accuracy', 'vocab_retention',
    'reading_score', 'listening_score', 'avg_response_time',
    'study_streak', 'weekly_hours'
]

X = data[features]
y_class = data['is_ready']
y_reg = data['exam_score']

X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
    X, y_class, y_reg, test_size=0.2, random_state=42
)

# A) Baseline Model: Logistic Regression
baseline_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression())
])
baseline_pipe.fit(X_train, yc_train)
base_auc = roc_auc_score(yc_test, baseline_pipe.predict_proba(X_test)[:, 1])
print(f"[2] Baseline Model ROC-AUC (Logistic Regression): {base_auc:.4f}")

# B) Core Classification Model: Gradient Boosting Classifier
gb_clf = GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42)
gb_clf.fit(X_train, yc_train)
yc_pred_gb = gb_clf.predict(X_test)
gb_auc = roc_auc_score(yc_test, gb_clf.predict_proba(X_test)[:, 1])

print("\n--- Classification Report (Gradient Boosting Classifier) ---")
print(classification_report(yc_test, yc_pred_gb))
print(f"Gradient Boosting ROC-AUC Score: {gb_auc:.4f}")

# C) Core Score Prediction Model: Gradient Boosting Regressor
gb_reg = GradientBoostingRegressor(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42)
gb_reg.fit(X_train, yr_train)
yr_pred = gb_reg.predict(X_test)
mae_score = mean_absolute_error(yr_test, yr_pred)
print(f"\n[3] Score Prediction Mean Absolute Error (MAE): {mae_score:.2f} points")

# ------------------------------------------------------------------------------
# 3. Personalized Weakness Detection & Topic Recommendation
# ------------------------------------------------------------------------------
feature_importances = dict(zip(features, gb_reg.feature_importances_))
train_means = X_train.mean()

def analyze_student(student_row):
    """Analyze a learner's profile and recommend the highest-priority study topic."""
    pred_score = gb_reg.predict(student_row)[0]
    readiness_prob = gb_clf.predict_proba(student_row)[0][1] * 100
    
    # Compute importance-weighted performance gap relative to cohort average
    contributions = {}
    for feat in features:
        if feat == 'user_level':
            continue
        diff = student_row[feat].values[0] - train_means[feat]
        if feat == 'avg_response_time':
            diff = -diff
        contributions[feat] = diff * feature_importances[feat]
        
    weakest_feature = min(contributions, key=contributions.get)
    
    topic_names = {
        'grammar_accuracy': 'German Grammar & Sentence Structure (Kasus & Nebensätze)',
        'vocab_retention': 'Spaced Repetition Vocabulary Review (Wortschatz)',
        'reading_score': 'German Reading Comprehension Practice (Lesen)',
        'listening_score': 'German Listening Comprehension Practice (Hören)',
        'avg_response_time': 'Timed Practice Quizzes to Improve Response Speed',
        'study_streak': 'Building a Consistent Daily Study Habit',
        'weekly_hours': 'Increasing Total Weekly Study Hours'
    }
    
    status = "Ready for Exam [PASS]" if readiness_prob >= 60 else "Needs More Practice [NOT READY]"
    
    print("\n--- Intelligent Assistant Output for Sample Learner ---")
    print(f"• Predicted Exam Score: {pred_score:.1f} / 100")
    print(f"• Passing Probability:  {readiness_prob:.1f}%")
    print(f"• Readiness Status:     {status}")
    print(f"• Top Study Priority:   {topic_names.get(weakest_feature, weakest_feature)}")

# Run recommendation analysis on the first test learner
sample_student = X_test.iloc[[0]]
analyze_student(sample_student)
