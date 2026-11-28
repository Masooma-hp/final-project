#Project Plan: Smart German Learning Assistant (Exam Readiness & Weakness Predictor)

* **Project Question:** Which German language topics should a learner focus on right now, and are they ready to pass their target level exam (e.g., B1)?
* **Team:** Somayeh Ahmadpour (Individual Project)
* **Dataset / Source 1:** Duolingo Spaced Repetition / SLAM German Dataset (`https://github.com/duolingo/halflife-regression` | `https://dataverse.harvard.edu/`)
* **Dataset / Source 2:** Public CEFR German Wordlists & Grammar Exercises (`Goethe-Institut A1–B1 wordlists` + anonymized learner quiz logs)
* **Project Type:** Binary Classification (Primary) + Recommendation / Chatbot Agent (Optional Extra)

---

1. Goal & Why
Many German language learners—especially newcomers and refugees preparing for official exams such as **DTZ** or **Goethe B1**—study without clear prioritization, often spending time on familiar material while missing high-risk grammar topics (e.g., *Artikel*, *Kasus*, *Perfekt*, *Nebensätze*).

* **Goal:** Build a machine learning model that uses a learner's past exercise performance and study habits to predict whether they will answer a specific topic correctly or pass a target proficiency check (`Ready` vs. `Needs Practice`).
* **Who it helps:** German learners (levels A1–B1) with limited study time who need a clear, data-driven study priority instead of repeating lessons they already know. Example output: *"Accusative/Dative prepositions: high risk of error (focus here). Past tense (Perfekt): ready."*
* **Extra (if time allows):** Build a simple chatbot agent that uses the trained model to answer questions such as: *"I have 20 minutes today and struggle with articles. What should I practice?"*

---

 2. Data
All data is free, public, and contains **no personally identifiable information (PII)**.

* **Primary Training Data (Learner Interaction Logs):** Historical German exercise records from open educational datasets (Duolingo Spaced Repetition / SLAM German subset), including:
  * `history_seen`: Number of times a word or grammar rule was practiced.
  * `history_correct`: Number of times answered correctly.
  * `delta_time`: Time elapsed since the last practice session.
  * `lexeme_tag`: Part of speech / grammar category (noun, verb, preposition, article).
  * `difficulty_level`: CEFR word/topic level (`A1`, `A2`, `B1`).
* **Dataset Size:** Filtered strictly for German (`de`) learner records, sampling approximately **20,000–50,000 exercise interactions** across core A1–B1 categories to keep training fast and reproducible.
* **Target (what the model predicts):** `mastered / correct_recall` = **Yes (1)** or **No (0)**. A topic or item counts as mastered (`1`) when the learner's recall accuracy on the next attempt is at least **80%** (or answered correctly after a delay of >24 hours). Class balance will be inspected first and any threshold adjustments will be documented.
* **Expected Data Problems & Mitigations:**
  * **Class imbalance:** Learners answer basic vocabulary correctly much more often than complex grammar rules.
  * **Cold-start users:** New learners have very few historical attempts. Users with fewer than 5 recorded interactions will be filtered out and dropped row counts will be logged.
  * **Privacy:** No real user names, emails, or personal demographic records are stored.

---

3. Success Criteria
* **Baseline:** A simple rule-based heuristic predicting `Mastered = Yes` if the learner's historical accuracy on that topic is $\ge 75\%$ and they practiced it within the last 3 days.
* **Metric:** **F1-score** (focusing on identifying the `Needs Practice / At-Risk` class, alongside macro-F1), because missing a weak topic hurts the learner more than reviewing an easy one. **Precision**, **Recall**, and **ROC-AUC** will also be reported.
* **Testing Approach:** Data is split by user and chronological interaction rather than purely randomly, ensuring the model is evaluated on unseen learners and future sessions:
  * **Train:** 70% of users (earlier interactions)
  * **Validation / Tune:** 15% of users
  * **Final Test:** 15% of unseen users
* **Success Criteria:** The model is considered successful if its F1-score beats the rule-based baseline by at least **0.05** on the final test set. If it does not meet this target, feature limitations (e.g., lack of explicit grammar error types) will be analyzed in the reflection.

---

 4. How the App Will Be Used (Extra, if time allows)
First, the machine learning model learns from historical learner data (Sections 2 and 3). Afterward, a lightweight app/chatbot uses the trained model for a learner's current session through five sequential steps:
1.Input / Mini-Quiz: Collect the learner's target level (A1/A2/B1) and results from a quick 5-question diagnostic or recent practice log P The chatbot responds in plain language, e.g., *"You are solid on basic verbs, but Dative prepositions neepractice before your B1 exam. Here are 3 quick exercises."*

---

 5. Scope
In Scope:German language levels A1–B1 (core vocabulary & grammar categories); one clear binary prediction task (`Mastered / Ready`: Yes or No); a rule-based baseline and at least 3 ML experiments tracked in MLflow; a clean GitHub repository (`README.md`) and a 10-minute final presentation.
Out of Scope Speech recognition or pronunciation scoring, full mobile app deployment, or real-time multi-user database accounts. The interactive chatbot interface will only be built if time allows.

---

 6. Timeline & Milestones

| Milestone | What is committed in the repo | How we can check it | Owner |
| :--- | :--- | :--- | :--- |
| 1. Plan | Write the project plan and open it as a Pull Request | PR reviewed & merged in GitHub | Masooma |
| 2. Data & Baseline | Download German dataset, clean features, create labels, compute baseline | Notebook/script + baseline metrics logged | Masooma |
| 3. Experiments| Train at least 3 models and compare them with the baseline in MLflow | MLflow runs & comparison table | Masooma |
| 4. Reflect | Write down what worked, what failed, feature importance (SHAP), and why | `reflection.md` in repo | Masooma |
| 5. Final Presentation | Slides in repo + live demo / presentation in class | `slides.pdf` & 10-min presentation |Masooma |

Planned Experiments:
1. Logistic Regression:Simple, interpretable linear baseline model.
2. Random Forest:Captures non-linear interactions between time delay (`delta_time`) and historical error rate.
3. Gradient Boosting (XGBoost / LightGBM): High-performing tabular classifier suited for structured learning logs.

---

 7. Risks & Fallback

| Risk | Fallback Strategy |
| :--- | :--- |
| Public Duolingo dataset is too large or slow to preprocess | Filter strictly to the first 20,000 German rows and 4 core grammar tags. |
| Strong class imbalance skews predictions | Use `class_weight='balanced'` or tune the classification probability threshold. |
| ML model does not beat the rule-based baseline | Report honestly and analyze why (e.g., simple historical accuracy already captures most signal). |
| No time left to build the chatbot UI | Skip the chatbot; deliver a clean CLI/Streamlit demo or Jupyter notebook showing predictions. |

> **Minimum Viable Result:** Cleaned German learning dataset, rule-based baseline, and 3 ML models compared honestly with evaluation metrics and error analysis.
