# -*- coding: utf-8 -*-
import os
import json
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "completion_predictor.pkl")

TRAINING_DATA = [
    {"task": "Submit Q3 financial report", "owner": "Sarah", "deadline": "Friday", "sentiment": "Positive", "completed": 1},
    {"task": "Review marketing budget", "owner": "John", "deadline": "Wednesday", "sentiment": "Positive", "completed": 1},
    {"task": "Send agenda to client", "owner": "Mike", "deadline": "Today", "sentiment": "Positive", "completed": 1},
    {"task": "Schedule team meeting", "owner": "Lisa", "deadline": "Monday", "sentiment": "Neutral", "completed": 1},
    {"task": "Update project timeline", "owner": "David", "deadline": "Thursday", "sentiment": "Positive", "completed": 1},
    {"task": "Prepare slides for presentation", "owner": "Emma", "deadline": "Tuesday", "sentiment": "Positive", "completed": 1},
    {"task": "Send follow-up email", "owner": "John", "deadline": "Today", "sentiment": "Neutral", "completed": 1},
    {"task": "Review contract terms", "owner": "Legal team", "deadline": "Next week", "sentiment": "Neutral", "completed": 1},
    {"task": "Fix bug in payment module", "owner": "Dev team", "deadline": "Friday", "sentiment": "Negative", "completed": 1},
    {"task": "Compile customer feedback", "owner": "Sarah", "deadline": "Wednesday", "sentiment": "Positive", "completed": 1},
    {"task": "Investigate performance issue", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Negative", "completed": 0},
    {"task": "Look into the problem sometime", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Negative", "completed": 0},
    {"task": "Think about new product ideas", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Neutral", "completed": 0},
    {"task": "Maybe update the documentation", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Negative", "completed": 0},
    {"task": "Consider revising the strategy", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Negative", "completed": 0},
    {"task": "Explore options for cost cutting", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Negative", "completed": 0},
    {"task": "Try to fix the UI issues", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Negative", "completed": 0},
    {"task": "Possibly reorganise the team", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Negative", "completed": 0},
    {"task": "Look at competitor analysis", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Neutral", "completed": 0},
    {"task": "Discuss pricing model changes", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Neutral", "completed": 0},
    {"task": "Finalise hiring plan", "owner": "HR", "deadline": "End of month", "sentiment": "Positive", "completed": 1},
    {"task": "Deploy new feature to production", "owner": "Dev team", "deadline": "Monday", "sentiment": "Positive", "completed": 1},
    {"task": "Conduct user interviews", "owner": "Research team", "deadline": "Next week", "sentiment": "Positive", "completed": 1},
    {"task": "Prepare board presentation", "owner": "CEO", "deadline": "Thursday", "sentiment": "Positive", "completed": 1},
    {"task": "Archive old project files", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Neutral", "completed": 0},
    {"task": "Reorganise shared drive", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Neutral", "completed": 0},
    {"task": "Update team contact list", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Neutral", "completed": 0},
    {"task": "Research new tools", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Neutral", "completed": 0},
    {"task": "Review onboarding process", "owner": "HR", "deadline": "Next month", "sentiment": "Neutral", "completed": 0},
    {"task": "Write test cases for API", "owner": "QA team", "deadline": "Friday", "sentiment": "Positive", "completed": 1},
]


def extract_features(task, owner, deadline, sentiment):
    """
    Engineers features from action item fields.
    Returns a feature dict explaining each signal.
    """
    has_owner = 0 if owner.lower() in ["unknown", "not specified", ""] else 1
    has_deadline = 0 if deadline.lower() in ["not specified", "not mentioned", ""] else 1

    urgent_words = ["today", "asap", "immediately", "now", "urgent"]
    specific_words = ["monday", "tuesday", "wednesday", "thursday", "friday",
                      "saturday", "sunday", "january", "february", "march",
                      "april", "may", "june", "july", "august", "september",
                      "october", "november", "december"]
    vague_words = ["sometime", "maybe", "possibly", "consider", "think about",
                   "look into", "explore", "try to", "might", "could"]

    deadline_lower = deadline.lower()
    task_lower = task.lower()

    is_urgent = 1 if any(w in deadline_lower for w in urgent_words) else 0
    is_specific_deadline = 1 if any(w in deadline_lower for w in specific_words) else 0
    is_vague_task = 1 if any(w in task_lower for w in vague_words) else 0

    sentiment_score = 1 if sentiment == "Positive" else -1 if sentiment == "Negative" else 0

    task_length = len(task.split())
    task_has_verb = 1 if any(task_lower.startswith(v) for v in
                              ["submit", "send", "prepare", "review", "update",
                               "schedule", "fix", "write", "compile", "deploy",
                               "finalise", "conduct", "complete"]) else 0

    return {
        "has_owner": has_owner,
        "has_deadline": has_deadline,
        "is_urgent": is_urgent,
        "is_specific_deadline": is_specific_deadline,
        "is_vague_task": is_vague_task,
        "sentiment_score": sentiment_score,
        "task_length": task_length,
        "task_has_verb": task_has_verb,
    }


def features_to_vector(features):
    return np.array([
        features["has_owner"],
        features["has_deadline"],
        features["is_urgent"],
        features["is_specific_deadline"],
        features["is_vague_task"],
        features["sentiment_score"],
        features["task_length"],
        features["task_has_verb"],
    ]).reshape(1, -1)


def train_model():
    """
    Trains logistic regression on engineered features + TF-IDF of task text.
    Saves model to disk.
    """
    print("Training action item completion predictor...")

    X_struct = []
    X_text   = []
    y        = []

    for item in TRAINING_DATA:
        features = extract_features(
            item["task"], item["owner"],
            item["deadline"], item["sentiment"]
        )
        X_struct.append(list(features_to_vector(features)[0]))
        X_text.append(item["task"])
        y.append(item["completed"])

    X_struct = np.array(X_struct)
    y        = np.array(y)

    tfidf = TfidfVectorizer(max_features=50, ngram_range=(1, 2))
    X_tfidf = tfidf.fit_transform(X_text).toarray()

    X_combined = np.hstack([X_struct, X_tfidf])

    model = LogisticRegression(random_state=42, max_iter=1000, C=1.0)

    scores = cross_val_score(model, X_combined, y, cv=5, scoring="f1")
    print(f"Cross-validation F1: {scores.mean():.2f} (+/- {scores.std():.2f})")

    model.fit(X_combined, y)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "tfidf": tfidf}, f)

    print(f"Model saved to {MODEL_PATH}")
    print(f"Training accuracy: {model.score(X_combined, y):.2f}")

    feature_names = [
        "has_owner", "has_deadline", "is_urgent", "is_specific_deadline",
        "is_vague_task", "sentiment_score", "task_length", "task_has_verb"
    ]
    coefficients = model.coef_[0][:8]
    print("\nTop feature importances:")
    for name, coef in sorted(zip(feature_names, coefficients),
                              key=lambda x: abs(x[1]), reverse=True)[:5]:
        print(f"  {name}: {coef:+.3f}")

    return model, tfidf


def load_model():
    if not os.path.exists(MODEL_PATH):
        return train_model()
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    return data["model"], data["tfidf"]


def predict(task, owner, deadline, sentiment):
    """
    Predicts completion probability for a single action item.
    Returns probability, label, and feature explanation.
    """
    model, tfidf = load_model()

    features = extract_features(task, owner, deadline, sentiment)
    X_struct = features_to_vector(features)
    X_tfidf  = tfidf.transform([task]).toarray()
    X        = np.hstack([X_struct, X_tfidf])

    prob  = model.predict_proba(X)[0][1]
    label = "Likely to complete" if prob >= 0.5 else "At risk"

    signals = []
    if not features["has_owner"]:
        signals.append("No owner assigned")
    if not features["has_deadline"]:
        signals.append("No deadline set")
    if features["is_vague_task"]:
        signals.append("Vague task language")
    if features["sentiment_score"] < 0:
        signals.append("Negative meeting sentiment")
    if features["is_urgent"]:
        signals.append("Urgent deadline")
    if features["task_has_verb"]:
        signals.append("Clear action verb")

    return {
        "probability": round(float(prob), 3),
        "label": label,
        "signals": signals,
        "features": features
    }


if __name__ == "__main__":
    model, tfidf = train_model()

    print("\n--- Predictions on test items ---")
    test_items = [
        {"task": "Submit the Q3 report", "owner": "Sarah", "deadline": "Friday", "sentiment": "Positive"},
        {"task": "Look into the issue sometime", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Negative"},
        {"task": "Schedule client call", "owner": "John", "deadline": "Monday", "sentiment": "Neutral"},
        {"task": "Maybe reorganise the team", "owner": "Unknown", "deadline": "Not specified", "sentiment": "Negative"},
        {"task": "Deploy hotfix to production", "owner": "Dev team", "deadline": "Today", "sentiment": "Positive"},
    ]

    for item in test_items:
        result = predict(**item)
        print(f"\nTask: {item['task']}")
        print(f"  Prediction : {result['label']} ({result['probability']:.0%})")
        print(f"  Signals    : {', '.join(result['signals']) if result['signals'] else 'None'}")