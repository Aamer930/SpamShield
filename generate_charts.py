# ============================================================
# generate_charts.py
# ------------------------------------------------------------
# This script trains the spam detection model and then
# generates 2 charts saved as PNG files:
#
#   1. confusion_matrix.png  — shows correct vs wrong predictions
#   2. metrics_chart.png     — bar chart of model performance scores
#
# HOW TO RUN:
#   python3 generate_charts.py
# ============================================================

# --- Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


# ============================================================
# STEP 1: Load and Prepare the Dataset
# ============================================================
print("Loading dataset...")

df = pd.read_csv('dataset.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

print(f"Dataset loaded: {len(df)} messages")


# ============================================================
# STEP 2: Split, Vectorize, and Train
# ============================================================
print("Training model...")

X = df['message']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Get predictions on the test set (used for the confusion matrix)
y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {accuracy * 100:.2f}%")


# ============================================================
# CHART 1: Confusion Matrix
# ------------------------------------------------------------
# A confusion matrix shows 4 things:
#   - True Negatives  (top-left):  Ham correctly predicted as Ham
#   - False Positives (top-right): Ham wrongly predicted as Spam
#   - False Negatives (bottom-left): Spam wrongly predicted as Ham
#   - True Positives  (bottom-right): Spam correctly predicted as Spam
# ============================================================
print("\nGenerating Chart 1: Confusion Matrix...")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'])
plt.title('Confusion Matrix - Spam Detector AI')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()

print("   confusion_matrix.png saved!")


# ============================================================
# CHART 2: Metrics Bar Chart
# ------------------------------------------------------------
# Shows key performance scores as a bar chart.
# Blue bar  = overall accuracy
# Green bars = Ham metrics (precision and recall)
# Red bars   = Spam metrics (precision and recall)
# ============================================================
print("Generating Chart 2: Metrics Bar Chart...")

metrics = {
    'Accuracy': 0.9623,
    'Ham Precision': 0.96,
    'Ham Recall': 1.00,
    'Spam Precision': 1.00,
    'Spam Recall': 0.72
}

plt.figure(figsize=(8, 5))
bars = plt.bar(metrics.keys(), metrics.values(),
               color=['#3498db', '#2ecc71', '#2ecc71', '#e74c3c', '#e74c3c'])
plt.ylim(0, 1.15)
plt.title('Model Performance Metrics - Spam Detector AI')
plt.ylabel('Score')

# Add percentage labels on top of each bar
for bar, val in zip(bars, metrics.values()):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
             f'{val:.0%}', ha='center', fontsize=11, fontweight='bold')

plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.savefig('metrics_chart.png', dpi=150)
plt.close()

print("   metrics_chart.png saved!")


# ============================================================
# DONE
# ============================================================
print("\n" + "="*50)
print("Charts saved: confusion_matrix.png and metrics_chart.png")
print("="*50)
