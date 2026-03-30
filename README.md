# Spam Detector AI

A machine learning web application that classifies emails and messages as **spam** or **not spam (ham)** using Natural Language Processing and Naive Bayes classification.

> **University Project** — Machine Learning & Web Development
> Keywords: spam detection, email classifier, NLP, machine learning, Python, Flask, scikit-learn, Naive Bayes, TF-IDF

---

**Author:** Ahmed Aamer
**University:** Arab Academy for Science, Technology & Maritime Transport (AASTMT)
**Major:** Computer Science — Cybersecurity Department

---

## About

This project implements a spam detection system using the **SMS Spam Collection dataset** (5,572 labeled messages). It combines a TF-IDF text vectorizer with a Multinomial Naive Bayes classifier, wrapped in a Flask web interface that gives real-time predictions with confidence scores.

---

## Features

- Classifies messages as **SPAM** or **NOT SPAM**
- Shows a **confidence percentage** for each prediction
- Color-coded results — red for spam, green for safe
- Trained on 5,572 real labeled SMS/email messages
- 96.23% accuracy on test data

---

## Tools & Technologies

| Tool | Purpose |
|---|---|
| Python | Main programming language |
| Flask | Web framework for the user interface |
| scikit-learn | Machine learning library |
| TF-IDF Vectorizer | Converts text into numbers the model can read |
| Naive Bayes (MultinomialNB) | The spam classification algorithm |
| pandas | Loading and processing the dataset |
| seaborn / matplotlib | Generating performance charts |
| pickle | Saving and loading the trained model |

---

## Project Structure

```
Spam-Detector-AI/
├── app.py                  ← Flask web application
├── train_model.py          ← Model training script
├── generate_charts.py      ← Generates confusion matrix and metrics charts
├── model.pkl               ← Saved trained model (generated)
├── vectorizer.pkl          ← Saved TF-IDF vectorizer (generated)
├── dataset.csv             ← SMS Spam Collection dataset (5,572 messages)
├── requirements.txt        ← Python dependencies
├── test.txt                ← Example inputs for testing
├── confusion_matrix.png    ← Model evaluation chart (generated)
├── metrics_chart.png       ← Performance metrics chart (generated)
├── templates/
│   └── index.html          ← Web page template
└── static/
    └── style.css           ← Page styling
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train_model.py
```

Creates `model.pkl` and `vectorizer.pkl`. Prints accuracy (~96%) in the terminal.

### 3. (Optional) Generate performance charts

```bash
python generate_charts.py
```

Creates `confusion_matrix.png` and `metrics_chart.png`.

### 4. Start the web app

```bash
python app.py
```

### 5. Open your browser

Go to: **http://127.0.0.1:5000**

---

## Example Test Inputs

**Spam:**
```
Congratulations! You've won a £1000 prize. Call 08001234567 now to claim your reward!
```
```
URGENT! You have won a FREE holiday! Text WIN to 85023 to claim. T&Cs apply.
```

**Not Spam:**
```
Hey, are you free for lunch tomorrow? Let me know what time works for you.
```
```
Can you send me the homework notes from today's class?
```

---

## How It Works

### Training (`train_model.py`)

1. Load `dataset.csv` — 5,572 messages labeled spam or ham
2. Convert labels: `ham → 0`, `spam → 1`
3. Split: 80% training, 20% testing
4. **TF-IDF Vectorizer** — assigns importance scores to words (rare-but-frequent-in-spam words score high)
5. **Naive Bayes** — learns the probability of each word appearing in spam vs ham
6. Save `model.pkl` and `vectorizer.pkl` for use in the web app

### Prediction (`app.py`)

1. User submits a message via the web form
2. Vectorizer converts the text to numbers using the same vocabulary from training
3. Model calculates `P(spam)` and `P(ham)`
4. Whichever is higher → result shown as SPAM or NOT SPAM with confidence %

---

## Model Performance

| Metric | Score |
|---|---|
| Overall Accuracy | **96.23%** |
| Ham Precision | 96% |
| Ham Recall | 100% |
| Spam Precision | 100% |
| Spam Recall | 72% |

---

## Requirements

```
flask
scikit-learn
pandas
numpy
seaborn
matplotlib
```

Install all with: `pip install -r requirements.txt`
