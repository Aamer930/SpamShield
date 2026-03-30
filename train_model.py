# ============================================================
# train_model.py
# ------------------------------------------------------------
# This script trains a spam detection model and saves it.
#
# WHAT IT DOES (step by step):
#   1. Loads the dataset (emails labeled as spam or ham)
#   2. Converts text into numbers the computer can understand
#   3. Trains a Naive Bayes classifier on that data
#   4. Tests how accurate the model is
#   5. Saves the trained model so Flask can use it later
# ============================================================

# --- Import Libraries ---
import pandas as pd               # For loading and working with the CSV file
import pickle                     # For saving the model to a file
from sklearn.model_selection import train_test_split   # For splitting data into train/test
from sklearn.feature_extraction.text import TfidfVectorizer  # Converts text to numbers
from sklearn.naive_bayes import MultinomialNB          # The spam detection algorithm
from sklearn.metrics import accuracy_score, classification_report  # To measure performance


# ============================================================
# STEP 1: Load the Dataset
# ============================================================
print("Step 1: Loading the dataset...")

# Read the CSV file into a DataFrame (like a table/spreadsheet in Python)
# encoding='latin-1' is needed because the file contains special characters (like £ signs)
df = pd.read_csv('dataset.csv', encoding='latin-1')

# The CSV has 5 columns: v1 (label), v2 (message), and 3 unnamed empty columns
# We only need the first two columns
df = df[['v1', 'v2']]

# Rename columns to make them easier to work with
df.columns = ['label', 'message']

# Show a quick preview of the data
print(f"   Dataset loaded! Total messages: {len(df)}")
print(f"   Sample data:\n{df.head(3)}\n")


# ============================================================
# STEP 2: Prepare the Labels
# ============================================================
print("Step 2: Preparing labels...")

# Count how many spam vs ham messages we have
spam_count = len(df[df['label'] == 'spam'])
ham_count  = len(df[df['label'] == 'ham'])
print(f"   Spam messages:    {spam_count}")
print(f"   Ham  messages:    {ham_count}")

# Machine learning models need NUMBERS, not text labels
# So we convert:  'ham' -> 0  and  'spam' -> 1
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

print(f"   Labels converted: ham=0, spam=1\n")


# ============================================================
# STEP 3: Split Data into Training and Testing Sets
# ============================================================
print("Step 3: Splitting data into train/test sets...")

# X = the input (the email messages)
# y = the output (0 for ham, 1 for spam)
X = df['message']
y = df['label']

# Split: 80% of data goes to training, 20% goes to testing
# random_state=42 makes sure we get the same split every time (reproducible)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,     # 20% for testing
    random_state=42    # Fixed random seed for reproducibility
)

print(f"   Training samples: {len(X_train)}")
print(f"   Testing samples:  {len(X_test)}\n")


# ============================================================
# STEP 4: Convert Text to Numbers using TF-IDF
# ============================================================
print("Step 4: Converting text to numbers (TF-IDF)...")

# TF-IDF stands for Term Frequency - Inverse Document Frequency
#
# In simple terms:
#   - It looks at every word in all the messages
#   - Words that appear a lot in ONE message but rarely in ALL messages
#     get a HIGH score (they are more "important")
#   - Common words like "the", "a", "is" get LOW scores because they
#     appear in almost every message and don't help identify spam
#
# Example: The word "FREE!!!" appears often in spam but rarely in normal
#          emails, so TF-IDF gives it a HIGH importance score.

vectorizer = TfidfVectorizer()

# fit_transform does TWO things at once:
#   fit      = Learn all the words from the training data
#   transform = Convert those words into numbers
X_train_tfidf = vectorizer.fit_transform(X_train)

# For test data, we only TRANSFORM (not fit again)
# This ensures we use the same vocabulary learned from training
X_test_tfidf = vectorizer.transform(X_test)

print(f"   Vocabulary size: {len(vectorizer.vocabulary_)} unique words")
print(f"   Each message is now a vector of {X_train_tfidf.shape[1]} numbers\n")


# ============================================================
# STEP 5: Train the Naive Bayes Model
# ============================================================
print("Step 5: Training the Naive Bayes model...")

# Naive Bayes is a probability-based algorithm.
#
# How it works (simply):
#   - During training, it learns: "What words appear most often in spam?"
#     and "What words appear most often in normal emails (ham)?"
#   - When predicting, it calculates:
#     "Given these words, what is the PROBABILITY this is spam?"
#   - If P(spam) > P(ham), it labels the message as SPAM
#
# "Multinomial" means it works with word COUNT data (frequency of words),
# which is exactly what TF-IDF gives us.

model = MultinomialNB()

# Train the model: show it the emails and their correct labels
model.fit(X_train_tfidf, y_train)

print("   Model trained successfully!\n")


# ============================================================
# STEP 6: Test the Model's Accuracy
# ============================================================
print("Step 6: Testing model accuracy...")

# Ask the model to predict the labels for the TEST data
# (data it has NEVER seen before — this is important for a fair test)
y_pred = model.predict(X_test_tfidf)

# Calculate accuracy: percentage of correct predictions
accuracy = accuracy_score(y_test, y_pred)
print(f"   Accuracy: {accuracy * 100:.2f}%")

# Print a detailed report showing:
#   - Precision: Of all messages predicted as spam, how many were actually spam?
#   - Recall:    Of all actual spam messages, how many did we catch?
#   - F1-score:  A combined score of precision and recall
print("\n   Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Ham (Not Spam)', 'Spam']))


# ============================================================
# STEP 7: Save the Model and Vectorizer to Files
# ============================================================
print("Step 7: Saving model and vectorizer...")

# We use pickle to save Python objects to files
# This way, the Flask app can LOAD them later without retraining

# Save the trained Naive Bayes model
with open('model.pkl', 'wb') as model_file:    # 'wb' = write binary
    pickle.dump(model, model_file)
print("   model.pkl saved!")

# Save the TF-IDF vectorizer (we need it to convert new user input to numbers)
with open('vectorizer.pkl', 'wb') as vec_file:
    pickle.dump(vectorizer, vec_file)
print("   vectorizer.pkl saved!")

print("\n" + "="*50)
print("TRAINING COMPLETE!")
print("You can now run:  python app.py")
print("="*50)
