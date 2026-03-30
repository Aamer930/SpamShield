# ============================================================
# app.py
# ------------------------------------------------------------
# This is the main Flask web application.
#
# WHAT IT DOES:
#   1. Loads the trained model and vectorizer from .pkl files
#   2. Shows the user a web page with a text input form
#   3. When the user submits a message, it:
#        - Converts the text into numbers (using the vectorizer)
#        - Asks the model to predict: spam or not spam?
#        - Returns the result back to the web page
#
# HOW TO RUN THIS FILE:
#   python app.py
#   Then open your browser at: http://127.0.0.1:5000
# ============================================================

# --- Import Libraries ---
from flask import Flask, render_template, request   # Flask web framework tools
import pickle                                        # For loading saved .pkl files

# ============================================================
# STEP 1: Create the Flask App
# ============================================================

# Flask(__name__) creates a new web application
# __name__ tells Flask where to look for templates and static files
app = Flask(__name__)


# ============================================================
# STEP 2: Load the Trained Model and Vectorizer
# ============================================================
# We load these ONCE when the app starts (not on every request)
# This is more efficient — loading takes time, so we do it just once

# Load the Naive Bayes model that was saved by train_model.py
model = pickle.load(open('model.pkl', 'rb'))       # 'rb' = read binary

# Load the TF-IDF vectorizer that was saved by train_model.py
# We need this to convert any new text into numbers before predicting
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

print("Model and vectorizer loaded successfully!")


# ============================================================
# STEP 3: Define the Web Routes
# ============================================================
# A "route" is a URL path that the Flask app responds to
# @app.route('/') means: "when the user visits the homepage..."

@app.route('/', methods=['GET', 'POST'])
def index():
    """
    This function handles both:
      GET  request → User is visiting the page for the first time
                     Just show the empty form
      POST request → User has submitted a message to check
                     Process it and show the result
    """

    # These variables will be sent to the HTML template
    result = None        # Will be "SPAM" or "NOT SPAM"
    confidence = None    # Will be a percentage like 98.5
    user_input = ""      # Will store what the user typed (to show it back)

    # --------------------------------------------------------
    # Handle POST Request (user submitted the form)
    # --------------------------------------------------------
    if request.method == 'POST':

        # Get the text the user typed in the textarea
        # 'email_text' must match the name="" attribute in the HTML form
        user_input = request.form.get('email_text', '').strip()

        # Only process if the user actually typed something
        if user_input:

            # --- Convert text to numbers ---
            # The model can't understand raw text, so we use the vectorizer
            # transform() converts the input text into TF-IDF numbers
            # Note: we pass a LIST [user_input] because transform expects multiple items
            text_vectorized = vectorizer.transform([user_input])

            # --- Make the prediction ---
            # predict() returns 0 (ham) or 1 (spam)
            prediction = model.predict(text_vectorized)[0]

            # --- Get the confidence score ---
            # predict_proba() returns probabilities for each class
            # Example: [0.02, 0.98] means 2% ham, 98% spam
            probabilities = model.predict_proba(text_vectorized)[0]

            # max(probabilities) gives us the highest probability
            # We multiply by 100 to turn it into a percentage
            confidence = round(max(probabilities) * 100, 2)

            # --- Translate the prediction to a readable label ---
            # Remember: 0 = ham (not spam), 1 = spam
            if prediction == 1:
                result = "SPAM"
            else:
                result = "NOT SPAM"

            print(f"Prediction: {result} (Confidence: {confidence}%)")

    # --------------------------------------------------------
    # Render the HTML Template
    # --------------------------------------------------------
    # render_template() loads templates/index.html
    # We pass variables to the template so it can display them
    return render_template(
        'index.html',
        result=result,           # "SPAM", "NOT SPAM", or None
        confidence=confidence,   # e.g. 98.5 or None
        user_input=user_input    # The text the user typed
    )


# ============================================================
# STEP 4: Run the App
# ============================================================
if __name__ == '__main__':
    # debug=True means:
    #   - The server restarts automatically when you save changes
    #   - You see detailed error messages in the browser
    # This is for DEVELOPMENT only — turn it off in production
    app.run(debug=True)
