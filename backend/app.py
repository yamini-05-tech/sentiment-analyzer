from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re
import numpy as np
import os

# ------------------ APP CONFIG ------------------
app = Flask(__name__)
CORS(app)

# ------------------ LOAD MODELS SAFELY ------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

vectorizer = joblib.load(os.path.join(BASE_DIR, "vectorizer.pkl"))
sentiment_model = joblib.load(os.path.join(BASE_DIR, "sentiment_model.pkl"))
emotion_model = joblib.load(os.path.join(BASE_DIR, "emotion_model.pkl"))

# ------------------ UTIL FUNCTION ------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.strip()

# ------------------ HOME ROUTE (IMPORTANT) ------------------
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "running",
        "message": "Sentiment Analyzer Backend is Live 🚀"
    })

# ------------------ ANALYZE ROUTE ------------------
@app.route("/analyze", methods=["POST"])
def analyze():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json()

    text = data.get("text", "").strip()
    language = data.get("language", "en")  # future multilingual support

    if not text:
        return jsonify({"error": "Text cannot be empty"}), 400

    try:
        # Preprocess
        clean = clean_text(text)

        # Vectorize
        vector = vectorizer.transform([clean])

        # Sentiment
        sentiment = sentiment_model.predict(vector)[0]
        sentiment_confidence = float(
            np.max(sentiment_model.predict_proba(vector))
        )

        # Emotion
        emotion_probs = emotion_model.predict_proba(vector)[0]
        emotion_labels = emotion_model.classes_

        emotions = {
            label: round(float(prob), 2)
            for label, prob in zip(emotion_labels, emotion_probs)
        }

        return jsonify({
            "sentiment": sentiment,
            "confidence": round(sentiment_confidence, 2),
            "emotions": emotions
        })

    except Exception as e:
        return jsonify({
            "error": "Prediction failed",
            "details": str(e)
        }), 500

# ------------------ RUN SERVER ------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
