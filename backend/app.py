from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re
import numpy as np

app = Flask(__name__)
CORS(app)

# Load trained models
vectorizer = joblib.load("vectorizer.pkl")
sentiment_model = joblib.load("sentiment_model.pkl")
emotion_model = joblib.load("emotion_model.pkl")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json

    text = data.get("text", "").strip()
    language = data.get("language", "en")  # accepted for future use

    if not text:
        return jsonify({"error": "Empty text"}), 400

    # Text preprocessing
    clean = clean_text(text)

    # Vectorization
    vector = vectorizer.transform([clean])

    # Sentiment prediction
    sentiment = sentiment_model.predict(vector)[0]
    sentiment_confidence = float(np.max(sentiment_model.predict_proba(vector)))

    # Emotion probabilities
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

if __name__ == "__main__":
    app.run(debug=True)
