import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Training dataset (extend anytime)
texts = [
    "I love this product",
    "This is amazing",
    "I am very happy",
    "I feel sad today",
    "This is bad",
    "I hate this service",
    "I am angry right now",
    "It is okay",
    "Nothing special",
    "I feel neutral about this"
]

sentiments = [
    "Positive", "Positive", "Positive",
    "Negative", "Negative", "Negative",
    "Negative", "Neutral", "Neutral", "Neutral"
]

emotions = [
    "happy", "happy", "happy",
    "sad", "angry", "angry",
    "angry", "neutral", "neutral", "neutral"
]

# TF-IDF Vectorizer
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(texts)

# ML Models
sentiment_model = MultinomialNB()
emotion_model = MultinomialNB()

sentiment_model.fit(X, sentiments)
emotion_model.fit(X, emotions)

# Save models
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(sentiment_model, "sentiment_model.pkl")
joblib.dump(emotion_model, "emotion_model.pkl")

print("✅ Models trained and saved successfully")
