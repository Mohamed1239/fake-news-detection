import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
# Load trained model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
def predict_news(news_text):
    transformed_text = vectorizer.transform([news_text])
    prediction = model.predict(transformed_text)
    return "🟢 Real News" if prediction[0] == 1 else "🔴 Fake News"
# Example usage
news = "Breaking: Major earthquake shakes the city!"
print(f"Prediction: {predict_news(news)}")