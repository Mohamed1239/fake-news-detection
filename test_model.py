import pickle
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer

# Load saved model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Load test dataset
df_test = pd.read_csv("combined.csv").sample(200, random_state=42)  # Sample more data
X_test = df_test["title"] + " " + df_test["text"]
y_test = df_test["label"]

# Transform the text
X_test_vectorized = vectorizer.transform(X_test)

# Predict
y_pred = model.predict(X_test_vectorized)

# Accuracy
print(f"✅ Test Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
