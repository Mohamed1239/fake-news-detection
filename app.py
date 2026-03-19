from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load trained model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    news_text = request.form["news_text"]
    transformed_text = vectorizer.transform([news_text])
    prediction = model.predict(transformed_text)
    result = "🟢 Real News" if prediction[0] == 1 else "🔴 Fake News"
    return render_template("index.html", prediction=result, news_text=news_text)

if __name__ == "__main__":
    app.run(debug=True)
