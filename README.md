# Fake News Detection

A machine learning web application that detects 
whether a news article is real or fake.

## Features
- Real-time fake news prediction
- TF-IDF based text classification
- 94.5% test accuracy
- Simple web interface to check any news article

## Tech Stack
Python, Flask, Scikit-learn, TF-IDF, NLP, HTML, CSS

## How to Run
1. Install requirements:
   pip install -r requirements.txt
2. Run the app:
   python app.py
3. Open browser:
   http://127.0.0.1:5000

## Dataset
Dataset not included due to file size.
Download Fake.csv and True.csv from:
https://www.kaggle.com/c/fake-news/data
Place both files in the root folder and run:
   python train_model.py

## Model Performance
- Training Accuracy: 93.05%
- Test Accuracy: 94.50%