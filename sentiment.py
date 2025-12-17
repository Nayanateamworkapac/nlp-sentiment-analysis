import pandas as pd
import nltk
import re

from nltk.corpus import stopwords

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

data = {
    "text": [
        "The service was excellent and very fast",
        "I am very happy with the support team",
        "The product quality is amazing",
        "Worst experience ever",
        "Very bad customer service",
        "I am disappointed with the product",
        "It is okay, not great but not bad",
        "Average experience"
    ],
    "sentiment": [
        "positive", "positive", "positive",
        "negative", "negative", "negative",
        "neutral", "neutral"
    ]
}

df = pd.DataFrame(data)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df["clean_text"] = df["text"].apply(clean_text)
print(df)
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_text"])
y = df["sentiment"]

print("TF-IDF Shape:", X.shape)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
def predict_sentiment(text):
    clean = clean_text(text)
    vector = vectorizer.transform([clean])
    return model.predict(vector)[0]

print(predict_sentiment("The service was terrible"))
print(predict_sentiment("I loved the experience"))
