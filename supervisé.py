import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Charger le dataset
df = pd.read_csv("spam.csv", encoding="latin1", sep='\t', names=["label", "text"], header=None)

# Convertir labels
df["label"] = df["label"].map({"ham":0, "spam":1})

# Séparation train/test
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

# Vectorisation TF-IDF
tfidf = TfidfVectorizer()
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Modèle
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Prédiction
y_pred = model.predict(X_test_tfidf)

print("Accuracy =", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
