import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import LabelEncoder
import joblib
import os

df = pd.read_csv("spam.csv", encoding="latin-1")
df = df.iloc[:, 0:2]  # only first two columns
df.columns = ["label", "message"]
print("\nDataset Loaded Successfully!")
print(df.head())

def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r"[^a-z0-9\s]", "", text)  # remove punctuation
    text = re.sub(r"\s+", " ", text)  # remove extra spaces
    return text.strip()

df["clean_message"] = df["message"].apply(clean_text)
le = LabelEncoder()
df["label_num"] = le.fit_transform(df["label"])
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_message"], df["label_num"], test_size=0.25, random_state=42
)
count_vectorizer = CountVectorizer(stop_words="english")
tfidf_vectorizer = TfidfVectorizer(stop_words="english")

X_train_bow = count_vectorizer.fit_transform(X_train)
X_test_bow = count_vectorizer.transform(X_test)

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)
mnb_bow = MultinomialNB()
mnb_bow.fit(X_train_bow, y_train)
y_pred_mnb_bow = mnb_bow.predict(X_test_bow)

mnb_tfidf = MultinomialNB()
mnb_tfidf.fit(X_train_tfidf, y_train)
y_pred_mnb_tfidf = mnb_tfidf.predict(X_test_tfidf)

gnb = GaussianNB()
gnb.fit(X_train_tfidf.toarray(), y_train)
y_pred_gnb = gnb.predict(X_test_tfidf.toarray())

def evaluate_model(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"\n{name} Performance:")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    return acc, prec, rec, f1

evaluate_model("Multinomial NB (BoW)", y_test, y_pred_mnb_bow)
evaluate_model("Multinomial NB (TF-IDF)", y_test, y_pred_mnb_tfidf)
evaluate_model("Gaussian NB (TF-IDF)", y_test, y_pred_gnb)

cm = confusion_matrix(y_test, y_pred_mnb_bow)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Ham","Spam"], yticklabels=["Ham","Spam"])
plt.title("Confusion Matrix - Multinomial NB (BoW)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

y_score = mnb_bow.predict_proba(X_test_bow)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(5,4))
plt.plot(fpr, tpr, color="blue", lw=2, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], color="red", linestyle="--")
plt.title("ROC Curve - Multinomial NB (BoW)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()

joblib.dump(mnb_bow, "multinomial_nb_model.pkl")
joblib.dump(gnb, "gaussian_nb_model.pkl")
joblib.dump(count_vectorizer, "count_vectorizer.pkl")
joblib.dump(tfidf_vectorizer, "tfidf_vectorizer.pkl")
print("\n✅ Models and vectorizers saved as .pkl files!")

def predict_email(text):
    text_clean = clean_text(text)
    vec = count_vectorizer.transform([text_clean])
    pred = mnb_bow.predict(vec)[0]
    return "SPAM" if pred == 1 else "HAM"

sample_email = "Congratulations! You have won a free lottery ticket. Claim now."
print("\nSample Email Prediction:", predict_email(sample_email))
