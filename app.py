import streamlit as st
import joblib
import os
import pandas as pd
import re

MODEL_DIR = "."

required_files = [
    "multinomial_nb_model.pkl",
    "gaussian_nb_model.pkl",
    "count_vectorizer.pkl",
    "tfidf_vectorizer.pkl"
]

missing_files = [f for f in required_files if not os.path.exists(os.path.join(MODEL_DIR, f))]

if missing_files:
    st.error(f"❌ Missing model/vectorizer files: {', '.join(missing_files)}")
    st.stop()


mnb_model = joblib.load(os.path.join(MODEL_DIR, "multinomial_nb_model.pkl"))
gnb_model = joblib.load(os.path.join(MODEL_DIR, "gaussian_nb_model.pkl"))


count_vectorizer = joblib.load(os.path.join(MODEL_DIR, "count_vectorizer.pkl"))
tfidf_vectorizer = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def predict_email(text, model_type="Multinomial NB"):
    text_clean = clean_text(text)
    
    if model_type == "Multinomial NB":
        vec = count_vectorizer.transform([text_clean])
        pred = mnb_model.predict(vec)[0]
        prob = max(mnb_model.predict_proba(vec)[0])
    else:
        vec = tfidf_vectorizer.transform([text_clean])
        pred = gnb_model.predict(vec.toarray())[0]
        prob = max(gnb_model.predict_proba(vec.toarray())[0])
        
    label = "SPAM" if pred == 1 else "HAM"
    return label, prob

def color_label(label):
    if label == "SPAM":
        return "🔴 SPAM"
    else:
        return "🟢 HAM"


st.set_page_config(
    page_title="📧 Spam Email Detection",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.sidebar.image("https://img.icons8.com/fluency/96/email.png", width=80)
st.sidebar.title("Spam Email Detector")
st.sidebar.write(
    "Detect whether an email is **Spam** or **Ham** using Multinomial & Gaussian Naive Bayes."
)
st.sidebar.markdown("---")
model_choice = st.sidebar.radio(
    "Select Model",
    ("Multinomial NB", "Gaussian NB")
)


st.markdown(
    """
    <h1 style='text-align:center;color:#4B0082;'>📧 Spam Email Detection</h1>
    <p style='text-align:center;color:#6A5ACD;'>Upload your emails or type them below to classify as Spam or Ham</p>
    """,
    unsafe_allow_html=True
)


col1, col2 = st.columns(2)


with col1:
    st.subheader("✍️ Type Email Text")
    email_text = st.text_area("Enter the email content here:", height=200)


with col2:
    st.subheader("📂 Upload Email File(s)")
    uploaded_files = st.file_uploader(
        "Upload one or more .txt files",
        type=["txt"],
        accept_multiple_files=True
    )


if st.button("Classify Emails"):
    results = []
    
    
    if email_text.strip() != "":
        label, prob = predict_email(email_text, model_choice)
        results.append({
            "Email": email_text,
            "Prediction": color_label(label),
            "Probability": f"{prob*100:.2f}%"
        })
    
    
    for file in uploaded_files:
        try:
            content = file.read().decode("utf-8")
            label, prob = predict_email(content, model_choice)
            results.append({
                "Email": content,
                "Prediction": color_label(label),
                "Probability": f"{prob*100:.2f}%"
            })
        except Exception as e:
            st.error(f"Could not read {file.name}: {str(e)}")
    
    if results:
        st.subheader("📊 Prediction Results")
        for res in results:
            with st.expander(res["Prediction"] + f" | Probability: {res['Probability']}"):
                st.write(res["Email"])
    else:
        st.warning("Please type an email or upload a text file to classify.")
        

