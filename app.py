import streamlit as st
import pickle
import os

# -----------------------------
# Load preprocessing function
# -----------------------------
try:
    from preprocessing import clean_text
except ImportError:
    # Fallback if preprocessing.py is missing
    def clean_text(text):
        return text.lower().strip()

# -----------------------------
# Cache model & vectorizer
# -----------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


model, vectorizer = load_model()

# -----------------------------
# Label mapping
# -----------------------------
label_map = {
    1: "Negative",
    0: "Positive"
}

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🛍️ Product Review Sentiment Analysis")
st.write("Enter a product review to predict its sentiment")

review = st.text_area("Enter your review here:")

# -----------------------------
# Prediction logic
# -----------------------------
if st.button("Predict Sentiment"):
    if review.strip():
        cleaned_review = clean_text(review)
        vector = vectorizer.transform([cleaned_review])
        prediction = model.predict(vector)[0]

        sentiment = label_map.get(prediction, "Positive")

        st.success(f"**Predicted Sentiment:** {sentiment}")
    else:
        st.warning("⚠️ Please enter a review before predicting.")