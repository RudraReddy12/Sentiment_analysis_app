import streamlit as st
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer





#load the model
with open('model.pkl','rb') as f:
    model = pickle.load(f)
with open('tfidf_vectorizer.pkl','rb') as f:
    vectorizer = pickle.load(f)


#UI

st.title('Sentiment Analysis on Flipkart reviews ')

user_input = st.text_area("Enter text to analyze : ")

if st.button("Predict"):
    if user_input.strip() != "":
        X_input = vectorizer.transform([user_input])

        #predict
        prediction = model.predict(X_input)[0]

        st.write(prediction)
    else:
        st.warning("Enter some text before predicting...")
