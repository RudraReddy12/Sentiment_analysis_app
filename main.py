from preprocessing import load_data

def main():
    df = load_data()
    print(df.head())

if __name__ == "__main__": 
    main()

import pickle 
from preprocessing import clean_text 

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

text = "Good Product" 

x = vectorizer.transform([clean_text(text)])
pred = model.predict(x)[0]
