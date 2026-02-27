import pandas as pd 

def load_data():
    df = pd.read_csv("data.csv")
    return df

import re 

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text