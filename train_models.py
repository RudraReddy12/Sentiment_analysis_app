import pandas as pd 
import pickle  
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.linear_model import LogisticRegression
from preprocessing import clean_text 

# load datset  
df = pd.read_csv("data.csv")

text_col = "Review text"
label_col = "Ratings"
df[text_col] = df[text_col].astype(str).apply(clean_text) 

# Vectorizer 
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df[text_col])
y = df[label_col]

# train Model 
model = LogisticRegression()
model.fit(X,y)
# Save model 
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))