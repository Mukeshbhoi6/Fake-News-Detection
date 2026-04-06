# %%
import numpy as np
import pandas as pd
import re
from nltk.corpus import stopwords # the for of in with
from nltk.stem.porter import PorterStemmer # change in Root form 
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
import pickle

# %%
fake = pd.read_csv('Fake.csv')
true = pd.read_csv('True.csv')

fake['label'] = 0
true['label'] = 1

# %%
data = pd.concat([fake, true], axis = 0)

# %%
#Checking for duplicated rows :
print(len(data[data.duplicated()]))
data[data.duplicated()]

# %%
# data suffle
data = data.sample(frac =1).reset_index(drop=True)

# %%
data['content'] = data['title'] + ' ' + data['text']

# %%
data.isnull().sum()

# %%
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))
stem_cache = {}

def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.split()
    
    result = []
    for word in words:
        if word not in stop_words:
            if word not in stem_cache:
                stem_cache[word] = ps.stem(word)
            result.append(stem_cache[word])
    
    return ' '.join(result)

# %%
data['content'] = data['content'].apply(clean_text)


# %%
data.drop(['title', 'text','subject','date'],axis = 1, inplace = True)


# %%
x = data['content'].values
y = data['label'].values

# %%
vectorizer = TfidfVectorizer()
vectorizer.fit(x)
x = vectorizer.transform(x)

# %%
x_train,x_test,y_train,y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

# %%
l1 = LogisticRegression()
l1.fit(x_train, y_train)

# %%
train_y_pred = l1.predict(x_train)
print("train accuracy : ", accuracy_score(train_y_pred, y_train))

# %%
test_y_pred = l1.predict(x_test)
print("train accuracy : ", accuracy_score(test_y_pred, y_test))

# %%
cf = confusion_matrix(y_test,test_y_pred)
cf

# %%
plt.figure(figsize=(8, 6))
sns.heatmap(cf, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Fake', 'True'],
            yticklabels=['Fake', 'True'])

plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.title('Confusion Matrix for Fake News Detection')
plt.show()

# %%
print("LogisticRegression Classification Report:\n")
print(classification_report(y_test, test_y_pred))

# %%
mnb = MultinomialNB()
mnb.fit(x_train,y_train)

# %%
mnb_train_y_pred = mnb.predict(x_train)
print("train accuracy : ", accuracy_score(mnb_train_y_pred ,y_train))

# %%
mnb_test_y_pred = mnb.predict(x_test)
print("train accuracy : ", accuracy_score(mnb_test_y_pred, y_test))

# %%
nb_cf = confusion_matrix(y_test,mnb_test_y_pred)
nb_cf

# %%
plt.figure(figsize=(8, 6))
sns.heatmap(nb_cf, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Fake', 'True'],
            yticklabels=['Fake', 'True'])

plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.title('Confusion Matrix for Fake News Detection')
plt.show()

# %%
print("Naive Bayes Classification Report:\n")
print(classification_report(y_test, mnb_test_y_pred))

# %%
with open('model.pkl', 'wb') as f:
    pickle.dump(l1, f)

# %%
with open('vectorizer.pkl','wb') as f:
    pickle.dump(vectorizer, f)
# %%
