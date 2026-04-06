from flask import Flask, render_template, request
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.split()
    result = [ps.stem(word) for word in words if word not in stop_words]
    return ' '.join(result)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        raw_message = request.form['news_text']
        
        cleaned_message = clean_text(raw_message)
        
        data = [cleaned_message]
        vect = vectorizer.transform(data)

        prediction = model.predict(vect)
        
        return render_template('index.html', prediction=prediction[0])

if __name__ == '__main__':
    app.run(debug=True)