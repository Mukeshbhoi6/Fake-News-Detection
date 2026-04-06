Fake News Detection System Using Machine Learning

📖 Project Overview

This project focuses on the development of an intelligent Fake News Detection System that leverages Machine Learning and Natural Language Processing (NLP) techniques to classify news articles as fake or real. The rapid spread of misinformation across digital platforms has created a critical need for automated systems capable of verifying the authenticity of news content.

The system is designed to analyze textual data, extract meaningful patterns, and make accurate predictions in real time.

🎯 Objectives
To build a robust classification model for detecting fake news
To apply NLP techniques for effective text preprocessing
To evaluate multiple machine learning algorithms for performance comparison
To deploy the model using a web-based interface for real-world usability

📂 Dataset Description
The dataset used in this project consists of two CSV files:

Fake.csv – Contains fake news articles
True.csv – Contains real news articles

Both datasets are combined into a single dataset, and a new target column (label) is created where:

0 represents Fake News
1 represents Real News

⚙️ Data Preprocessing
To ensure high-quality input for the model, several preprocessing steps are applied:

Removal of unnecessary columns (e.g., title, subject, date)
Text cleaning using regular expressions (removal of punctuation and special characters)
Conversion of text to lowercase
Removal of stopwords using NLP libraries
Stemming using Porter Stemmer to reduce words to their root form
Handling of duplicate records

🔍 Feature Engineering
The cleaned textual data is transformed into numerical format using:

TF-IDF Vectorization (Term Frequency–Inverse Document Frequency)

This technique helps in capturing the importance of words in a document relative to the entire dataset, improving model performance.

📊 Model Performance and Evaluation
To assess the effectiveness of the implemented models, both Logistic Regression and Multinomial Naive Bayes were trained and evaluated on the testing dataset using standard classification metrics.

The experimental results indicate that Logistic Regression outperformed Multinomial Naive Bayes in terms of overall accuracy and reliability.

Performance Metrics:
Logistic Regression Accuracy: ~98–99%
Multinomial Naive Bayes Accuracy: ~94–96%

In addition to accuracy, other evaluation metrics such as precision, recall, and F1-score were also analyzed. Logistic Regression demonstrated a more balanced performance across all these metrics, making it more effective in correctly identifying both fake and real news instances.

The confusion matrix analysis further revealed that Logistic Regression produced fewer false positives and false negatives compared to Naive Bayes, indicating better classification consistency.

🏆 Final Model Selection
Based on comprehensive evaluation, Logistic Regression was selected as the final model for deployment. Its superior performance, stability, and ability to generalize well on unseen data make it a suitable choice for real-world fake news detection applications.

🌐 Deployment
The project is deployed using the Flask framework, providing a simple web interface where users can:

Input news text
Receive instant predictions (Fake or Real)

Frontend components are developed using HTML and CSS.

🛠️ Technologies Used
Python
Pandas, NumPy
Scikit-learn
NLTK
Flask
HTML, CSS

🚀 Conclusion
This project demonstrates the practical implementation of Machine Learning and NLP techniques in detecting fake news. The system provides an efficient and scalable solution to identify misleading information and can be further enhanced with deep learning models and larger datasets for improved accuracy.
