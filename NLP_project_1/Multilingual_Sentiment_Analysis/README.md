# Multilingual Sentiment Analysis

A Machine Learning project that performs sentiment analysis on Arabic and English text using a two-stage classification pipeline.

The system first detects the language of the input text, then automatically routes it to the appropriate sentiment analysis model to classify its sentiment.

The project uses classical Machine Learning algorithms, TF-IDF feature extraction, and language-specific text preprocessing techniques.

---

## Project Overview

The project aims to build a multilingual sentiment analysis system that supports two languages:

- Arabic
- English

Instead of using a single model for both languages, the system uses separate sentiment classification models to account for the linguistic differences between Arabic and English.

The system consists of two main stages:

1. **Language Detection:** Identifies whether the input text is Arabic or English.
2. **Sentiment Analysis:** Uses the corresponding language-specific model to predict the sentiment.

---

## Project Features

- Arabic and English language detection.
- Separate sentiment analysis models for each language.
- Language-specific text cleaning and preprocessing.
- TF-IDF feature extraction.
- Comparison of multiple Machine Learning algorithms.
- Automatic language-based model selection.
- Interactive web application built with Streamlit.
- Saved and reusable trained models.

---

## Dataset Description

The project uses two separate datasets.

### Arabic Dataset

- Total samples: 40,046
- Features: 3
- Sentiment classes: Positive, Negative, Neutral

| Sentiment | Number of Samples |
| --- | --- |
| Positive | 23,921 |
| Negative | 14,200 |
| Neutral | 1,925 |
| **Total** | **40,046** |

### English Dataset

- Total samples: 25,000
- Features: 2
- Sentiment classes: Positive, Negative

| Sentiment | Number of Samples |
| --- | --- |
| Positive | 12,500 |
| Negative | 12,500 |
| **Total** | **25,000** |

**Total Dataset Size: 65,046 samples.**

---

## Project Workflow

### 1. Data Exploration

Exploring the datasets to understand:

- Dataset structure and dimensions.
- Sentiment distribution.
- Text characteristics.
- Data quality and potential issues.

### 2. Data Cleaning

Applying language-specific cleaning functions to prepare the datasets for further processing.

### 3. Text Preprocessing

Separate preprocessing pipelines are implemented for Arabic and English.

**Arabic Preprocessing:**

- Text normalization.
- Emoji removal.
- Punctuation and noise removal.
- Stopword removal.
- Arabic stemming using ISRIStemmer.

**English Preprocessing:**

- Text cleaning.
- Lowercasing.
- Tokenization.
- Stopword removal.
- Stemming using SnowballStemmer.

### 4. Language Detection

A TF-IDF-based language detection model identifies the language of the input text.

The trained model supports:

- Arabic
- English

### 5. Sentiment Classification

After detecting the language, the system selects the corresponding sentiment model.

Three Machine Learning algorithms were evaluated:

- Logistic Regression
- Linear Support Vector Classification (Linear SVC)
- Multinomial Naive Bayes

The best-performing model was selected separately for each language.

---

## Model Performance

### 1. Language Detection

The language detection model achieved the following results:

**Accuracy: 99.90%**

| Language | Precision | Recall | F1-score | Support |
| --- | --- | --- | --- | --- |
| Arabic | 1.00 | 1.00 | 1.00 | 7,810 |
| English | 1.00 | 1.00 | 1.00 | 4,981 |

| Metric | Score |
| --- | --- |
| Accuracy | 99.90% |
| Macro F1-score | 1.00 |
| Weighted F1-score | 1.00 |

*Note: The classification report values are rounded to two decimal places.*

### 2. English Sentiment Analysis

Three models were evaluated:

| Model | Accuracy | Precision | Recall | Macro F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 89.14% | 89.20% | 89.14% | 89.13% |
| Linear SVC | 88.94% | 88.94% | 88.94% | 88.94% |
| Naive Bayes | 87.85% | 87.86% | 87.85% | 87.85% |

**Selected Model: Logistic Regression**

Logistic Regression achieved the highest Macro F1-score among the evaluated English models.

### 3. Arabic Sentiment Analysis

Three models were evaluated:

| Model | Accuracy | Precision | Recall | Macro F1 |
| --- | --- | --- | --- | --- |
| Linear SVC | 82.86% | 62.60% | 58.65% | 58.70% |
| Logistic Regression | 83.89% | 58.41% | 58.00% | 56.90% |
| Naive Bayes | 83.93% | 55.72% | 57.83% | 56.71% |

**Selected Model: Linear SVC**

Although Naive Bayes achieved slightly higher accuracy, Linear SVC achieved the highest Macro F1-score.

Macro F1 was considered important because the Arabic dataset has an imbalanced sentiment distribution, particularly for the Neutral class.

---

## Project Architecture

The system follows a two-stage architecture:

```
              User Input
                   |
                   v
          Language Detection
                   |
             TF-IDF Model
                   |
                   v
          Detected Language
                   |
          +--------+--------+
          |                 |
        Arabic            English
          |                 |
          v                 v
   Arabic Preprocessing  English Preprocessing
          |                 |
          v                 v
   Linear SVC Model    Logistic Regression
          |                 |
          +--------+--------+
                   |
                   v
           Sentiment Prediction
                   |
                   v
              User Output
```

---

## Project Structure

```
Multilingual_Sentiment_Analysis/
│
├── Arabic_model.py
├── English_model.py
├── Cleaning.py
├── Preprocessing_pipeline.py
├── main.py
│
├── app/
│   └── app.py
│
├── datasets/
│   ├── arabic_company_reviews.csv
│   ├── cleaned_arabic_reviews.csv
│   ├── cleaned_english_reviews.csv
│   └── english_movie_reviews.csv
│
├── models/
│   ├── arabic_sentiment_model.pkl
│   ├── english_sentiment_model.pkl
│   ├── language_detection_model.pkl
│   └── language_detection_tfidf.pkl
│
├── notebooks/
│   ├── Data_Exploration.ipynb
│   ├── Training_Language_Detection.ipynb
│   ├── Training_arabic_model.ipynb
│   └── Training_english_model.ipynb
│
├── requirements.txt
├── README.md
└── training_notebooks.txt
```

---

## Technologies Used

- **Python:** Main programming language.
- **Pandas:** Data manipulation and analysis.
- **NumPy:** Numerical computations.
- **Scikit-learn:** Machine Learning algorithms and TF-IDF vectorization.
- **NLTK:** Tokenization, stopword removal, and stemming.
- **Demoji:** Emoji processing.
- **Joblib:** Model serialization and loading.
- **Streamlit:** Interactive web application.
- **Jupyter Notebook:** Data exploration and model development.

---

## Installation and Setup

### 1. Clone the Repository

```
git clone <repository-url>
cd Multilingual_Sentiment_Analysis
```

### 2. Create a Virtual Environment

```
python -m venv venv
```

Activate the environment:

**Linux / macOS:**

```
source venv/bin/activate
```

**Windows:**

```
venv\Scripts\activate
```

### 3. Install Dependencies

```
pip install -r requirements.txt
```

### 4. Download NLTK Resources

```
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords')"
```

---

## Running the Application

From the project's root directory, run:

```
streamlit run app/app.py
```

The Streamlit application will open in your browser.

Users can enter Arabic or English text and receive a sentiment prediction based on the detected language.

---

## Future Improvements

- Improve Arabic sentiment classification, especially for the Neutral class.
- Address class imbalance using suitable sampling techniques.
- Experiment with additional Machine Learning algorithms.
- Expand the datasets to include more domains and text variations.
- Improve model generalization across different types of user-generated text.

---

## Author

Developed as a Machine Learning project focused on multilingual Natural Language Processing and sentiment analysis.
