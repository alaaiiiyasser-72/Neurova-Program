# Multilingual Sentiment Analysis

A Machine Learning project that performs sentiment analysis on Arabic and English text reviews. The system automatically identifies the input language and predicts its sentiment using language-specific classification models.

The project combines Natural Language Processing (NLP) techniques with traditional Machine Learning algorithms to classify customer and movie reviews.

## Project Overview

This project aims to build a multilingual sentiment analysis system capable of processing Arabic and English text.

Given a user review, the system:

1. Identifies whether the input text is Arabic or English.
2. Applies the appropriate language-specific text preprocessing pipeline.
3. Extracts text features using TF-IDF.
4. Uses the corresponding trained classification model.
5. Returns the predicted sentiment.

The system supports three sentiment classes for Arabic reviews and two sentiment classes for English reviews.

## Features

- Arabic and English sentiment analysis.
- Automatic language identification.
- Separate sentiment classification models for each language.
- Language-specific text preprocessing.
- TF-IDF feature extraction.
- Model persistence using Joblib.
- Interactive command-line interface.
- Streamlit web application.

## Project Structure

```text
Multilingual_Sentiment_Analysis/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   ├── arabic_company_reviews.csv
│   │   └── english_movie_reviews.csv
│   │
│   └── processed/
│       ├── cleaned_arabic_reviews.csv
│       └── cleaned_english_reviews.csv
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
├── src/
│   └── sentiment_analysis/
│       ├── __init__.py
│       ├── arabic_model.py
│       ├── cleaning.py
│       ├── english_model.py
│       ├── main.py
│       └── preprocessing.py
│
├── requirements.txt
└── README.md
```

## Technologies Used

- **Python** – Main programming language.
- **Pandas & NumPy** – Data manipulation and analysis.
- **Scikit-learn** – Machine Learning algorithms and evaluation.
- **NLTK** – Natural Language Processing and text processing.
- **TF-IDF** – Text feature extraction.
- **Joblib** – Saving and loading trained models.
- **Streamlit** – Interactive web application.
- **Jupyter Notebook** – Data exploration and model development.

## Datasets

The project uses two datasets:

### 1. Arabic Company Reviews

- Contains Arabic customer reviews.
- Sentiment classes:
  - Positive
  - Negative
  - Neutral

### 2. English Movie Reviews

- Contains English movie reviews.
- Sentiment classes:
  - Positive
  - Negative

Both datasets undergo cleaning and preprocessing before being used for model training.

## NLP Pipeline

The project follows these steps:

1. Data Collection
2. Exploratory Data Analysis (EDA)
3. Data Cleaning
4. Text Preprocessing
5. Feature Extraction using TF-IDF
6. Model Training
7. Model Evaluation
8. Model Saving
9. Sentiment Prediction

### Text Preprocessing

Different preprocessing pipelines are implemented to handle the characteristics of Arabic and English text.

**Arabic Text:**

- Removing emojis.
- Removing Arabic diacritics.
- Normalizing Arabic characters.
- Removing unnecessary characters.
- Tokenization.
- Stemming using ISRI Stemmer.

**English Text:**

- Lowercasing.
- Removing HTML tags and URLs.
- Removing emojis.
- Tokenization.
- Stopword removal while preserving negation words.
- Stemming using Snowball Stemmer.

## Models & Algorithms

The system uses separate classification models for Arabic and English sentiment analysis.

- Arabic Sentiment Classification Model.
- English Sentiment Classification Model.
- TF-IDF feature extraction for text representation.

The trained sentiment models and their corresponding TF-IDF vectorizers are saved using Joblib.

A separate Language Detection model and TF-IDF vectorizer are also trained and saved.

**Language Identification Note:**

The current prediction pipeline identifies the input language using Arabic and English character counts. The separately trained language detection model has not yet been integrated into the main prediction pipeline.

## Model Evaluation

Both sentiment classification models were evaluated using their respective test sets.

The evaluation process includes:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion Matrix
- Classification Report

### 1. Arabic Sentiment Model

**Test Set Performance**

| Metric | Score |
|---|---:|
| Accuracy | 82.18% |
| Macro Precision | 62.27% |
| Macro Recall | 61.54% |
| Macro F1-score | 61.83% |

**Classification Report**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.81 | 0.81 | 0.81 | 2,790 |
| Neutral | 0.19 | 0.15 | 0.17 | 383 |
| Positive | 0.87 | 0.88 | 0.88 | 4,638 |
| **Accuracy** | | | **0.82** | **7,811** |
| Macro Avg | 0.62 | 0.62 | 0.62 | 7,811 |
| Weighted Avg | 0.82 | 0.82 | 0.82 | 7,811 |

**Observations:**

- The model performs well in identifying positive and negative reviews.
- The Positive class achieves the highest F1-score (0.88).
- The Neutral class has significantly lower performance, with an F1-score of 0.17.
- This indicates that the model struggles to distinguish neutral reviews, which may be related to class imbalance and the characteristics of neutral text.

### 2. English Sentiment Model

**Test Set Performance**

| Metric | Score |
|---|---:|
| Accuracy | 89.22% |
| Macro Precision | 89.22% |
| Macro Recall | 89.22% |
| Macro F1-score | 89.22% |

**Classification Report**

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.90 | 0.89 | 0.89 | 2,486 |
| Positive | 0.89 | 0.90 | 0.89 | 2,495 |
| **Accuracy** | | | **0.89** | **4,981** |
| Macro Avg | 0.89 | 0.89 | 0.89 | 4,981 |
| Weighted Avg | 0.89 | 0.89 | 0.89 | 4,981 |

**Observations:**

- The model achieves 89.22% accuracy on the test set.
- Performance is balanced across positive and negative classes.
- Both classes achieve an F1-score of approximately 0.89.

### Model Performance Comparison

| Metric | Arabic Model | English Model |
|---|---:|---:|
| Accuracy | 82.18% | 89.22% |
| Macro Precision | 62.27% | 89.22% |
| Macro Recall | 61.54% | 89.22% |
| Macro F1-score | 61.83% | 89.22% |

**Overall Analysis:**

The English model demonstrates more balanced classification performance across its sentiment classes.

Although the Arabic model achieves 82.18% accuracy, its macro F1-score is lower due to its difficulty identifying neutral reviews.

These results highlight the challenges of multilingual sentiment analysis, particularly when handling different language characteristics and imbalanced sentiment classes.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/alaaiiiyasser-72/Multilingual_Sentiment_Analysis.git
```

### 2. Navigate to the Project Directory

```bash
cd Multilingual_Sentiment_Analysis
```

### 3. Create a Conda Environment

```bash
conda create -n multilingual-nlp python=3.11
```

### 4. Activate the Environment

```bash
conda activate multilingual-nlp
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Command-Line Interface

Run the main module:

```bash
python -m src.sentiment_analysis.main
```

Enter an Arabic or English review, and the system will automatically identify its language and predict its sentiment.

**Example:**

```text
Enter your review (or 'exit' to quit):
This product is amazing and I really love it

Detected Language: english
Predicted Sentiment: positive
```

### 2. Streamlit Application

Run the Streamlit application:

```bash
PYTHONPATH=. streamlit run app/app.py
```

The application provides an interactive interface for submitting reviews and viewing sentiment predictions.

## Future Improvements

- Integrate the trained language detection model into the main prediction pipeline.
- Improve Arabic neutral sentiment classification.
- Address class imbalance using appropriate sampling techniques.
- Perform hyperparameter tuning to improve model performance.
- Experiment with advanced NLP architectures such as BERT and AraBERT.
- Explore multilingual transformer models.
- Support additional languages.
- Deploy the application for public access.

## Author

**Alaa Yasser*

Computer Science Student | Artificial Intelligence

GitHub: [alaaiiiyasser-72](https://github.com/alaaiiiyasser-72)
