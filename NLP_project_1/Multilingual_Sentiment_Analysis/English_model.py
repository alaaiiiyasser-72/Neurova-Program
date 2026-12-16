import joblib

from pathlib import Path
from Preprocessing_pipeline import preprocess_english


BASE_DIR = Path(__file__).resolve().parent
MODELS_PATH = BASE_DIR / 'models'

_model_package = None


def load_english_model():

    global _model_package

    if _model_package is None:

        _model_package = joblib.load(
            MODELS_PATH / 'english_sentiment_model.pkl'
        )

    return _model_package


def predict_english_sentiment(text):

    package = load_english_model()

    model = package['model']
    tfidf = package['tfidf']

    processed_text = preprocess_english(text)

    text_vectorized = tfidf.transform([processed_text])

    prediction = model.predict(text_vectorized)[0]

    return prediction