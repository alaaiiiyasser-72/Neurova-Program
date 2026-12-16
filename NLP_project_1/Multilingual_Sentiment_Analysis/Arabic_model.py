import joblib

from pathlib import Path
from Preprocessing_pipeline import preprocess_arabic


BASE_DIR = Path(__file__).resolve().parent
MODELS_PATH = BASE_DIR / 'models'

_model_package = None


def load_arabic_model():

    global _model_package

    if _model_package is None:

        _model_package = joblib.load(
            MODELS_PATH / 'arabic_sentiment_model.pkl'
        )

    return _model_package


def predict_arabic_sentiment(text):

    package = load_arabic_model()

    model = package['model']
    tfidf = package['tfidf']

    processed_text = preprocess_arabic(text)

    text_vectorized = tfidf.transform([processed_text])

    prediction = model.predict(text_vectorized)[0]

    return prediction