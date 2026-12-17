import joblib

from pathlib import Path

from .arabic_model import predict_arabic_sentiment
from .english_model import predict_english_sentiment


BASE_DIR = Path(__file__).resolve().parents[2]
MODELS_PATH = BASE_DIR / 'models'


language_model = joblib.load(
    MODELS_PATH / 'language_detection_model.pkl'
)

language_tfidf = joblib.load(
    MODELS_PATH / 'language_detection_tfidf.pkl'
)


def detect_language(text):

    arabic_chars = sum(
        '\u0600' <= char <= '\u06FF'
        and char.isalpha()
        for char in text
    )

    english_chars = sum(
        char.isascii() and char.isalpha()
        for char in text
    )

    if arabic_chars == 0 and english_chars == 0:
        raise ValueError("Please enter text in Arabic or English.")

    if arabic_chars > english_chars:
        return 'arabic'

    elif english_chars > arabic_chars:
        return 'english'

    raise ValueError("Please enter a review in one language.")


def analyze_sentiment(text):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter a valid review.")

    language = detect_language(text)

    if language == 'arabic':
        sentiment = predict_arabic_sentiment(text)

    else:
        sentiment = predict_english_sentiment(text)

    return {
        'text': text,
        'language': language,
        'sentiment': sentiment
    }


if __name__ == '__main__':

    print("=" * 45)
    print("Multilingual Sentiment Analysis")
    print("=" * 45)

    while True:

        text = input("\nEnter your review (or 'exit' to quit): ")

        if text.lower().strip() == 'exit':
            print("Goodbye!")
            break

        try:

            result = analyze_sentiment(text)

            print("\nDetected Language:", result['language'])
            print("Predicted Sentiment:", result['sentiment'])

        except ValueError as error:
            print("Error:", error)
