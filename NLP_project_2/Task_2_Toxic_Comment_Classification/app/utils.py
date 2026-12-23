import torch
import numpy as np

from src.config import (
    EMBED_DIM,
    HIDDEN_SIZE,
    NUM_LAYERS,
    NUM_CLASSES,
    MAX_LEN,
    MODEL_DIR,
    VOCAB_PATH,
    LABEL_COLUMNS,
    DEVICE
)

from src.models.lstm_model import LSTM
from src.preprocessing.clean_text import clean_text
from src.preprocessing.preprocessing import Vocabulary
from src.preprocessing.prepare_sequences import prepare_sequences


def load_model():

    vocabulary = Vocabulary.load(VOCAB_PATH)

    model = LSTM(
        vocab_size=len(vocabulary),
        embed_dim=EMBED_DIM,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        output_size=NUM_CLASSES
    )

    model.load_state_dict(
        torch.load(
            MODEL_DIR / "best_lstm_model.pth",
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.to(DEVICE)
    model.eval()

    thresholds = np.load(
        MODEL_DIR / "lstm_thresholds.npy"
    )

    return model, vocabulary, thresholds, DEVICE


def predict_comment(text, model, vocabulary, thresholds, device):

    cleaned_text = clean_text(text)

    X = prepare_sequences(
        [cleaned_text],
        vocabulary,
        MAX_LEN
    ).to(device)

    with torch.no_grad():

        outputs = model(X)

        probabilities = torch.sigmoid(
            outputs
        ).cpu().numpy()[0]

    predictions = probabilities >= thresholds

    results = []

    for label, probability, prediction in zip(
        LABEL_COLUMNS,
        probabilities,
        predictions
    ):

        results.append({
            "label": label,
            "prediction": "Detected" if prediction else "Not Detected",
            "confidence": float(
                probability if prediction else 1 - probability
            )
        })

    return results
