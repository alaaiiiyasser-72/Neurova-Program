import pandas as pd
import torch

from pathlib import Path
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from src.preprocessing.preprocessing import Vocabulary
from src.preprocessing.prepare_sequences import (
    prepare_sequences,
    prepare_labels
)


project_root = Path(__file__).resolve().parents[2]

processed_path = project_root / "data" / "processed"

train_path = processed_path / "train_processed.csv"
test_path = processed_path / "test_processed.csv"


LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]


def prepare_data():

    train_df = pd.read_csv(train_path)
    kaggle_test_df = pd.read_csv(test_path)

    train_df["cleaned_text"] = train_df["cleaned_text"].fillna("")
    kaggle_test_df["cleaned_text"] = kaggle_test_df["cleaned_text"].fillna("")

    X = train_df["cleaned_text"].tolist()
    y = train_df[LABEL_COLUMNS].values

    # Split 90% training pool and 10% test
    splitter_test = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=0.1,
        random_state=42
    )

    train_val_idx, test_idx = next(
        splitter_test.split(X, y)
    )

    # Split remaining data into 80% train and 10% validation
    X_train_val = [X[i] for i in train_val_idx]
    y_train_val = y[train_val_idx]

    splitter_val = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=1/9,
        random_state=42
    )

    train_idx, val_idx = next(
        splitter_val.split(X_train_val, y_train_val)
    )

    train_data = train_df.iloc[train_val_idx].iloc[train_idx].reset_index(drop=True)
    val_data = train_df.iloc[train_val_idx].iloc[val_idx].reset_index(drop=True)
    test_data = train_df.iloc[test_idx].reset_index(drop=True)

    # Prepare texts
    train_texts = train_data["cleaned_text"].tolist()
    val_texts = val_data["cleaned_text"].tolist()
    test_texts = test_data["cleaned_text"].tolist()
    kaggle_test_texts = kaggle_test_df["cleaned_text"].tolist()

    # Build vocabulary using training data only
    vocabulary = Vocabulary(max_words=30000)
    vocabulary.build_vocab(train_texts)

    # Convert texts into sequences
    X_train = prepare_sequences(train_texts, vocabulary)
    X_val = prepare_sequences(val_texts, vocabulary)
    X_test = prepare_sequences(test_texts, vocabulary)
    X_kaggle_test = prepare_sequences(kaggle_test_texts, vocabulary)

    # Prepare labels
    y_train = prepare_labels(train_data[LABEL_COLUMNS].values)
    y_val = prepare_labels(val_data[LABEL_COLUMNS].values)
    y_test = prepare_labels(test_data[LABEL_COLUMNS].values)

    # Save vocabulary
    vocabulary.save(processed_path / "vocabulary.json")

    # Save features
    torch.save(X_train, processed_path / "X_train.pt")
    torch.save(X_val, processed_path / "X_val.pt")
    torch.save(X_test, processed_path / "X_test.pt")
    torch.save(X_kaggle_test, processed_path / "X_kaggle_test.pt")

    # Save labels
    torch.save(y_train, processed_path / "y_train.pt")
    torch.save(y_val, processed_path / "y_val.pt")
    torch.save(y_test, processed_path / "y_test.pt")

    # Save IDs
    train_data[["id"]].to_csv(
        processed_path / "train_ids.csv",
        index=False
    )

    val_data[["id"]].to_csv(
        processed_path / "val_ids.csv",
        index=False
    )

    test_data[["id"]].to_csv(
        processed_path / "eval_test_ids.csv",
        index=False
    )

    kaggle_test_df[["id"]].to_csv(
        processed_path / "kaggle_test_ids.csv",
        index=False
    )

    # Display results
    print("\nData preparation completed successfully!")

    print("\nDataset shapes:")
    print("Training:", X_train.shape, y_train.shape)
    print("Validation:", X_val.shape, y_val.shape)
    print("Evaluation Test:", X_test.shape, y_test.shape)
    print("Kaggle Test:", X_kaggle_test.shape)

    print("\nVocabulary size:", len(vocabulary))

    print("\nLabel distribution:")
    for label in LABEL_COLUMNS:
        print(
            f"{label}: "
            f"Train={int(train_data[label].sum())}, "
            f"Validation={int(val_data[label].sum())}, "
            f"Test={int(test_data[label].sum())}"
        )


if __name__ == "__main__":
    prepare_data()
