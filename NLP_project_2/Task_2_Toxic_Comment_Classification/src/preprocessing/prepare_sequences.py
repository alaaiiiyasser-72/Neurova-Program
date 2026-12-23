import torch
from src.config import MAX_LEN, PAD_IDX, UNK_IDX


def pad_sequences(sequences, max_len=MAX_LEN):

    padded_sequences = []

    for sequence in sequences:

        if len(sequence) == 0:
            sequence = [UNK_IDX]

        sequence = sequence[:max_len]

        sequence = sequence + [PAD_IDX] * (max_len - len(sequence))

        padded_sequences.append(sequence)

    return torch.tensor(padded_sequences, dtype=torch.long)


def prepare_sequences(texts, vocabulary, max_len=MAX_LEN):

    sequences = vocabulary.encode_texts(texts)

    return pad_sequences(sequences, max_len)


def prepare_labels(labels):

    return torch.tensor(labels, dtype=torch.float32)