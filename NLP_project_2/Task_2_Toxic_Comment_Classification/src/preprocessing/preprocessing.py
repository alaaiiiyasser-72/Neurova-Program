from collections import Counter
import json


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

MAX_WORDS = 30000


class Vocabulary:

    def __init__(self, max_words=MAX_WORDS, min_freq=1):

        self.max_words = max_words
        self.min_freq = min_freq

        self.word2idx = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1
        }

        self.idx2word = [PAD_TOKEN, UNK_TOKEN]

    def build_vocab(self, texts):

        word_counts = Counter()

        for text in texts:
            word_counts.update(text.split())

        sorted_words = word_counts.most_common()

        for word, count in sorted_words:

            if count < self.min_freq:
                continue

            if len(self.word2idx) >= self.max_words:
                break

            if word not in self.word2idx:

                self.word2idx[word] = len(self.word2idx)

                self.idx2word.append(word)

        return self

    def encode(self, text):

        tokens = text.split()

        sequence = [
            self.word2idx.get(token, self.word2idx[UNK_TOKEN])
            for token in tokens
        ]

        return sequence

    def encode_texts(self, texts):

        return [
            self.encode(text)
            for text in texts
        ]

    def save(self, path):

        data = {
            "max_words": self.max_words,
            "min_freq": self.min_freq,
            "word2idx": self.word2idx
        }

        with open(path, "w", encoding="utf-8") as file:

            json.dump(data, file, ensure_ascii=False, indent=4)

    @classmethod
    def load(cls, path):

        with open(path, "r", encoding="utf-8") as file:

            data = json.load(file)

        vocab = cls(
            max_words=data["max_words"],
            min_freq=data["min_freq"]
        )

        vocab.word2idx = data["word2idx"]

        vocab.idx2word = [
            word for word, idx in sorted(
                vocab.word2idx.items(),
                key=lambda item: item[1]
            )
        ]

        return vocab

    def __len__(self):

        return len(self.word2idx)


