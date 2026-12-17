import re
import demoji
import string

from nltk import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, ISRIStemmer
from nltk.tokenize import RegexpTokenizer


arabic_tokenizer = RegexpTokenizer(r'[ء-ي]+')

arabic_stemmer = ISRIStemmer()
english_stemmer = SnowballStemmer('english')

english_stopwords = set(stopwords.words('english'))

negation_words = {'no', 'not', 'nor', "n't"}

english_stopwords = english_stopwords - negation_words

english_punctuation = set(string.punctuation)


def preprocess_english(text):

    text = str(text).lower()

    text = re.sub(r'<.*?>', ' ', text)
    text = re.sub(r'http\S+|www\S+', ' ', text)

    text = demoji.replace(text, ' ')

    tokens = word_tokenize(text)

    processed_tokens = [
        english_stemmer.stem(word)
        for word in tokens
        if word not in english_stopwords
        and word not in english_punctuation
        and not word.isdigit()
    ]

    return " ".join(processed_tokens)


def preprocess_arabic(text):

    text = str(text)

    text = demoji.replace(text, ' ')

    text = re.sub(r'[ًٌٍَُِّْٰ]', '', text)

    text = text.replace('ـ', '')

    text = re.sub(r'[أإآٱ]', 'ا', text)

    text = text.replace('ى', 'ي')

    text = re.sub(r'[^ء-ي\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text).strip()

    tokens = arabic_tokenizer.tokenize(text)

    processed_tokens = [
        arabic_stemmer.stem(token)
        for token in tokens
    ]

    return " ".join(processed_tokens)