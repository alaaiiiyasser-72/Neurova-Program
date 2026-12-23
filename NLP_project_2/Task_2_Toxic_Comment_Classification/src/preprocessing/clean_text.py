import re
import html


def clean_text(text):

    if not isinstance(text, str):
        return ""

    text = html.unescape(text)

    text = text.lower()

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(r"\n|\r|\t", " ", text)

    text = re.sub(r"[^a-z0-9\s']", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()