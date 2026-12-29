import re
import unicodedata
from typing import Iterable, List

import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import TweetTokenizer


SLANG = {
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "ty": "thank you",
    "wont": "will not",
    "cant": "can not",
    "dont": "do not",
    "didnt": "did not",
    "isnt": "is not",
    "wasnt": "was not",
    "havent": "have not",
    "hasnt": "has not",
    "couldnt": "could not",
    "shouldnt": "should not",
    "wouldnt": "would not",
    "rebook": "rebook",
    "rebooked": "rebook",
}

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
MENTION_RE = re.compile(r"(?<!\w)@\w+")
HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
ELONGATED_RE = re.compile(r"(.)\1{2,}")
LEMMATIZER = WordNetLemmatizer()
STOP_WORDS = None


def ensure_nltk_resources() -> None:
    for package, resource in (
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
    ):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


def preprocess(text: str, remove_stopwords: bool = False) -> str:
    """Clean one noisy social-media tweet while preserving sentiment markers."""
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text).lower()
    text = URL_RE.sub(" <URL> ", text)
    text = MENTION_RE.sub(" <USER> ", text)
    text = HASHTAG_RE.sub(lambda match: " " + " ".join(
        re.sub(r"([a-z])([A-Z])", r"\1 \2", match.group(1)).split("_")
    ) + " ", text)
    text = emoji.replace_emoji(text, replace=" ")

    contractions = {
        "won't": "will not",
        "can't": "can not",
        "don't": "do not",
        "didn't": "did not",
        "isn't": "is not",
        "wasn't": "was not",
        "haven't": "have not",
        "hasn't": "has not",
        "couldn't": "could not",
        "shouldn't": "should not",
        "wouldn't": "would not",
        "i'm": "i am",
        "you're": "you are",
        "it's": "it is",
        "we're": "we are",
    }
    for source, target in contractions.items():
        text = text.replace(source, target)

    text = ELONGATED_RE.sub(lambda match: match.group(1) * 2, text)

    tokens = TweetTokenizer(preserve_case=False, reduce_len=True).tokenize(text)
    tokens = [SLANG.get(token, token) for token in tokens]

    if remove_stopwords:
        global STOP_WORDS
        if STOP_WORDS is None:
            STOP_WORDS = set(stopwords.words("english"))
            STOP_WORDS.difference_update({"not", "no", "nor", "never"})
        stop_words = STOP_WORDS
        tokens = [token for token in tokens if token not in stop_words]

    tokens = [LEMMATIZER.lemmatize(token) for token in tokens]
    return " ".join(token for token in tokens if token)


def clean_corpus(texts: Iterable[str], remove_stopwords: bool = False) -> List[str]:
    ensure_nltk_resources()
    return [preprocess(text, remove_stopwords=remove_stopwords) for text in texts]
