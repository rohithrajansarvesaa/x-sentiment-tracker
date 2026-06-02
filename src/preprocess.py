
import re
from typing import List

import nltk
from nltk.stem import WordNetLemmatizer

# Minimal fallback stopword list used when NLTK corpora are unavailable.
DEFAULT_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "is",
    "are",
    "was",
    "were",
    "in",
    "on",
    "at",
    "to",
    "of",
    "for",
    "with",
    "that",
    "this",
    "it",
    "as",
    "be",
    "by",
    "from",
    "i",
    "you",
    "he",
    "she",
    "they",
    "we",
}


_STOPWORDS = None
_LEMMATIZER = None
_HAS_PUNKT = False


def _ensure_resources():
    """Try to load NLTK resources; if unavailable, fall back to minimal implementations.

    This avoids calling `nltk.download()` at runtime (which can fail due to SSL
    certificate issues). If corpora are missing, we use `DEFAULT_STOPWORDS`, a
    simple regex tokenizer, and a no-op lemmatizer.
    """
    global _STOPWORDS, _LEMMATIZER, _HAS_PUNKT
    if _STOPWORDS is not None:
        return

    # Try to load stopwords and WordNet lemmatizer. Fall back on minimal options.
    try:
        from nltk.corpus import stopwords

        _STOPWORDS = set(stopwords.words("english"))
    except Exception:
        _STOPWORDS = DEFAULT_STOPWORDS

    try:
        _LEMMATIZER = WordNetLemmatizer()
        # quick check whether wordnet data exists
        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            # WordNet data missing — use a no-op lemmatizer
            class _NoopLemmatizer:
                def lemmatize(self, w):
                    return w

            _LEMMATIZER = _NoopLemmatizer()
    except Exception:
        class _NoopLemmatizer:
            def lemmatize(self, w):
                return w

        _LEMMATIZER = _NoopLemmatizer()

    # Check whether punkt tokenizer is available
    try:
        nltk.data.find("tokenizers/punkt")
        _HAS_PUNKT = True
    except Exception:
        _HAS_PUNKT = False


def _tokenize(text: str) -> List[str]:
    if _HAS_PUNKT:
        try:
            from nltk.tokenize import word_tokenize

            return word_tokenize(text)
        except Exception:
            pass
    # simple regex tokenizer (letters only)
    return re.findall(r"[a-z]+", text)


def clean_text(text: str) -> str:
    """Clean tweet text: remove urls, mentions, html, hashtags (strip #), punctuation,
    tokenize, remove stopwords, and lemmatize. Returns a cleaned string suitable
    for vectorization.
    """
    if not isinstance(text, str):
        return ""
    _ensure_resources()
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = _tokenize(text)
    tokens = [t for t in tokens if t not in _STOPWORDS and t.isalpha()]
    tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def batch_clean(texts: List[str]) -> List[str]:
    _ensure_resources()
    return [clean_text(t) for t in texts]

