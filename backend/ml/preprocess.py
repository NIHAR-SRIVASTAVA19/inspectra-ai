"""Text normalisation shared by training and inference (single implementation)."""
import re

_ASSET_ID = re.compile(r"\basset[-\s]?\d+\b", re.IGNORECASE)
_RACK_ID = re.compile(r"\br-?\d+\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d+(?:[.:]\d+)?")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase; mask asset ids and numbers so identifiers are not a classification signal."""
    text = text.strip().lower()
    text = _ASSET_ID.sub(" assetid ", text)
    text = _RACK_ID.sub(" assetid ", text)
    text = _NUMBER.sub(" num ", text)
    return _SPACES.sub(" ", text).strip()


_WORD = re.compile(r"[^\W\d_]{2,}")


def has_words(text: str) -> bool:
    """False for input such as "???" or "12345", which has nothing to classify."""
    return bool(_WORD.search(text))
