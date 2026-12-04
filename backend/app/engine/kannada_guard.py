import re

# Kannada Unicode block: U+0C80 to U+0CFF
_NON_KANNADA_LETTER_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u0900-\u097F\u0B80-\u0BFF\u0C00-\u0C7F\u0D00-\u0D7F]")
_WHITESPACE_RE = re.compile(r"\s+")

KANNADA_DIGIT_MAP = str.maketrans("೦೧೨೩೪೫೬೭೮೯", "0123456789")

KANNADA_NUMBER_WORDS: dict[str, str] = {
    "ಸೊನ್ನೆ": "0",
    "ಒಂದು": "1",
    "ಎರಡು": "2",
    "ಮೂರು": "3",
    "ನಾಲ್ಕು": "4",
    "ಐದು": "5",
    "ಆರು": "6",
    "ಏಳು": "7",
    "ಎಂಟು": "8",
    "ಒಂಬತ್ತು": "9",
    "ಹತ್ತು": "10",
}

# Children answer counting questions in English just as often as in Kannada.
ENGLISH_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


class KannadaLanguageViolation(ValueError):
    """Raised when narrator output contains non-Kannada alphabetic scripts."""


def contains_non_kannada_script(text: str) -> bool:
    """Return True if text contains Latin or other non-Kannada letters."""
    return bool(_NON_KANNADA_LETTER_RE.search(text))


def ensure_kannada_only(text: str) -> str:
    """Validate that narrator/child-facing spoken text is strictly in Kannada script."""
    if not text or not text.strip():
        raise KannadaLanguageViolation("Spoken Kannada text cannot be empty")
    if contains_non_kannada_script(text):
        raise KannadaLanguageViolation(f"Non-Kannada script detected in spoken text: {text!r}")
    return text.strip()


def normalize_kannada_text(text: str) -> str:
    """Normalize whitespace, punctuation, and Kannada numerals for tolerant matching."""
    cleaned = text.translate(KANNADA_DIGIT_MAP).lower().strip()
    cleaned = re.sub(r"[^\w\s\u0C80-\u0CFF]", " ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_kannada_numbers(text: str) -> str:
    """Replace Kannada and English number words and digits with normalized Arabic numerals."""
    normalized = normalize_kannada_text(text)
    tokens = normalized.split()
    mapped = [
        ENGLISH_NUMBER_WORDS.get(tok, KANNADA_NUMBER_WORDS.get(tok, tok))
        for tok in tokens
    ]
    return " ".join(mapped)
