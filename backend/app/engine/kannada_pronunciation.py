import re

from app.engine.kannada_guard import KANNADA_DIGIT_MAP

_KANNADA_RUN = "\u0C80-\u0CFF"

_KANNADA_ONES = {
    0: "ಸೊನ್ನೆ",
    1: "ಒಂದು",
    2: "ಎರಡು",
    3: "ಮೂರು",
    4: "ನಾಲ್ಕು",
    5: "ಐದು",
    6: "ಆರು",
    7: "ಏಳು",
    8: "ಎಂಟು",
    9: "ಒಂಬತ್ತು",
    10: "ಹತ್ತು",
    11: "ಹನ್ನೊಂದು",
    12: "ಹನ್ನೆರಡು",
    15: "ಹದಿನೈದು",
    20: "ಇಪ್ಪತ್ತು",
    30: "ಮೂವತ್ತು",
}


def number_to_kannada_word(value: int) -> str:
    if value in _KANNADA_ONES:
        return _KANNADA_ONES[value]
    return " ".join(_KANNADA_ONES.get(int(ch), ch) for ch in str(value))


def apply_tts_lexicon(text: str, lexicon: dict[str, str] | None) -> str:
    """
    Replace whole Kannada tokens only.

    A lexicon entry matches when it is not glued to other Kannada letters, so
    ``ಟ್ವಿ`` rewrites in ``ಟ್ವಿ ಬಂತು`` but never inside ``ಟ್ವಿಂಕಲ್``.
    Longer keys win first, so a phrase entry beats its own component words.
    """
    if not lexicon:
        return text
    for source, replacement in sorted(lexicon.items(), key=lambda item: len(item[0]), reverse=True):
        if not source or not replacement:
            continue
        pattern = re.compile(rf"(?<![{_KANNADA_RUN}]){re.escape(source)}(?![{_KANNADA_RUN}])")
        text = pattern.sub(replacement, text)
    return text


def prepare_kannada_for_tts(
    text: str,
    pronunciation_overrides: dict[str, str] | None = None,
    story_lexicon: dict[str, str] | None = None,
) -> str:
    """
    Normalize Kannada text for natural, clear TTS pronunciation:
    - Convert Kannada/Arabic digits to spoken Kannada words
    - Apply the story pronunciation lexicon, then parent overrides (parent wins)
    - Replace dashes/quotes with gentle comma pauses
    """
    cleaned = text.translate(KANNADA_DIGIT_MAP).strip()
    cleaned = apply_tts_lexicon(cleaned, story_lexicon)
    cleaned = apply_tts_lexicon(cleaned, pronunciation_overrides)

    # Convert standalone numbers into spoken Kannada words
    def _replace_digits(match: re.Match[str]) -> str:
        num = int(match.group(0))
        return number_to_kannada_word(num)

    cleaned = re.sub(r"\b\d+\b", _replace_digits, cleaned)

    # Clean punctuation so VITS/TTS pauses smoothly rather than stumbling
    cleaned = cleaned.replace("—", ", ").replace("–", ", ").replace("...", ", ")
    cleaned = cleaned.replace("'", "").replace('"', "").replace("‘", "").replace("’", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# The single-speaker mms-tts-kan model stumbles on aspirated consonants, clustered
# consonants and short vowels. These rewrites are not spelling corrections, they are
# phonetic respellings that the model reads the way a child expects to hear the word.
_DEASPIRATE = str.maketrans(
    {
        "ಖ": "ಕ",
        "ಘ": "ಗ",
        "ಛ": "ಚ",
        "ಝ": "ಜ",
        "ಠ": "ಟ",
        "ಢ": "ಡ",
        "ಥ": "ತ",
        "ಧ": "ದ",
        "ಫ": "ಪ",
        "ಭ": "ಬ",
        "ಶ": "ಸ",
        "ಷ": "ಸ",
        "ಣ": "ನ",
    }
)

_LENGTHEN = str.maketrans({"ಿ": "ೀ", "ು": "ೂ", "ೆ": "ೇ", "ೊ": "ೋ"})

_VIRAMA_RE = re.compile(r"್([\u0C80-\u0CFF])")


def pronunciation_candidates(word: str) -> list[str]:
    """Three respellings to audition in the parent pronunciation lab.

    Each one is a different guess at why the model misreads the word: a short vowel,
    an aspirated consonant, or a consonant cluster. The parent listens and picks.
    """
    base = word.strip()
    if not base:
        return []

    candidates = [
        base.translate(_DEASPIRATE),
        base.translate(_LENGTHEN),
        _VIRAMA_RE.sub(r"ು\1", base),
    ]

    seen: list[str] = []
    for candidate in candidates:
        if candidate and candidate != base and candidate not in seen:
            seen.append(candidate)
    return seen
