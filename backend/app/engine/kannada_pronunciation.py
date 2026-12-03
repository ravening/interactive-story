import re

from app.engine.kannada_guard import KANNADA_DIGIT_MAP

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


def prepare_kannada_for_tts(
    text: str,
    pronunciation_overrides: dict[str, str] | None = None,
) -> str:
    """
    Normalize Kannada text for natural, clear TTS pronunciation:
    - Convert Kannada/Arabic digits to spoken Kannada words
    - Apply parent pronunciation overrides
    - Replace dashes/quotes with gentle comma pauses
    """
    cleaned = text.translate(KANNADA_DIGIT_MAP).strip()

    if pronunciation_overrides:
        for src, replacement in pronunciation_overrides.items():
            if src and replacement:
                cleaned = cleaned.replace(src, replacement)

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
