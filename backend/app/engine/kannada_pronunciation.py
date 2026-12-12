from dataclasses import dataclass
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
    13: "ಹದಿಮೂರು",
    14: "ಹದಿನಾಲ್ಕು",
    15: "ಹದಿನೈದು",
    16: "ಹದಿನಾರು",
    17: "ಹದಿನೇಳು",
    18: "ಹದಿನೆಂಟು",
    19: "ಹತ್ತೊಂಬತ್ತು",
}

_KANNADA_TENS = {
    2: "ಇಪ್ಪತ್ತು",
    3: "ಮೂವತ್ತು",
    4: "ನಲವತ್ತು",
    5: "ಐವತ್ತು",
    6: "ಅರವತ್ತು",
    7: "ಎಪ್ಪತ್ತು",
    8: "ಎಂಬತ್ತು",
    9: "ತೊಂಬತ್ತು",
}


def number_to_kannada_word(value: int) -> str:
    """Spoken Kannada for a non-negative integer (0–9999 with the usual compounds)."""
    value = abs(int(value))
    if value in _KANNADA_ONES:
        return _KANNADA_ONES[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        if ones == 0:
            return _KANNADA_TENS[tens]
        return f"{_KANNADA_TENS[tens]} {_KANNADA_ONES[ones]}"
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        head = "ನೂರು" if hundreds == 1 else f"{_KANNADA_ONES[hundreds]} ನೂರು"
        return head if rest == 0 else f"{head} {number_to_kannada_word(rest)}"
    if value < 10000:
        thousands, rest = divmod(value, 1000)
        head = "ಸಾವಿರ" if thousands == 1 else f"{_KANNADA_ONES[thousands]} ಸಾವಿರ"
        return head if rest == 0 else f"{head} {number_to_kannada_word(rest)}"
    return " ".join(_KANNADA_ONES.get(int(ch), ch) for ch in str(value))


# Kannada glues case/plural/clitic endings straight onto a stem, so a lexicon
# entry for a name must also fire inside its inflected forms (ಟ್ವಿ → ಟ್ವಿಯನ್ನು).
# Only these endings count: a stem followed by anything else (ಟ್ವಿ + ಂಕಲ್ in
# ಟ್ವಿಂಕಲ್) is a different word and is left alone. Longest first so the regex
# prefers the full ending (ಗಳನ್ನು) over its tail (ನ್ನು).
_LEXICON_SUFFIXES = (
    "ಗಳನ್ನು", "ಗಳಿಗೆ", "ಗಳಲ್ಲಿ", "ಗಳಿಂದ", "ಗಳೂ",
    "ಯುತ್ತಿದ್ದಳು", "ಯುತ್ತಿದ್ದ", "ಯುತ್ತಿದೆ", "ಯುತ್ತೆ",
    "ತ್ತಿದ್ದಳು", "ತ್ತಿದ್ದ", "ತ್ತಿದೆ", "ತ್ತೆ", "ತ್ತಾ", "ತ್ತು", "ತ್ತ",
    "ವುದನ್ನು", "ವನ್ನು", "ಯನ್ನು", "ಅನ್ನು", "ನ್ನು",
    "ಗಾಗಿ", "ಕ್ಕಾಗಿ", "ಯಿಂದ", "ಇಂದ", "ನಿಂದ",
    "ಅಲ್ಲಿ", "ನಲ್ಲಿ", "ಗೂ", "ಕ್ಕೂ", "ಯೂ", "ಊ", "ಗೆ", "ಕ್ಕೆ",
    "ನಿಗೆ", "ನಗೆ", "ವುದು", "ವನು", "ವಳು", "ವರು", "ವ",
    "ದನು", "ದಳು", "ದರು", "ದಿತು", "ದಿದಿ", "ದವು", "ದ",
    "ಗಳು", "ಯ", "ಿನ",
)
_LEXICON_SUFFIX_RE = "|".join(re.escape(suffix) for suffix in _LEXICON_SUFFIXES)


def apply_tts_lexicon(text: str, lexicon: dict[str, str] | None) -> str:
    """
    Replace whole Kannada tokens, including their inflected forms.

    A lexicon entry matches at a word start when what follows it is either a
    word boundary or one of the approved Kannada endings in
    ``_LEXICON_SUFFIXES`` (case, plural, clitic, verb endings), so ``ಟ್ವಿ``
    rewrites in ``ಟ್ವಿ ಬಂತು`` and ``ಟ್ವಿಯನ್ನು ಕರೆ`` but never inside
    ``ಟ್ವಿಂಕಲ್``. Longer keys win first, so a phrase entry beats its own
    component words.
    """
    if not lexicon:
        return text
    for source, replacement in sorted(lexicon.items(), key=lambda item: len(item[0]), reverse=True):
        if not source or not replacement:
            continue
        pattern = re.compile(
            rf"(?<![{_KANNADA_RUN}]){re.escape(source)}"
            rf"(?=(?:{_LEXICON_SUFFIX_RE})?(?![{_KANNADA_RUN}]))"
        )
        text = pattern.sub(replacement, text)
    return text


@dataclass(frozen=True)
class SentenceSegment:
    """One sentence of prepared text plus the terminator that ended it."""

    text: str
    terminator: str = ""  # ".", "!", "?", "..." or "" for a trailing fragment


# Output pause (seconds) the renderer inserts after each terminator. The TTS
# models place their own pause at "." and VITS samples that duration, so the
# same line renders with a long gap one time and almost none the next. The
# renderer therefore renders sentence by sentence and joins them with these
# fixed silences instead of trusting the model.
SEGMENT_PAUSE_SECONDS = {".": 0.45, "!": 0.50, "?": 0.50, "...": 0.80, "": 0.0}

_SENTENCE_RE = re.compile(r"[^.!?…]+(?:\.\.\.|[.!?…])?|[^.!?…]+$")


def split_sentences(text: str) -> list[SentenceSegment]:
    """Split prepared text into sentences, keeping each terminator attached.

    Ellipsis is one terminator (``ಒಂದು... ಎರಡು...`` counts twice, not six
    times). Whitespace between sentences is dropped; inside a sentence it is
    collapsed to single spaces.
    """
    segments: list[SentenceSegment] = []
    for match in _SENTENCE_RE.finditer(text):
        raw = match.group(0).strip()
        if not raw:
            continue
        terminator = ""
        body = raw
        if raw.endswith("..."):
            terminator, body = "...", raw[:-3]
        elif raw[-1] in ".!?…":
            terminator, body = ("." if raw[-1] == "…" else raw[-1]), raw[:-1]
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            segments.append(SentenceSegment(text=body + terminator, terminator=terminator))
    return segments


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

    # Clean punctuation so VITS/TTS pauses smoothly rather than stumbling.
    # "..." is deliberately kept: the renderer splits on it and inserts a long
    # fixed pause (counting beats live on it), which a comma would erase.
    cleaned = cleaned.replace("—", ", ").replace("–", ", ")
    cleaned = cleaned.replace("'", "").replace('"', "").replace("‘", "").replace("’", "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r"\s+([,.!?])", r"\1", cleaned)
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
