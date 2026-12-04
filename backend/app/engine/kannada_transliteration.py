import re

_KANNADA_LETTER_RE = re.compile(r"[\u0C80-\u0CFF]")

_INDEPENDENT_VOWELS = {
    "ಅ": "a",
    "ಆ": "a",
    "ಇ": "i",
    "ಈ": "i",
    "ಉ": "u",
    "ಊ": "u",
    "ಋ": "ru",
    "ಎ": "e",
    "ಏ": "e",
    "ಐ": "ai",
    "ಒ": "o",
    "ಓ": "o",
    "ಔ": "au",
}

_CONSONANTS = {
    "ಕ": "k",
    "ಖ": "k",
    "ಗ": "g",
    "ಘ": "g",
    "ಙ": "n",
    "ಚ": "c",
    "ಛ": "c",
    "ಜ": "j",
    "ಝ": "j",
    "ಞ": "n",
    "ಟ": "t",
    "ಠ": "t",
    "ಡ": "d",
    "ಢ": "d",
    "ಣ": "n",
    "ತ": "t",
    "ಥ": "t",
    "ದ": "d",
    "ಧ": "d",
    "ನ": "n",
    "ಪ": "p",
    "ಫ": "p",
    "ಬ": "b",
    "ಭ": "b",
    "ಮ": "m",
    "ಯ": "y",
    "ರ": "r",
    "ಲ": "l",
    "ವ": "v",
    "ಶ": "s",
    "ಷ": "s",
    "ಸ": "s",
    "ಹ": "h",
    "ಳ": "l",
    "ೞ": "l",
}

_VOWEL_SIGNS = {
    "ಾ": "a",
    "ಿ": "i",
    "ೀ": "i",
    "ು": "u",
    "ೂ": "u",
    "ೃ": "ru",
    "ೆ": "e",
    "ೇ": "e",
    "ೈ": "ai",
    "ೊ": "o",
    "ೋ": "o",
    "ೌ": "au",
}

_ANUSVARA = "ಂ"
_VISARGA = "ಃ"
_VIRAMA = "್"

# Same phonetic reductions on both sides, so "three" and "tri" compare equal
# and a romanized "haladi" lands on "haladi" from ಹಳದಿ.
_LATIN_REDUCTIONS = (
    (re.compile(r"ph"), "p"),
    (re.compile(r"th"), "t"),
    (re.compile(r"sh"), "s"),
    (re.compile(r"ch"), "c"),
    (re.compile(r"ee"), "i"),
    (re.compile(r"oo"), "u"),
    (re.compile(r"aa"), "a"),
    (re.compile(r"(.)\1+"), r"\1"),
)


def kannada_to_latin(text: str) -> str:
    """Rough phonetic Latin spelling of Kannada text, for cross-script matching only."""
    out: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == _VIRAMA:
            index += 1
            continue
        if char in _INDEPENDENT_VOWELS:
            out.append(_INDEPENDENT_VOWELS[char])
            index += 1
            continue
        if char == _ANUSVARA:
            out.append("n")
            index += 1
            continue
        if char == _VISARGA:
            out.append("h")
            index += 1
            continue
        if char in _CONSONANTS:
            out.append(_CONSONANTS[char])
            following = text[index + 1] if index + 1 < len(text) else ""
            if following == _VIRAMA:
                index += 2
                continue
            if following in _VOWEL_SIGNS:
                out.append(_VOWEL_SIGNS[following])
                index += 2
                continue
            out.append("a")
            index += 1
            continue
        out.append(char.lower() if char.isalpha() else " ")
        index += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()


def latin_phonetic_key(text: str) -> str:
    """Shared comparison key: Kannada and Latin spellings of the same word meet here."""
    latin = kannada_to_latin(text) if _KANNADA_LETTER_RE.search(text) else text.lower()
    latin = re.sub(r"[^a-z\s]", " ", latin)
    latin = re.sub(r"\s+", " ", latin).strip()
    for pattern, replacement in _LATIN_REDUCTIONS:
        latin = pattern.sub(replacement, latin)
    return latin
