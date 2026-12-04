from dataclasses import dataclass
from enum import Enum
import re
from rapidfuzz import fuzz

from app.engine.kannada_guard import normalize_kannada_numbers, normalize_kannada_text
from app.engine.kannada_transliteration import latin_phonetic_key
from app.models.story import BeatDefinition, BeatType, LocaleBundle

_KANNADA_IN_TEXT_RE = re.compile(r"[\u0C80-\u0CFF]")


class IntentType(str, Enum):
    SAFETY_CONCERN = "safety_concern"
    REPEAT_REQUEST = "repeat_request"
    HELP_REQUEST = "help_request"
    PAUSE_REQUEST = "pause_request"
    AFFIRMATIVE = "affirmative"
    NEGATIVE = "negative"
    BEAT_CHOICE = "beat_choice"
    BEAT_COUNT = "beat_count"
    BEAT_SOUND_OR_ACTION = "beat_sound_or_action"
    BEAT_SPEECH_MATCH = "beat_speech_match"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class IntentResult:
    intent: IntentType
    matched: bool
    matched_branch: str | None = None
    extracted_value: str | None = None
    confidence: float = 0.0
    normalized_text: str = ""
    explanation: str = ""


_ASPIRATION_AND_VOWEL_MAP = str.maketrans({
    "ೀ": "ಿ",
    "ೂ": "ು",
    "ೇ": "ೆ",
    "ೋ": "ೊ",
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
})


def kannada_phonetic_key(text: str) -> str:
    """Produce a tolerant Kannada phonetic key for child speech & ASR variations."""
    norm = normalize_kannada_text(text).translate(_ASPIRATION_AND_VOWEL_MAP)
    # Remove duplicate virama+consonant gemination or trailing 'ು' softening for short words
    norm = re.sub(r"್(.)\1", r"್\1", norm)
    tokens = []
    for tok in norm.split():
        if len(tok) >= 4 and tok.endswith("ು"):
            tok = tok[:-1]
        tokens.append(tok)
    return " ".join(tokens)


_SAFETY_PHRASES = [
    "ಭಯ",
    "ಭಯವಾಗ್ತಿದೆ",
    "ನೋವು",
    "ಅಮ್ಮ ಬೇಕು",
    "ಅಪ್ಪ ಬೇಕು",
    "ಹೊಡೆ",
    "ಕಾಪಾಡು",
    "ರಕ್ಷಿಸಿ",
]

_REPEAT_PHRASES = [
    "ಮತ್ತೆ ಹೇಳು",
    "ಮತ್ತೆ ಹೇಳಿ",
    "ಕೇಳಿಸಲಿಲ್ಲ",
    "ಇನ್ನೊಮ್ಮೆ",
    "ಏನು ಹೇಳಿದಿ",
    "ಮತ್ತೊಂದು ಸಲ",
]

_HELP_PHRASES = [
    "ಸಹಾಯ",
    "ಗೊತ್ತಿಲ್ಲ",
    "ಗೊತ್ತಾಗ್ತಿಲ್ಲ",
    "ಗೊತ್ತಾಗಲಿಲ್ಲ",
    "ಹೇಗೆ",
    "ಹಿಂಟ್",
]

_PAUSE_PHRASES = [
    "ನಿಲ್ಲು",
    "ನಿಲ್ಲಿಸಿ",
    "ಬ್ರೇಕ್",
    "ಸ್ವಲ್ಪ ತಡಿ",
    "ಆಮೇಲೆ",
]

# English equivalents use exact token matching, never fuzzy: a fuzzy "hoot" must
# not be mistaken for "hurt" on a safety check.
_SAFETY_WORDS_EN = ["scared", "afraid", "hurt", "pain", "mom", "dad"]
_REPEAT_WORDS_EN = ["repeat", "again", "say again", "pardon"]
_HELP_WORDS_EN = ["help", "hint", "i dont know", "dont know", "not sure"]
_PAUSE_WORDS_EN = ["stop", "pause", "wait"]
_NEGATIVE_WORDS_EN = ["no", "nope", "never"]
_AFFIRMATIVE_WORDS_EN = ["yes", "yeah", "ok", "okay", "sure"]

_AFFIRMATIVE_PHRASES = ["ಹೌದು", "ಹೂಂ", "ಸರಿ", "ಓಕೆ", "ಖಂಡಿತ", "ಮಾಡೋಣ"]
_NEGATIVE_PHRASES = ["ಇಲ್ಲ", "ಬೇಡ", "ಆಗಲ್ಲ"]


def _phrase_score(cand_norm: str, cand_phon: str, cand_lat: str, pattern: str) -> float:
    pat_norm = normalize_kannada_text(pattern)
    pat_phon = kannada_phonetic_key(pattern)
    if not pat_norm:
        return 0.0

    pat_is_kannada = bool(_KANNADA_IN_TEXT_RE.search(pattern))
    cand_is_kannada = bool(_KANNADA_IN_TEXT_RE.search(cand_norm))

    score = 0.0
    if cand_norm == pat_norm or cand_phon == pat_phon:
        score = 1.0
    elif pat_norm in cand_norm or pat_phon in cand_phon:
        score = 0.94
    elif len(cand_norm) >= 3 and cand_norm in pat_norm:
        score = 0.88
    else:
        if len(cand_phon) >= 3 and len(pat_phon) >= 3:
            ratio = max(fuzz.ratio(cand_norm, pat_norm), fuzz.ratio(cand_phon, pat_phon)) / 100.0
            partial = max(fuzz.partial_ratio(cand_norm, pat_norm), fuzz.partial_ratio(cand_phon, pat_phon)) / 100.0
            score = max(ratio, partial * 0.92) if len(cand_phon) > len(pat_phon) + 2 else ratio

        pat_lat = latin_phonetic_key(pattern)
        if cand_lat and pat_lat:
            lat_ratio = fuzz.ratio(cand_lat, pat_lat) / 100.0
            lat_partial = 0.0
            if len(cand_lat) >= 4 and len(pat_lat) >= 4:
                lat_partial = fuzz.partial_ratio(cand_lat, pat_lat) / 100.0
            if abs(len(cand_lat) - len(pat_lat)) > 2:
                score = max(score, max(lat_ratio, lat_partial * 0.94))
            else:
                score = max(score, lat_ratio)

    # Comparisons that touch Latin text are rougher than Kannada-to-Kannada ones.
    # The discount keeps "banana" out of "bangara" (gold) while exact matches pass.
    return score if (pat_is_kannada and cand_is_kannada) else score * 0.90


def _best_group_match(cand_norm: str, cand_phon: str, cand_lat: str, phrases: list[str]) -> float:
    return max((_phrase_score(cand_norm, cand_phon, cand_lat, p) for p in phrases), default=0.0)


def _latin_token_match(cand_lat: str, phrases: list[str]) -> float:
    """Exact-token match for English meta words, so short acoustically close words never collide."""
    if not cand_lat:
        return 0.0
    tokens = set(cand_lat.split())
    for phrase in phrases:
        key = latin_phonetic_key(phrase)
        if not key:
            continue
        if key in tokens:
            return 1.0
        if " " in key and key in cand_lat:
            return 0.95
    return 0.0


def _meta_score(cand_norm: str, cand_phon: str, cand_lat: str, kannada: list[str], english: list[str]) -> float:
    return max(
        _best_group_match(cand_norm, cand_phon, cand_lat, kannada),
        _latin_token_match(cand_lat, english),
    )


class KannadaIntentEngine:
    """Understands conversational Kannada and English intents and story-beat answers."""

    def classify_and_evaluate(
        self,
        beat: BeatDefinition,
        locale: LocaleBundle,
        transcript: str,
    ) -> IntentResult:
        cand_norm = normalize_kannada_text(transcript)
        cand_num = normalize_kannada_numbers(transcript)
        cand_phon = kannada_phonetic_key(transcript)
        cand_lat = latin_phonetic_key(transcript)

        if not cand_norm:
            return IntentResult(
                intent=IntentType.UNKNOWN,
                matched=False,
                normalized_text="",
                explanation="ಖಾಲಿ ಧ್ವನಿ / ಪದ ಸಿಗಲಿಲ್ಲ",
            )

        # 1. Safety concern has highest priority, with one exception: when the beat itself is
        # asking about a feeling ("how does the puppy feel?"), the expected answer is a safety
        # word and must count as an answer, not as a cry for help.
        beat_locale_early = locale.beats.get(beat.id, {})
        beat_answers_early: list[str] = []
        for block in ("acceptedPatterns", "romanizedPatterns", "englishPatterns"):
            value = beat_locale_early.get(block)
            if isinstance(value, list):
                beat_answers_early.extend(str(item) for item in value)
            elif isinstance(value, dict):
                for phrases in value.values():
                    beat_answers_early.extend(str(item) for item in phrases)
        # Latin comparisons carry a 0.90 discount, so an exact English answer lands at 0.90.
        answer_threshold = 0.88 if cand_lat else 0.92
        answers_this_beat = bool(beat_answers_early) and _best_group_match(
            cand_norm, cand_phon, cand_lat, beat_answers_early
        ) >= answer_threshold

        if not answers_this_beat and _meta_score(cand_norm, cand_phon, cand_lat, _SAFETY_PHRASES, _SAFETY_WORDS_EN) >= 0.82:
            return IntentResult(
                intent=IntentType.SAFETY_CONCERN,
                matched=False,
                confidence=0.95,
                normalized_text=cand_norm,
                explanation="ಸುರಕ್ಷತಾ ಪದ ಗುರುತಿಸಲಾಗಿದೆ",
            )

        # 2. Conversational meta-intents (repeat / help / pause)
        if _meta_score(cand_norm, cand_phon, cand_lat, _REPEAT_PHRASES, _REPEAT_WORDS_EN) >= 0.80:
            return IntentResult(
                intent=IntentType.REPEAT_REQUEST,
                matched=False,
                confidence=0.9,
                normalized_text=cand_norm,
                explanation="ಮತ್ತೆ ಕೇಳುವ ವಿನಂತಿ",
            )

        if _meta_score(cand_norm, cand_phon, cand_lat, _PAUSE_PHRASES, _PAUSE_WORDS_EN) >= 0.85:
            return IntentResult(
                intent=IntentType.PAUSE_REQUEST,
                matched=False,
                confidence=0.88,
                normalized_text=cand_norm,
                explanation="ಕಥೆ ನಿಲ್ಲಿಸುವ ವಿನಂತಿ",
            )

        if _meta_score(cand_norm, cand_phon, cand_lat, _HELP_PHRASES, _HELP_WORDS_EN) >= 0.82:
            return IntentResult(
                intent=IntentType.HELP_REQUEST,
                matched=False,
                confidence=0.88,
                normalized_text=cand_norm,
                explanation="ಸಹಾಯ ವಿನಂತಿ",
            )

        # 3. Beat-specific intent evaluation
        beat_locale = locale.beats.get(beat.id, {})
        accepted = beat_locale.get("acceptedPatterns")
        romanized = beat_locale.get("romanizedPatterns")
        english = beat_locale.get("englishPatterns")

        def merged_for(branch: str | None) -> list[str]:
            collected: list[str] = []
            for block in (accepted, romanized, english):
                if branch is None:
                    if isinstance(block, list):
                        collected.extend(str(item) for item in block)
                elif isinstance(block, dict):
                    collected.extend(str(item) for item in block.get(branch, []))
            return collected

        def branch_names() -> list[str]:
            names: list[str] = []
            for block in (accepted, romanized, english):
                if isinstance(block, dict):
                    for name in block:
                        if name not in names:
                            names.append(name)
            return names

        if beat.type == BeatType.CHOICE and beat.interaction:
            best_branch: str | None = None
            best_score = 0.0
            for option_id in branch_names():
                score = _best_group_match(cand_norm, cand_phon, cand_lat, merged_for(option_id))
                if score > best_score:
                    best_score = score
                    best_branch = option_id
            for opt in beat.interaction.options:
                label = locale.resolve_key(opt.labelKey)
                score = max(
                    _phrase_score(cand_norm, cand_phon, cand_lat, label),
                    1.0 if cand_norm == opt.id.lower() else 0.0,
                )
                if score > best_score:
                    best_score = score
                    best_branch = opt.id
            if best_branch and best_score >= 0.72:
                return IntentResult(
                    intent=IntentType.BEAT_CHOICE,
                    matched=True,
                    matched_branch=best_branch,
                    confidence=round(best_score, 2),
                    normalized_text=cand_norm,
                    explanation=f"ಆಯ್ಕೆ ಗುರುತಿಸಲಾಗಿದೆ: {best_branch}",
                )

        if beat.type == BeatType.COUNTING and beat.interaction and beat.interaction.expectedNumber is not None:
            expected = str(beat.interaction.expectedNumber)
            tokens = cand_num.split()
            if expected in tokens:
                return IntentResult(
                    intent=IntentType.BEAT_COUNT,
                    matched=True,
                    extracted_value=expected,
                    confidence=0.96,
                    normalized_text=cand_num,
                    explanation=f"ಸಂಖ್ಯೆ '{expected}' ಗುರುತಿಸಲಾಗಿದೆ",
                )

        combined = merged_for(None)
        if combined:
            best_score = 0.0
            best_pat = ""
            for pat in combined:
                score = _phrase_score(cand_norm, cand_phon, cand_lat, pat)
                if score > best_score:
                    best_score = score
                    best_pat = pat
            if best_score >= 0.72:
                intent = (
                    IntentType.BEAT_SOUND_OR_ACTION
                    if beat.type in (BeatType.SOUND_PROMPT, BeatType.MOVEMENT_PROMPT)
                    else IntentType.BEAT_SPEECH_MATCH
                )
                return IntentResult(
                    intent=intent,
                    matched=True,
                    extracted_value=best_pat,
                    confidence=round(best_score, 2),
                    normalized_text=cand_norm,
                    explanation=f"ಉತ್ತರ ಹೊಂದಾಣಿಕೆ: '{best_pat}' ({round(best_score * 100)}%)",
                )

        # 4. Negative / Affirmative intents if no beat answer matched
        if _meta_score(cand_norm, cand_phon, cand_lat, _NEGATIVE_PHRASES, _NEGATIVE_WORDS_EN) >= 0.85:
            return IntentResult(
                intent=IntentType.NEGATIVE,
                matched=False,
                confidence=0.82,
                normalized_text=cand_norm,
                explanation="ನಕಾರಾತ್ಮಕ ಉತ್ತರ",
            )

        if _meta_score(cand_norm, cand_phon, cand_lat, _AFFIRMATIVE_PHRASES, _AFFIRMATIVE_WORDS_EN) >= 0.82:
            return IntentResult(
                intent=IntentType.AFFIRMATIVE,
                matched=False,
                confidence=0.82,
                normalized_text=cand_norm,
                explanation="ಸಮ್ಮತಿ ಪದ ('ಹೌದು'), ಆದರೆ ಸ್ಪಷ್ಟ ಉತ್ತರ ಬೇಕಿದೆ",
            )

        return IntentResult(
            intent=IntentType.UNKNOWN,
            matched=False,
            confidence=0.0,
            normalized_text=cand_norm,
            explanation="ಹೊಂದಾಣಿಕೆಯಾಗುವ ಉತ್ತರ ಸಿಗಲಿಲ್ಲ",
        )
