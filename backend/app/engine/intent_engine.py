from dataclasses import dataclass
from enum import Enum
import re
from rapidfuzz import fuzz

from app.engine.kannada_guard import normalize_kannada_numbers, normalize_kannada_text
from app.models.story import BeatDefinition, BeatType, LocaleBundle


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

_AFFIRMATIVE_PHRASES = ["ಹೌದು", "ಹೂಂ", "ಸರಿ", "ಓಕೆ", "ಖಂಡಿತ", "ಮಾಡೋಣ"]
_NEGATIVE_PHRASES = ["ಇಲ್ಲ", "ಬೇಡ", "ಆಗಲ್ಲ"]


def _phrase_score(cand_norm: str, cand_phon: str, pattern: str) -> float:
    pat_norm = normalize_kannada_text(pattern)
    pat_phon = kannada_phonetic_key(pattern)
    if not pat_norm:
        return 0.0
    if cand_norm == pat_norm or cand_phon == pat_phon:
        return 1.0
    if pat_norm in cand_norm or pat_phon in cand_phon:
        return 0.94
    if len(cand_norm) >= 3 and cand_norm in pat_norm:
        return 0.88
    if len(cand_phon) >= 3 and len(pat_phon) >= 3:
        ratio = max(fuzz.ratio(cand_norm, pat_norm), fuzz.ratio(cand_phon, pat_phon)) / 100.0
        partial = max(fuzz.partial_ratio(cand_norm, pat_norm), fuzz.partial_ratio(cand_phon, pat_phon)) / 100.0
        # Use partial_ratio carefully when candidate is a full sentence containing the keyword
        if len(cand_phon) > len(pat_phon) + 2:
            return max(ratio, partial * 0.92)
        return ratio
    return 0.0


def _best_group_match(cand_norm: str, cand_phon: str, phrases: list[str]) -> float:
    return max((_phrase_score(cand_norm, cand_phon, p) for p in phrases), default=0.0)


class KannadaIntentEngine:
    """Understands conversational Kannada intents and story-beat answers."""

    def classify_and_evaluate(
        self,
        beat: BeatDefinition,
        locale: LocaleBundle,
        transcript: str,
    ) -> IntentResult:
        cand_norm = normalize_kannada_text(transcript)
        cand_num = normalize_kannada_numbers(transcript)
        cand_phon = kannada_phonetic_key(transcript)

        if not cand_norm:
            return IntentResult(
                intent=IntentType.UNKNOWN,
                matched=False,
                normalized_text="",
                explanation="ಖಾಲಿ ಧ್ವನಿ / ಪದ ಸಿಗಲಿಲ್ಲ",
            )

        # 1. Safety concern always has highest priority
        if _best_group_match(cand_norm, cand_phon, _SAFETY_PHRASES) >= 0.82:
            return IntentResult(
                intent=IntentType.SAFETY_CONCERN,
                matched=False,
                confidence=0.95,
                normalized_text=cand_norm,
                explanation="ಸುರಕ್ಷತಾ ಪದ ಗುರುತಿಸಲಾಗಿದೆ",
            )

        # 2. Conversational meta-intents (repeat / help / pause)
        if _best_group_match(cand_norm, cand_phon, _REPEAT_PHRASES) >= 0.80:
            return IntentResult(
                intent=IntentType.REPEAT_REQUEST,
                matched=False,
                confidence=0.9,
                normalized_text=cand_norm,
                explanation="ಮತ್ತೆ ಕೇಳುವ ವಿನಂತಿ",
            )

        if _best_group_match(cand_norm, cand_phon, _PAUSE_PHRASES) >= 0.85:
            return IntentResult(
                intent=IntentType.PAUSE_REQUEST,
                matched=False,
                confidence=0.88,
                normalized_text=cand_norm,
                explanation="ಕಥೆ ನಿಲ್ಲಿಸುವ ವಿನಂತಿ",
            )

        if _best_group_match(cand_norm, cand_phon, _HELP_PHRASES) >= 0.82:
            return IntentResult(
                intent=IntentType.HELP_REQUEST,
                matched=False,
                confidence=0.88,
                normalized_text=cand_norm,
                explanation="ಸಹಾಯ ವಿನಂತಿ",
            )

        # 3. Beat-specific intent evaluation
        beat_locale = locale.beats.get(beat.id, {})
        patterns = beat_locale.get("acceptedPatterns")

        if beat.type == BeatType.CHOICE and beat.interaction:
            best_branch: str | None = None
            best_score = 0.0
            if isinstance(patterns, dict):
                for option_id, option_patterns in patterns.items():
                    score = _best_group_match(cand_norm, cand_phon, list(option_patterns))
                    if score > best_score:
                        best_score = score
                        best_branch = option_id
            for opt in beat.interaction.options:
                label = locale.resolve_key(opt.labelKey)
                score = max(_phrase_score(cand_norm, cand_phon, label), 1.0 if cand_norm == opt.id.lower() else 0.0)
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

        if isinstance(patterns, list):
            best_score = 0.0
            best_pat = ""
            for pat in patterns:
                score = _phrase_score(cand_norm, cand_phon, pat)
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
        if _best_group_match(cand_norm, cand_phon, _NEGATIVE_PHRASES) >= 0.85:
            return IntentResult(
                intent=IntentType.NEGATIVE,
                matched=False,
                confidence=0.82,
                normalized_text=cand_norm,
                explanation="ನಕಾರಾತ್ಮಕ ಉತ್ತರ",
            )

        if _best_group_match(cand_norm, cand_phon, _AFFIRMATIVE_PHRASES) >= 0.82:
            # On speech_question beats, an enthusiastic "ಹೌದು" can pass if listed, otherwise gentle clarification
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
