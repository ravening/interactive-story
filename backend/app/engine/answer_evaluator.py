from dataclasses import dataclass

from app.engine.intent_engine import IntentResult, KannadaIntentEngine
from app.models.story import BeatDefinition, BeatType, LocaleBundle

_INTENT_ENGINE = KannadaIntentEngine()


@dataclass(frozen=True)
class EvaluationOutcome:
    matched: bool
    matched_branch: str | None = None
    reason: str = "no_match"
    intent_result: IntentResult | None = None


def evaluate_speech_or_text(
    beat: BeatDefinition,
    locale: LocaleBundle,
    transcript: str,
) -> EvaluationOutcome:
    """Evaluate a child's spoken or typed Kannada response using KannadaIntentEngine."""
    res = _INTENT_ENGINE.classify_and_evaluate(beat, locale, transcript)
    return EvaluationOutcome(
        matched=res.matched,
        matched_branch=res.matched_branch,
        reason=res.explanation,
        intent_result=res,
    )


def evaluate_sound_event(
    beat: BeatDefinition,
    event_type: str,
    confidence: float,
    count: int,
) -> EvaluationOutcome:
    """Evaluate a non-speech audio event (clap, knock, stomp, transient)."""
    if beat.type not in (BeatType.SOUND_PROMPT, BeatType.MOVEMENT_PROMPT):
        return EvaluationOutcome(matched=False, reason="beat_not_sound_enabled")
    min_count = beat.interaction.minSoundCount if beat.interaction else 1
    if confidence >= 0.22 and count >= min_count and event_type in {"clap", "stomp", "knock", "transient", "voice_energy"}:
        return EvaluationOutcome(matched=True, reason="sound_detected")
    return EvaluationOutcome(matched=False, reason="sound_too_soft")
