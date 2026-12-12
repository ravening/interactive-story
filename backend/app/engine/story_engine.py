from datetime import datetime, timezone
import random
from typing import Any
from uuid import uuid4

from app.engine.answer_evaluator import evaluate_sound_event
from app.engine.intent_engine import IntentResult, IntentType, KannadaIntentEngine
from app.engine.kannada_guard import ensure_kannada_only
from app.engine.kannada_pronunciation import number_to_kannada_word
from app.models.session import IntentSummary, SessionState, SessionStatus, TurnResult
from app.models.story import (
    BeatDefinition,
    BeatType,
    LocaleBundle,
    ResolvedBeatView,
    ResolvedOptionView,
    StoryDefinition,
)
from app.services.audio_paths import beat_audio_path

INTERACTIVE_TYPES = {
    BeatType.CHOICE,
    BeatType.SOUND_PROMPT,
    BeatType.MOVEMENT_PROMPT,
    BeatType.COUNTING,
    BeatType.SPEECH_QUESTION,
}


class StoryEngineError(ValueError):
    """Raised on invalid story engine transitions or unknown targets."""


class StoryEngine:
    """Deterministic finite-state machine controlling story progress and safety rules."""

    def __init__(self) -> None:
        self.intent_engine = KannadaIntentEngine()

    def create_session(
        self,
        story: StoryDefinition,
        child_profile_id: str = "local_child",
        language: str = "kn-IN",
        voice_gender: str = "female",
    ) -> SessionState:
        if language not in story.supportedLanguages:
            raise StoryEngineError(f"Unsupported language '{language}' for story '{story.storyId}'")
        return SessionState(
            sessionId=str(uuid4()),
            childProfileId=child_profile_id,
            storyId=story.storyId,
            language=language,
            status=SessionStatus.CREATED,
            currentBeatId=story.startBeatId,
            voiceGender=voice_gender,
        )

    def start_session(self, story: StoryDefinition, locale: LocaleBundle, session: SessionState) -> TurnResult:
        if session.status == SessionStatus.SAFETY_PAUSED:
            return self._safety_paused_result(story, locale, session)
        session.status = SessionStatus.ACTIVE
        session.lastActiveAt = datetime.now(timezone.utc)
        beat = self._get_beat(story, session.currentBeatId)
        return self._build_result(story, locale, session, beat, outcome="started", feedback_text=locale.resolve_key(beat.textKey))

    def advance_narration(self, story: StoryDefinition, locale: LocaleBundle, session: SessionState) -> TurnResult:
        self._ensure_playable(session)
        beat = self._get_beat(story, session.currentBeatId)
        if beat.type != BeatType.NARRATION:
            raise StoryEngineError(f"Cannot auto-advance non-narration beat '{beat.id}' ({beat.type})")
        if not beat.transitions.next:
            raise StoryEngineError(f"Narration beat '{beat.id}' has no next transition")
        return self._transition_to(story, locale, session, beat.transitions.next, outcome="advanced")

    def submit_choice(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        session: SessionState,
        option_id: str,
        intent_info: IntentSummary | None = None,
        praise_text: str | None = None,
    ) -> TurnResult:
        self._ensure_playable(session)
        beat = self._get_beat(story, session.currentBeatId)
        if beat.type != BeatType.CHOICE or not beat.interaction:
            raise StoryEngineError(f"Beat '{beat.id}' does not accept choice options")
        option = next((opt for opt in beat.interaction.options if opt.id == option_id), None)
        if not option:
            raise StoryEngineError(f"Unknown option '{option_id}' for beat '{beat.id}'")
        session.variables.update(option.setVariable)
        next_beat_id = beat.transitions.branches.get(option_id) or beat.transitions.next
        if not next_beat_id:
            raise StoryEngineError(f"No transition found for choice '{option_id}' on beat '{beat.id}'")
        if praise_text is None:
            praise_key = "praiseAfterRetry" if session.attempts > 0 else "praise"
            praise_text = self._render_praise(locale, praise_key, locale.resolve_key(option.labelKey))
        return self._transition_to(
            story,
            locale,
            session,
            next_beat_id,
            outcome="advanced",
            intent_info=intent_info,
            praise_text=praise_text,
        )

    def submit_speech(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        session: SessionState,
        transcript: str,
        max_attempts_override: int | None = None,
    ) -> TurnResult:
        self._ensure_playable(session)
        beat = self._get_beat(story, session.currentBeatId)
        if beat.type in (BeatType.NARRATION, BeatType.ENDING):
            raise StoryEngineError(f"Beat '{beat.id}' does not accept spoken answers")

        intent_res = self.intent_engine.classify_and_evaluate(beat, locale, transcript)
        summary = self._to_intent_summary(intent_res, transcript)

        if intent_res.intent == IntentType.SAFETY_CONCERN:
            res = self.escalate_safety_concern(story, locale, session)
            res.intentInfo = summary
            return res

        if intent_res.intent == IntentType.REPEAT_REQUEST:
            session.lastActiveAt = datetime.now(timezone.utc)
            return self._build_result(
                story,
                locale,
                session,
                beat,
                outcome="repeat",
                feedback_text=locale.resolve_key(beat.textKey),
                intent_info=summary,
            )

        if intent_res.intent == IntentType.HELP_REQUEST:
            res = self.request_hint(story, locale, session)
            res.intentInfo = summary
            return res

        if intent_res.intent == IntentType.PAUSE_REQUEST:
            res = self.pause_session(story, locale, session)
            res.intentInfo = summary
            return res

        if intent_res.matched:
            praise = self._build_praise(beat, locale, session, intent_res)
            if beat.type == BeatType.CHOICE and intent_res.matched_branch:
                return self.submit_choice(
                    story,
                    locale,
                    session,
                    intent_res.matched_branch,
                    intent_info=summary,
                    praise_text=praise,
                )
            next_beat_id = beat.transitions.onSuccess or beat.transitions.next
            if not next_beat_id:
                raise StoryEngineError(f"Missing success transition for beat '{beat.id}'")
            return self._transition_to(
                story,
                locale,
                session,
                next_beat_id,
                outcome="advanced",
                feedback_override=self._pick_success_feedback(locale),
                intent_info=summary,
                praise_text=praise,
            )

        return self._handle_retry_or_fallback(
            story,
            locale,
            session,
            beat,
            max_attempts_override=max_attempts_override,
            intent_info=summary,
        )

    def submit_sound(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        session: SessionState,
        event_type: str,
        confidence: float,
        count: int = 1,
        max_attempts_override: int | None = None,
    ) -> TurnResult:
        self._ensure_playable(session)
        beat = self._get_beat(story, session.currentBeatId)
        evaluation = evaluate_sound_event(beat, event_type, confidence, count)
        if evaluation.matched:
            if beat.type == BeatType.MOVEMENT_PROMPT and beat.interaction:
                session.tapProgress += max(1, count)
                if session.tapProgress < beat.interaction.requiredTaps:
                    session.lastActiveAt = datetime.now(timezone.utc)
                    remaining = beat.interaction.requiredTaps - session.tapProgress
                    msg = f"ಭಲೇ! ಇನ್ನೂ {remaining} ಸಲ ಮಾಡಿ!"
                    return self._build_result(story, locale, session, beat, outcome="progress", feedback_text=msg)
            next_beat_id = beat.transitions.onSuccess or beat.transitions.next
            if not next_beat_id:
                raise StoryEngineError(f"Missing success transition for beat '{beat.id}'")
            return self._transition_to(
                story,
                locale,
                session,
                next_beat_id,
                outcome="advanced",
                feedback_override=self._pick_success_feedback(locale),
                praise_text=self._pick_success_feedback(locale),
            )
        return self._handle_retry_or_fallback(story, locale, session, beat, max_attempts_override=max_attempts_override)

    def submit_touch(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        session: SessionState,
        target_id: str,
        value: str | None = None,
        max_attempts_override: int | None = None,
    ) -> TurnResult:
        self._ensure_playable(session)
        beat = self._get_beat(story, session.currentBeatId)

        if beat.type == BeatType.CHOICE:
            return self.submit_choice(story, locale, session, target_id)

        if beat.type == BeatType.MOVEMENT_PROMPT and beat.interaction:
            if beat.interaction.targetId and target_id != beat.interaction.targetId:
                raise StoryEngineError(f"Unexpected touch target '{target_id}' on beat '{beat.id}'")
            session.tapProgress += 1
            session.lastActiveAt = datetime.now(timezone.utc)
            if session.tapProgress < beat.interaction.requiredTaps:
                remaining = beat.interaction.requiredTaps - session.tapProgress
                msg = f"ಶಭಾಷ್! ಇನ್ನೂ {remaining} ಸಲ ತಟ್ಟಿ!"
                return self._build_result(story, locale, session, beat, outcome="progress", feedback_text=msg)
            next_beat_id = beat.transitions.onSuccess or beat.transitions.next
            if not next_beat_id:
                raise StoryEngineError(f"Missing success transition for beat '{beat.id}'")
            return self._transition_to(
                story,
                locale,
                session,
                next_beat_id,
                outcome="advanced",
                feedback_override=self._pick_success_feedback(locale),
            )

        if beat.interaction and beat.interaction.quickChoices:
            choice = next((qc for qc in beat.interaction.quickChoices if qc.id == target_id), None)
            if not choice:
                raise StoryEngineError(f"Unknown quick choice '{target_id}' on beat '{beat.id}'")
            candidate = value or choice.value or choice.id
            return self.submit_speech(story, locale, session, candidate, max_attempts_override=max_attempts_override)

        raise StoryEngineError(f"Beat '{beat.id}' does not accept touch interaction '{target_id}'")

    def set_voice(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        session: SessionState,
        voice: str,
    ) -> TurnResult:
        """Switch the narrator voice for this session and replay the current beat."""
        if voice not in ("female", "male"):
            raise StoryEngineError(f"Unknown voice '{voice}'")
        self._ensure_playable(session)
        session.voiceGender = voice  # type: ignore[assignment]
        session.lastActiveAt = datetime.now(timezone.utc)
        beat = self._get_beat(story, session.currentBeatId)
        return self._build_result(
            story,
            locale,
            session,
            beat,
            outcome="voice_changed",
            feedback_text=locale.resolve_key(beat.textKey),
        )

    def request_hint(self, story: StoryDefinition, locale: LocaleBundle, session: SessionState) -> TurnResult:
        self._ensure_playable(session)
        beat = self._get_beat(story, session.currentBeatId)
        session.hintsUsed += 1
        session.lastActiveAt = datetime.now(timezone.utc)
        hint_text = locale.resolve_key(beat.hintKey) if beat.hintKey else locale.resolve_key(beat.textKey)
        return self._build_result(story, locale, session, beat, outcome="hint", feedback_text=hint_text)

    def pause_session(self, story: StoryDefinition, locale: LocaleBundle, session: SessionState) -> TurnResult:
        if session.status != SessionStatus.SAFETY_PAUSED:
            session.status = SessionStatus.PAUSED
        session.lastActiveAt = datetime.now(timezone.utc)
        beat = self._get_beat(story, session.currentBeatId)
        return self._build_result(story, locale, session, beat, outcome="paused", feedback_text="ಕಥೆ ನಿಲ್ಲಿಸಲಾಗಿದೆ. ಸಿದ್ಧವಾದಾಗ ಮುಂದುವರಿಸಿ!")

    def resume_session(self, story: StoryDefinition, locale: LocaleBundle, session: SessionState) -> TurnResult:
        if session.status == SessionStatus.SAFETY_PAUSED:
            return self._safety_paused_result(story, locale, session)
        session.status = SessionStatus.ACTIVE
        session.lastActiveAt = datetime.now(timezone.utc)
        beat = self._get_beat(story, session.currentBeatId)
        return self._build_result(story, locale, session, beat, outcome="resumed", feedback_text=locale.resolve_key(beat.textKey))

    def escalate_safety_concern(self, story: StoryDefinition, locale: LocaleBundle, session: SessionState) -> TurnResult:
        session.status = SessionStatus.SAFETY_PAUSED
        session.lastActiveAt = datetime.now(timezone.utc)
        return self._safety_paused_result(story, locale, session)

    def clear_safety_pause(self, story: StoryDefinition, locale: LocaleBundle, session: SessionState) -> TurnResult:
        session.status = SessionStatus.ACTIVE
        session.lastActiveAt = datetime.now(timezone.utc)
        beat = self._get_beat(story, session.currentBeatId)
        return self._build_result(story, locale, session, beat, outcome="resumed", feedback_text=locale.resolve_key(beat.textKey))

    def complete_story(self, story: StoryDefinition, locale: LocaleBundle, session: SessionState) -> TurnResult:
        ending_beat = next((b for b in story.beats if b.type == BeatType.ENDING), self._get_beat(story, session.currentBeatId))
        session.currentBeatId = ending_beat.id
        session.status = SessionStatus.COMPLETED
        session.lastActiveAt = datetime.now(timezone.utc)
        if ending_beat.reward and ending_beat.reward.id not in session.unlockedRewards:
            session.unlockedRewards.append(ending_beat.reward.id)
        return self._build_result(
            story,
            locale,
            session,
            ending_beat,
            outcome="completed",
            feedback_text=locale.resolve_key(ending_beat.textKey),
        )

    def build_stt_prompt_for_beat(self, story: StoryDefinition, locale: LocaleBundle, beat_id: str) -> str:
        """Bilingual Whisper prompt: Kannada answers first, then the English ones a child may use."""
        beat = self._get_beat(story, beat_id)
        kannada_hints = ["ಒಂದು", "ಎರಡು", "ಮೂರು", "ಹೌದು", "ಇಲ್ಲ", "ಮತ್ತೆ ಹೇಳು", "ಸಹಾಯ"]
        latin_hints = ["one", "two", "three", "yes", "no", "yellow", "click click", "hoot"]

        def collect(value: Any) -> None:
            if isinstance(value, str):
                token = value.strip()
                if any("\u0C80" <= c <= "\u0CFF" for c in token):
                    kannada_hints.append(token)
                elif any("a" <= c.lower() <= "z" for c in token):
                    latin_hints.append(token)
            elif isinstance(value, dict):
                for item in value.values():
                    collect(item)
            elif isinstance(value, list):
                for item in value:
                    collect(item)

        beat_locale = locale.beats.get(beat.id, {})
        for key in ("acceptedPatterns", "englishPatterns", "romanizedPatterns"):
            collect(beat_locale.get(key))

        kannada = list(dict.fromkeys(kannada_hints))[:18]
        latin = list(dict.fromkeys(latin_hints))[:14]
        return "ಕನ್ನಡ ಮಕ್ಕಳ ಕಥೆ. ಉತ್ತರಗಳು: " + ", ".join(kannada) + ". English answers: " + ", ".join(latin)

    def resolve_beat_view(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        beat: BeatDefinition,
        voice: str = "female",
    ) -> ResolvedBeatView:
        text = ensure_kannada_only(locale.resolve_key(beat.textKey))
        hint = ensure_kannada_only(locale.resolve_key(beat.hintKey)) if beat.hintKey else None

        options: list[ResolvedOptionView] = []
        if beat.interaction:
            for opt in beat.interaction.options:
                label = ensure_kannada_only(locale.resolve_key(opt.labelKey))
                ill = f"/content/stories/{story.storyId}/{opt.illustration}" if opt.illustration else None
                options.append(ResolvedOptionView(id=opt.id, label=label, illustrationUrl=ill))
            for qc in beat.interaction.quickChoices:
                label = ensure_kannada_only(locale.resolve_key(qc.labelKey))
                options.append(ResolvedOptionView(id=qc.id, label=label, value=qc.value))

        reward_dict = None
        if beat.reward:
            reward_dict = {
                "id": beat.reward.id,
                "title": ensure_kannada_only(locale.resolve_key(beat.reward.titleKey)),
                "description": ensure_kannada_only(locale.resolve_key(beat.reward.descriptionKey)),
            }

        audio_rel = beat_audio_path(beat, voice)
        audio_url = f"/content/stories/{story.storyId}/{audio_rel}" if audio_rel else None
        return ResolvedBeatView(
            id=beat.id,
            type=beat.type,
            text=text,
            hint=hint,
            illustrationUrl=f"/content/stories/{story.storyId}/{beat.illustration}",
            audioUrl=audio_url,
            sfx=beat.sfx,
            interactionMode=beat.interaction.mode if beat.interaction else None,
            maxAttempts=beat.interaction.maxAttempts if beat.interaction else 3,
            requiredTaps=beat.interaction.requiredTaps if beat.interaction else 1,
            expectedSoundEvent=beat.interaction.expectedSoundEvent if beat.interaction else None,
            targetId=beat.interaction.targetId if beat.interaction else None,
            expectedNumber=beat.interaction.expectedNumber if beat.interaction else None,
            options=options,
            reward=reward_dict,
        )

    def _handle_retry_or_fallback(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        session: SessionState,
        beat: BeatDefinition,
        max_attempts_override: int | None = None,
        intent_info: IntentSummary | None = None,
    ) -> TurnResult:
        session.attempts += 1
        session.lastActiveAt = datetime.now(timezone.utc)
        max_attempts = max_attempts_override or (beat.interaction.maxAttempts if beat.interaction else 3)
        if session.attempts >= max_attempts:
            fallback_id = beat.transitions.onMaxAttempts or beat.transitions.onSuccess or beat.transitions.next
            if fallback_id:
                return self._transition_to(
                    story,
                    locale,
                    session,
                    fallback_id,
                    outcome="fallback_advanced",
                    intent_info=intent_info,
                )
        retry_list = locale.feedback.get("retry", ["ಇನ್ನೊಂದು ಸಲ ಪ್ರಯತ್ನಿಸೋಣ್ವಾ?"])
        retry_msg = ensure_kannada_only(str(random.choice(retry_list)))
        return self._build_result(
            story,
            locale,
            session,
            beat,
            outcome="retry",
            feedback_text=retry_msg,
            intent_info=intent_info,
        )

    def _transition_to(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        session: SessionState,
        next_beat_id: str,
        outcome: str,
        feedback_override: str | None = None,
        intent_info: IntentSummary | None = None,
        praise_text: str | None = None,
    ) -> TurnResult:
        leaving_beat = self._get_beat(story, session.currentBeatId)
        if session.currentBeatId not in session.completedBeats:
            session.completedBeats.append(session.currentBeatId)
        # A badge may sit on any beat, not only on the ending: finishing that scene earns it.
        if leaving_beat.reward and leaving_beat.reward.id not in session.unlockedRewards:
            session.unlockedRewards.append(leaving_beat.reward.id)
        next_beat = self._get_beat(story, next_beat_id)
        session.currentBeatId = next_beat.id
        session.attempts = 0
        session.tapProgress = 0
        session.lastActiveAt = datetime.now(timezone.utc)

        if next_beat.type == BeatType.ENDING:
            session.status = SessionStatus.COMPLETED
            if next_beat.reward and next_beat.reward.id not in session.unlockedRewards:
                session.unlockedRewards.append(next_beat.reward.id)
            outcome = "completed"

        text = feedback_override or locale.resolve_key(next_beat.textKey)
        return self._build_result(
            story,
            locale,
            session,
            next_beat,
            outcome=outcome,
            feedback_text=text,
            intent_info=intent_info,
            praise_text=praise_text,
        )

    def _build_result(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        session: SessionState,
        beat: BeatDefinition,
        outcome: str,
        feedback_text: str,
        intent_info: IntentSummary | None = None,
        praise_text: str | None = None,
    ) -> TurnResult:
        safe_feedback = ensure_kannada_only(feedback_text)
        safe_praise = ensure_kannada_only(praise_text) if praise_text else None
        total_interactive = sum(1 for b in story.beats if b.type in INTERACTIVE_TYPES)
        completed_interactive = sum(
            1 for b_id in session.completedBeats if self._get_beat(story, b_id).type in INTERACTIVE_TYPES
        )
        return TurnResult(
            outcome=outcome,
            feedbackText=safe_feedback,
            sfx=beat.sfx if outcome in {"started", "advanced", "fallback_advanced", "completed"} else None,
            session=session,
            currentBeat=self.resolve_beat_view(story, locale, beat, voice=session.voiceGender),
            totalInteractiveSteps=total_interactive,
            completedInteractiveSteps=completed_interactive,
            intentInfo=intent_info,
            praiseText=safe_praise,
        )

    def _to_intent_summary(self, res: IntentResult, raw_transcript: str) -> IntentSummary:
        return IntentSummary(
            intent=res.intent.value,
            matched=res.matched,
            confidence=res.confidence,
            normalizedText=res.normalized_text,
            explanation=res.explanation,
            rawTranscript=raw_transcript,
        )

    def _safety_paused_result(self, story: StoryDefinition, locale: LocaleBundle, session: SessionState) -> TurnResult:
        beat = self._get_beat(story, session.currentBeatId)
        msg = str(locale.feedback.get("safetyPause", "ಒಂದು ಕ್ಷಣ ನಿಲ್ಲೋಣ. ದಯವಿಟ್ಟು ಹಿರಿಯರನ್ನು ಕರೆಯೋಣ."))
        return self._build_result(story, locale, session, beat, outcome="safety_paused", feedback_text=msg)

    def _build_praise(
        self,
        beat: BeatDefinition,
        locale: LocaleBundle,
        session: SessionState,
        intent_res: IntentResult,
    ) -> str | None:
        answer_word = self._praise_answer_word(beat, locale, intent_res)
        if not answer_word:
            return None

        if session.attempts > 0:
            key = "praiseAfterRetry"
        elif intent_res.normalized_text and not any("\u0C80" <= c <= "\u0CFF" for c in intent_res.normalized_text):
            key = "praiseBilingual"
        else:
            key = "praise"

        return self._render_praise(locale, key, answer_word)

    def _render_praise(self, locale: LocaleBundle, key: str, answer_word: str) -> str:
        templates = locale.feedback.get(key) or locale.feedback.get("praise") or ["ಭಲೇ! ಸರಿಯಾದ ಉತ್ತರ — {answer}!"]
        template = str(random.choice(templates))
        return template.replace("{answer}", answer_word)

    def _praise_answer_word(self, beat: BeatDefinition, locale: LocaleBundle, intent_res: IntentResult) -> str | None:
        if intent_res.matched_branch and beat.interaction:
            option = next((opt for opt in beat.interaction.options if opt.id == intent_res.matched_branch), None)
            if option:
                return locale.resolve_key(option.labelKey)

        if intent_res.intent == IntentType.BEAT_COUNT and beat.interaction and beat.interaction.expectedNumber is not None:
            return number_to_kannada_word(beat.interaction.expectedNumber)

        beat_locale = locale.beats.get(beat.id, {})
        accepted = beat_locale.get("acceptedPatterns")
        candidates: list[str] = []

        def collect(value: Any) -> None:
            if isinstance(value, str):
                candidates.append(value)
            elif isinstance(value, dict):
                for item in value.values():
                    collect(item)
            elif isinstance(value, list):
                for item in value:
                    collect(item)

        collect(accepted)
        kannada_only = [c for c in candidates if any("\u0C80" <= ch <= "\u0CFF" for ch in c)]
        return kannada_only[0] if kannada_only else None

    def _pick_success_feedback(self, locale: LocaleBundle) -> str:
        items = locale.feedback.get("success", ["ಭಲೇ! ತುಂಬಾ ಚೆನ್ನಾಗಿ ಮಾಡಿದಿ!"])
        return str(random.choice(items))

    def _ensure_playable(self, session: SessionState) -> None:
        if session.status == SessionStatus.SAFETY_PAUSED:
            raise StoryEngineError("Session is safety-paused and requires parent clearance")
        if session.status == SessionStatus.COMPLETED:
            raise StoryEngineError("Story session is already completed")

    def _get_beat(self, story: StoryDefinition, beat_id: str) -> BeatDefinition:
        beat = story.beat_map().get(beat_id)
        if not beat:
            raise StoryEngineError(f"Beat '{beat_id}' not found in story '{story.storyId}'")
        return beat
