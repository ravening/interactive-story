from collections import defaultdict
import subprocess
from typing import Literal
import wave
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.engine.intent_engine import KannadaIntentEngine
from app.engine.kannada_guard import ensure_kannada_only
from app.engine.kannada_pronunciation import prepare_kannada_for_tts, pronunciation_candidates
from app.engine.story_engine import StoryEngine, StoryEngineError
from app.models.session import (
    ChoiceRequest,
    CreateSessionRequest,
    SafetyEscalateRequest,
    SessionState,
    SetVoiceRequest,
    SoundEventRequest,
    SpeechAnswerRequest,
    TouchEventRequest,
    TurnResult,
)
from app.models.settings import ActivityLogEntry, ParentSettings, UpdatePinRequest, VerifyPinRequest
from app.models.story import BeatType, LocaleBundle, StorySummary
from app.services.session_store import SessionStore
from app.services.settings_store import SettingsStore
from app.services.speech_service import LocalKannadaSpeechService
from app.services.story_repository import StoryRepository

router = APIRouter()


class TtsPreviewRequest(BaseModel):
    text: str
    speed: float | None = None
    voice: Literal["female", "male"] | None = None


class PronunciationCandidatesRequest(BaseModel):
    word: str


class ConnectionHub:
    """Tracks active WebSocket listeners per sessionId."""

    def __init__(self) -> None:
        self._connections: dict[str, list[WebSocket]] = defaultdict(list)

    async def connect(self, session_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections[session_id].append(websocket)

    def disconnect(self, session_id: str, websocket: WebSocket) -> None:
        if session_id in self._connections and websocket in self._connections[session_id]:
            self._connections[session_id].remove(websocket)

    async def broadcast_turn(self, result: TurnResult) -> None:
        event_name = {
            "started": "narration_started",
            "advanced": "beat_advanced",
            "fallback_advanced": "beat_advanced",
            "retry": "feedback",
            "hint": "feedback",
            "repeat": "narration_started",
            "progress": "feedback",
            "paused": "session_paused",
            "resumed": "narration_started",
            "voice_changed": "narration_started",
            "safety_paused": "safety_paused",
            "completed": "story_completed",
        }.get(result.outcome, "feedback")
        payload = {
            "event": event_name,
            "outcome": result.outcome,
            "beatId": result.currentBeat.id,
            "feedbackText": result.feedbackText,
        }
        stale: list[WebSocket] = []
        for ws in self._connections.get(result.session.sessionId, []):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(result.session.sessionId, ws)


def get_repo(request: Request) -> StoryRepository:
    return request.app.state.story_repo


def get_store(request: Request) -> SessionStore:
    return request.app.state.session_store


def get_settings_store(request: Request) -> SettingsStore:
    return request.app.state.settings_store


def get_speech_service(request: Request) -> LocalKannadaSpeechService:
    return request.app.state.speech_service


def get_engine(request: Request) -> StoryEngine:
    return request.app.state.story_engine


def get_hub(request: Request) -> ConnectionHub:
    return request.app.state.ws_hub


def _require_parent_pin(
    x_parent_pin: str | None,
    settings_store: SettingsStore,
) -> None:
    if not x_parent_pin or not settings_store.verify_pin(x_parent_pin):
        raise HTTPException(status_code=403, detail="Valid X-Parent-Pin header required")


MAX_AUDIO_UPLOAD_BYTES = 10_000_000


async def _read_audio_upload(audio: UploadFile) -> bytes:
    raw = await audio.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Audio upload is empty")
    if len(raw) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio upload is too large")
    return raw


def _transcribe_or_bad_request(write):
    """Run a transcription, turning undecodable audio into a friendly 400.

    ffmpeg failing on garbage bytes (or missing entirely) used to bubble up as
    a bare 500 and strand the child on a generic error banner.
    """
    try:
        return write()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError, wave.Error, EOFError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not hear that recording. Please speak again.",
        ) from exc


def _load_session_context(
    session_id: str,
    repo: StoryRepository,
    store: SessionStore,
):
    session = store.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    try:
        story, locale = repo.get_story(session.storyId, session.language)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return session, story, locale


def _attach_turn_audio(
    result: TurnResult,
    speech_service: LocalKannadaSpeechService,
    settings: ParentSettings,
    locale: LocaleBundle,
) -> None:
    """Synthesize local Kannada WAV for dynamic feedback and praise when needed."""
    if settings.ttsEngine not in {"svara", "mms-tts-kan"}:
        return

    def render(text: str) -> str | None:
        try:
            wav_path = speech_service.synthesize_kannada_wav(
                text=text,
                speed=settings.ttsSpeed,
                voice=result.session.voiceGender,
                pronunciation_overrides=settings.pronunciationOverrides,
                story_lexicon=locale.tts_lexicon(),
                engine=settings.ttsEngine,
            )
            return f"/api/v1/speech/cache/{wav_path.name}"
        except Exception:
            # Never fail a story turn if local TTS cache generation hits a transient error
            return None

    if result.outcome in {"retry", "hint", "progress", "safety_paused", "silence_wait"}:
        result.feedbackAudioUrl = render(result.feedbackText)

    if result.praiseText:
        result.praiseAudioUrl = render(result.praiseText)


@router.get("/api/v1/health")
def health() -> dict[str, str]:
    return {"status": "ok", "language": "kn-IN", "mode": "local"}


@router.get("/api/v1/stories", response_model=list[StorySummary])
def list_stories(
    language: str = "kn-IN",
    includeDisabled: bool = False,
    repo: StoryRepository = Depends(get_repo),
    settings_store: SettingsStore = Depends(get_settings_store),
) -> list[StorySummary]:
    stories = repo.list_summaries(language=language)
    if includeDisabled:
        return stories
    enabled = set(settings_store.get_settings().enabledStories)
    return [s for s in stories if s.storyId in enabled]


@router.get("/api/v1/stories/{story_id}")
def get_story_detail(
    story_id: str,
    language: str = "kn-IN",
    repo: StoryRepository = Depends(get_repo),
    engine: StoryEngine = Depends(get_engine),
    settings_store: SettingsStore = Depends(get_settings_store),
):
    try:
        story, locale = repo.get_story(story_id, language)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    start_beat = story.beat_map()[story.startBeatId]
    voice = settings_store.get_settings().voiceGender
    return {
        "storyId": story.storyId,
        "language": language,
        "title": locale.title,
        "subtitle": locale.subtitle,
        "estimatedDurationMinutes": story.estimatedDurationMinutes,
        "beats": [{"id": b.id, "type": b.type.value, "text": locale.resolve_key(b.textKey)} for b in story.beats],
        "startBeat": engine.resolve_beat_view(story, locale, start_beat, voice=voice),
    }


@router.get("/api/v1/children/{child_id}/progress", response_model=list[SessionState])
def get_child_progress(child_id: str, store: SessionStore = Depends(get_store)) -> list[SessionState]:
    return store.list_by_child(child_id)


# ---------------- Kid-readable public playback settings + Parent Dashboard ----------------

@router.get("/api/v1/kid/preferences")
def get_kid_preferences(settings_store: SettingsStore = Depends(get_settings_store)) -> dict:
    """Safe read-only subset of settings exposed to the Kid player."""
    s = settings_store.get_settings()
    return {
        "voiceEnabled": s.voiceEnabled and not s.touchOnlyMode,
        "touchOnlyMode": s.touchOnlyMode,
        "autoListenAfterQuestion": s.autoListenAfterQuestion,
        "waitTimeoutSeconds": s.waitTimeoutSeconds,
        "trailingSilenceMs": s.trailingSilenceMs,
        "ttsSpeed": s.ttsSpeed,
        "ttsEngine": s.ttsEngine,
        "voiceGender": s.voiceGender,
        "micSensitivity": s.micSensitivity,
        "calmMode": s.calmMode,
    }


@router.post("/api/v1/parent/verify-pin")
def verify_parent_pin(
    body: VerifyPinRequest,
    settings_store: SettingsStore = Depends(get_settings_store),
) -> dict[str, bool]:
    return {"valid": settings_store.verify_pin(body.pin)}


@router.get("/api/v1/parent/settings", response_model=ParentSettings)
def get_parent_settings(
    x_parent_pin: str | None = Header(default=None),
    settings_store: SettingsStore = Depends(get_settings_store),
) -> ParentSettings:
    _require_parent_pin(x_parent_pin, settings_store)
    return settings_store.get_settings()


@router.put("/api/v1/parent/settings", response_model=ParentSettings)
def update_parent_settings(
    body: ParentSettings,
    x_parent_pin: str | None = Header(default=None),
    settings_store: SettingsStore = Depends(get_settings_store),
) -> ParentSettings:
    _require_parent_pin(x_parent_pin, settings_store)
    saved = settings_store.save_settings(body)
    settings_store.log_activity(ActivityLogEntry(eventType="settings_updated", details="ಹಿರಿಯರ ಸೆಟ್ಟಿಂಗ್‌ಗಳನ್ನು ನವೀಕರಿಸಲಾಗಿದೆ"))
    return saved


@router.post("/api/v1/parent/pin")
def change_parent_pin(
    body: UpdatePinRequest,
    settings_store: SettingsStore = Depends(get_settings_store),
) -> dict[str, bool]:
    if not settings_store.update_pin(body.currentPin, body.newPin):
        raise HTTPException(status_code=403, detail="Current PIN is incorrect")
    return {"updated": True}


@router.get("/api/v1/parent/logs", response_model=list[ActivityLogEntry])
def get_parent_logs(
    limit: int = 40,
    x_parent_pin: str | None = Header(default=None),
    settings_store: SettingsStore = Depends(get_settings_store),
) -> list[ActivityLogEntry]:
    _require_parent_pin(x_parent_pin, settings_store)
    return settings_store.list_logs(limit=limit)


@router.delete("/api/v1/parent/child-data")
def clear_child_data(
    x_parent_pin: str | None = Header(default=None),
    settings_store: SettingsStore = Depends(get_settings_store),
) -> dict[str, bool]:
    _require_parent_pin(x_parent_pin, settings_store)
    settings_store.clear_child_data()
    return {"cleared": True}


@router.post("/api/v1/parent/prerender-audio/{story_id}")
def prerender_story_audio(
    story_id: str,
    force: bool = True,
    voice: Literal["female", "male"] | None = None,
    x_parent_pin: str | None = Header(default=None),
    repo: StoryRepository = Depends(get_repo),
    settings_store: SettingsStore = Depends(get_settings_store),
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
) -> dict:
    _require_parent_pin(x_parent_pin, settings_store)
    try:
        story, locale = repo.get_story(story_id, "kn-IN")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    settings = settings_store.get_settings()
    render_voice = voice or settings.voiceGender
    files = speech_service.pre_render_story_audio(
        story=story,
        locale=locale,
        speed=settings.ttsSpeed,
        voice=render_voice,
        pronunciation_overrides=settings.pronunciationOverrides,
        force=force,
        engine=settings.ttsEngine,
    )
    settings_store.log_activity(
        ActivityLogEntry(eventType="audio_prerendered", storyId=story_id, details=f"{len(files)} ಕನ್ನಡ ಆಡಿಯೋ ಕ್ಲಿಪ್‌ಗಳು ತಯಾರಾಗಿವೆ")
    )
    return {"storyId": story_id, "voice": render_voice, "generatedFiles": files, "count": len(files)}


# ---------------- Local Kannada TTS & STT Endpoints ----------------

@router.post("/api/v1/speech/pronunciation-candidates")
def suggest_pronunciations(body: PronunciationCandidatesRequest) -> dict:
    """Respelling ideas for the parent pronunciation lab; previewing is a separate TTS call."""
    return {
        "word": body.word,
        "candidates": pronunciation_candidates(body.word),
    }


@router.post("/api/v1/speech/tts")
def synthesize_tts(
    body: TtsPreviewRequest,
    settings_store: SettingsStore = Depends(get_settings_store),
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
) -> dict[str, str]:
    settings = settings_store.get_settings()
    voice = body.voice or settings.voiceGender
    try:
        safe_text = ensure_kannada_only(body.text)
        prepared = prepare_kannada_for_tts(safe_text, settings.pronunciationOverrides)
        wav_path = speech_service.synthesize_kannada_wav(
            text=safe_text,
            speed=body.speed or settings.ttsSpeed,
            voice=voice,
            pronunciation_overrides=settings.pronunciationOverrides,
            engine=settings.ttsEngine,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "audioUrl": f"/api/v1/speech/cache/{wav_path.name}",
        "preparedText": prepared,
        "voice": voice,
    }


@router.get("/api/v1/speech/cache/{filename}")
def get_cached_tts_audio(
    filename: str,
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
):
    safe_name = filename.replace("/", "").replace("..", "")
    file_path = speech_service.cache_dir / safe_name
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Audio file not found")
    return FileResponse(file_path, media_type="audio/wav")


@router.post("/api/v1/speech/stt")
async def test_kannada_stt(
    audio: UploadFile = File(...),
    storyId: str | None = Form(default=None),
    beatId: str | None = Form(default=None),
    repo: StoryRepository = Depends(get_repo),
    engine: StoryEngine = Depends(get_engine),
    settings_store: SettingsStore = Depends(get_settings_store),
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
):
    settings = settings_store.get_settings()
    raw = await _read_audio_upload(audio)
    prompt = None
    story = None
    locale = None
    if storyId and beatId:
        try:
            story, locale = repo.get_story(storyId, "kn-IN")
            prompt = engine.build_stt_prompt_for_beat(story, locale, beatId)
        except Exception:
            prompt = None

    def _run_test_stt():
        return speech_service.transcribe_kannada_audio(
            audio_bytes=raw,
            filename_hint=audio.filename or "audio.webm",
            model_name=settings.sttModel,
            initial_prompt=prompt,
            language_mode=settings.sttLanguageMode,
            engine=settings.sttEngine,
            model_path=settings.sttModelPath or None,
        )

    stt = _transcribe_or_bad_request(_run_test_stt)

    intent_summary = None
    if story and locale and beatId and not stt.is_silence:
        beat = story.beat_map().get(beatId)
        if beat:
            intent_res = KannadaIntentEngine().classify_and_evaluate(beat, locale, stt.transcript)
            intent_summary = {
                "intent": intent_res.intent.value,
                "matched": intent_res.matched,
                "confidence": intent_res.confidence,
                "normalizedText": intent_res.normalized_text,
                "explanation": intent_res.explanation,
            }

    return {
        "transcript": stt.transcript,
        "isSilence": stt.is_silence,
        "durationSec": stt.duration_sec,
        "rmsEnergy": stt.rms_energy,
        "languageProbability": stt.language_probability,
        "intent": intent_summary,
    }


# ---------------- Story Session Endpoints ----------------

@router.post("/api/v1/sessions", response_model=TurnResult)
def create_session(
    body: CreateSessionRequest,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    engine: StoryEngine = Depends(get_engine),
) -> TurnResult:
    settings = settings_store.get_settings()
    if body.storyId not in settings.enabledStories:
        raise HTTPException(status_code=403, detail="Story is currently disabled by parent settings")
    try:
        story, locale = repo.get_story(body.storyId, body.language)
        session = engine.create_session(story, body.childProfileId, body.language, voice_gender=settings.voiceGender)
        result = engine.start_session(story, locale, session)
    except (KeyError, StoryEngineError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    store.save(result.session)
    settings_store.log_activity(ActivityLogEntry(eventType="session_started", storyId=body.storyId, beatId=result.currentBeat.id))
    return result


@router.get("/api/v1/sessions/{session_id}", response_model=TurnResult)
def get_session(
    session_id: str,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    engine: StoryEngine = Depends(get_engine),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    beat = story.beat_map()[session.currentBeatId]
    return engine._build_result(story, locale, session, beat, outcome="resumed", feedback_text=locale.resolve_key(beat.textKey))


@router.post("/api/v1/sessions/{session_id}/start", response_model=TurnResult)
async def start_session(
    session_id: str,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    result = engine.start_session(story, locale, session)
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/advance", response_model=TurnResult)
async def advance_narration(
    session_id: str,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    try:
        result = engine.advance_narration(story, locale, session)
    except StoryEngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/choice", response_model=TurnResult)
async def submit_choice(
    session_id: str,
    body: ChoiceRequest,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    try:
        result = engine.submit_choice(story, locale, session, body.optionId)
    except StoryEngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/answer", response_model=TurnResult)
async def submit_answer(
    session_id: str,
    body: SpeechAnswerRequest,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    settings = settings_store.get_settings()
    try:
        result = engine.submit_speech(
            story,
            locale,
            session,
            body.transcript,
            max_attempts_override=settings.maxAttemptsPerBeat,
        )
    except StoryEngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _attach_turn_audio(result, speech_service, settings, locale)
    store.save(result.session)
    if settings.saveTranscripts and result.intentInfo:
        settings_store.log_activity(
            ActivityLogEntry(
                eventType="speech_answer",
                storyId=session.storyId,
                beatId=session.currentBeatId,
                transcript=body.transcript,
                intent=result.intentInfo.intent,
                confidence=result.intentInfo.confidence,
                details=result.intentInfo.explanation,
            )
        )
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/voice-turn", response_model=TurnResult)
async def submit_voice_turn(
    session_id: str,
    audio: UploadFile = File(...),
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    settings = settings_store.get_settings()
    if not settings.voiceEnabled or settings.touchOnlyMode:
        raise HTTPException(status_code=403, detail="Voice input disabled by parent permissions")

    raw = await _read_audio_upload(audio)
    beat = story.beat_map()[session.currentBeatId]
    prompt = engine.build_stt_prompt_for_beat(story, locale, session.currentBeatId)
    def evaluate_for_beat(transcript: str) -> tuple[bool, float]:
        intent = engine.intent_engine.classify_and_evaluate(beat, locale, transcript)
        return intent.matched, intent.confidence

    def _run_voice_stt():
        return speech_service.transcribe_bilingual(
            audio_bytes=raw,
            filename_hint=audio.filename or "utterance.webm",
            model_name=settings.sttModel,
            initial_prompt=prompt,
            language_mode=settings.sttLanguageMode,
            evaluate=evaluate_for_beat,
            engine=settings.sttEngine,
            model_path=settings.sttModelPath or None,
        )

    stt = _transcribe_or_bad_request(_run_voice_stt)

    if stt.is_silence and stt.rms_energy < 0.045:
        res = engine._build_result(
            story,
            locale,
            session,
            beat,
            outcome="silence_wait",
            feedback_text="ಧ್ವನಿ ಕೇಳಿಸಲಿಲ್ಲ ಪುಟ್ಟಾ. ನಾನು ಕಾಯುತ್ತಿದ್ದೇನೆ, ಮತ್ತೊಮ್ಮೆ ಹೇಳು!",
        )
        _attach_turn_audio(res, speech_service, settings, locale)
        return res

    # For sound/movement beats, accept either spoken Kannada words OR real claps/stomps in audio
    if beat.type in (BeatType.SOUND_PROMPT, BeatType.MOVEMENT_PROMPT):
        if stt.transcript:
            intent_res = engine.intent_engine.classify_and_evaluate(beat, locale, stt.transcript)
            if intent_res.matched:
                result = engine.submit_speech(
                    story,
                    locale,
                    session,
                    stt.transcript,
                    max_attempts_override=settings.maxAttemptsPerBeat,
                )
                _attach_turn_audio(result, speech_service, settings, locale)
                store.save(result.session)
                await hub.broadcast_turn(result)
                return result
        if stt.rms_energy >= 0.045:
            event_type = "clap" if beat.type == BeatType.SOUND_PROMPT else "stomp"
            result = engine.submit_sound(
                story,
                locale,
                session,
                event_type=event_type,
                confidence=min(1.0, stt.rms_energy * 4.0),
                count=1,
                max_attempts_override=settings.maxAttemptsPerBeat,
            )
            _attach_turn_audio(result, speech_service, settings, locale)
            store.save(result.session)
            await hub.broadcast_turn(result)
            return result

    try:
        result = engine.submit_speech(
            story,
            locale,
            session,
            stt.transcript,
            max_attempts_override=settings.maxAttemptsPerBeat,
        )
    except StoryEngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _attach_turn_audio(result, speech_service, settings, locale)
    store.save(result.session)
    if settings.saveTranscripts and result.intentInfo:
        settings_store.log_activity(
            ActivityLogEntry(
                eventType="voice_turn",
                storyId=session.storyId,
                beatId=session.currentBeatId,
                transcript=stt.transcript,
                intent=result.intentInfo.intent,
                confidence=result.intentInfo.confidence,
                details=result.intentInfo.explanation,
            )
        )
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/sound", response_model=TurnResult)
async def submit_sound(
    session_id: str,
    body: SoundEventRequest,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    settings = settings_store.get_settings()
    try:
        result = engine.submit_sound(
            story,
            locale,
            session,
            body.eventType,
            body.confidence,
            body.count,
            max_attempts_override=settings.maxAttemptsPerBeat,
        )
    except StoryEngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _attach_turn_audio(result, speech_service, settings, locale)
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/touch", response_model=TurnResult)
async def submit_touch(
    session_id: str,
    body: TouchEventRequest,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    settings = settings_store.get_settings()
    try:
        result = engine.submit_touch(
            story,
            locale,
            session,
            body.targetId,
            body.value,
            max_attempts_override=settings.maxAttemptsPerBeat,
        )
    except StoryEngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _attach_turn_audio(result, speech_service, settings, locale)
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/voice", response_model=TurnResult)
async def set_session_voice(
    session_id: str,
    body: SetVoiceRequest,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    settings = settings_store.get_settings()
    try:
        result = engine.set_voice(story, locale, session, body.voice)
    except StoryEngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _attach_turn_audio(result, speech_service, settings, locale)
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/hint", response_model=TurnResult)
async def request_hint(
    session_id: str,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    speech_service: LocalKannadaSpeechService = Depends(get_speech_service),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    settings = settings_store.get_settings()
    try:
        result = engine.request_hint(story, locale, session)
    except StoryEngineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _attach_turn_audio(result, speech_service, settings, locale)
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/pause", response_model=TurnResult)
async def pause_session(
    session_id: str,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    result = engine.pause_session(story, locale, session)
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/resume", response_model=TurnResult)
async def resume_session(
    session_id: str,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    result = engine.resume_session(story, locale, session)
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/safety-escalate", response_model=TurnResult)
async def escalate_safety(
    session_id: str,
    _body: SafetyEscalateRequest | None = None,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    result = engine.escalate_safety_concern(story, locale, session)
    store.save(result.session)
    settings_store.log_activity(
        ActivityLogEntry(
            eventType="safety_escalation",
            storyId=session.storyId,
            beatId=session.currentBeatId,
            details="ಮಗು ಅಥವಾ ಸಿಸ್ಟಮ್ ಸುರಕ್ಷತಾ ವಿರಾಮವನ್ನು ಸಕ್ರಿಯಗೊಳಿಸಿದೆ",
        )
    )
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/safety-clear", response_model=TurnResult)
async def clear_safety(
    session_id: str,
    x_parent_pin: str | None = Header(default=None),
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    _require_parent_pin(x_parent_pin, settings_store)
    session, story, locale = _load_session_context(session_id, repo, store)
    result = engine.clear_safety_pause(story, locale, session)
    store.save(result.session)
    await hub.broadcast_turn(result)
    return result


@router.post("/api/v1/sessions/{session_id}/complete", response_model=TurnResult)
async def complete_session(
    session_id: str,
    repo: StoryRepository = Depends(get_repo),
    store: SessionStore = Depends(get_store),
    settings_store: SettingsStore = Depends(get_settings_store),
    engine: StoryEngine = Depends(get_engine),
    hub: ConnectionHub = Depends(get_hub),
) -> TurnResult:
    session, story, locale = _load_session_context(session_id, repo, store)
    result = engine.complete_story(story, locale, session)
    store.save(result.session)
    settings_store.log_activity(
        ActivityLogEntry(eventType="story_completed", storyId=session.storyId, details="ಕಥೆ ಪೂರ್ಣಗೊಂಡಿದೆ")
    )
    await hub.broadcast_turn(result)
    return result


@router.websocket("/ws/sessions/{session_id}")
async def session_websocket(websocket: WebSocket, session_id: str) -> None:
    hub: ConnectionHub = websocket.app.state.ws_hub
    await hub.connect(session_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        hub.disconnect(session_id, websocket)
