from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import wave

import numpy as np
from scipy.io import wavfile

from app.config import settings
from app.engine.kannada_guard import ensure_kannada_only
from app.engine.kannada_pronunciation import prepare_kannada_for_tts
from app.models.story import LocaleBundle, StoryDefinition
from app.runtime import active_profile
from app.runtime.devices import torch_placement
from app.services.audio_paths import beat_audio_path
from app.services.stt import SttUnavailable
from app.services.stt import describe as describe_stt_backends
from app.services.stt import resolve as resolve_stt_backend
from app.services.svara_tts import SvaraTtsEngine, SvaraUnavailable, svara_available
from app.services.vaani_stt import VaaniUnavailable, VaaniWhisperEngine, vaani_available

logger = logging.getLogger(__name__)

_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_KANNADA_LETTER_RE = re.compile(r"[\u0C80-\u0CFF]")


@dataclass(frozen=True)
class SttResult:
    transcript: str
    is_silence: bool
    language_probability: float
    duration_sec: float
    rms_energy: float
    detected_language: str = "kn"
    has_latin: bool = False
    has_kannada: bool = False


@dataclass(frozen=True)
class VoiceProfile:
    """Pitch treatment applied to the single-speaker Kannada TTS model."""

    name: str
    pitch_ratio: float = 1.0

    @property
    def is_neutral(self) -> bool:
        return abs(self.pitch_ratio - 1.0) < 0.001

    def pitch_filters(self, sample_rate: int) -> list[str]:
        """ffmpeg filters that lower pitch without changing clip duration."""
        if self.is_neutral:
            return []
        shifted_rate = int(round(sample_rate * self.pitch_ratio))
        return [
            f"asetrate={shifted_rate}",
            f"aresample={sample_rate}",
            f"atempo={1.0 / self.pitch_ratio:.4f}",
        ]


# mms measured clearer than svara on real story lines and runs ~15x faster, so it stays the
# default; svara is available when a parent picks it.
DEFAULT_TTS_ENGINE = "mms-tts-kan"
# Empty means "whatever this machine's backend ships by default"; KATHE_STT_MODEL overrides it.
DEFAULT_STT_MODEL = settings.stt_model
# Vaani Kannada Whisper measured about half the errors of turbo on this project's audio.
DEFAULT_STT_ENGINE = "vaani-whisper"

# The parent chooses which *model* hears the child, never which runtime does it. "stock-whisper"
# is served by mlx-whisper, faster-whisper or transformers depending on the machine, which is how
# one settings row keeps working on a laptop that has no MLX.
STOCK_STT_ENGINE = "stock-whisper"
# Older databases and the previous dashboard stored the implementation name.
LEGACY_STT_ENGINES = {"mlx-whisper": STOCK_STT_ENGINE}
# The choices a parent is offered. Named for the model, never for the runtime that serves it.
STT_ENGINES = (DEFAULT_STT_ENGINE, STOCK_STT_ENGINE)


def normalize_stt_engine(engine: str | None) -> str:
    """Map a stored or requested engine onto the current contract."""
    name = (engine or "").strip().lower()
    return LEGACY_STT_ENGINES.get(name, name)


VOICE_PROFILES: dict[str, VoiceProfile] = {
    "female": VoiceProfile(name="female", pitch_ratio=1.0),
    "male": VoiceProfile(name="male", pitch_ratio=0.86),
}


def get_voice_profile(voice: str) -> VoiceProfile:
    return VOICE_PROFILES.get(voice, VOICE_PROFILES["female"])


class LocalKannadaSpeechService:
    """
    100% local Kannada speech, using whatever this machine can actually run.

    The recognizer is chosen at boot from the active runtime profile (see ``app/runtime``), so the
    same code path serves MLX Whisper on Apple Silicon, CTranslate2 elsewhere, and stock
    transformers as the net. TTS is mms-tts-kan everywhere, with svara where MLX is installed.
    Applied on top: ffmpeg pacing, active-speech trimming, and disk audio caching.
    """

    def __init__(self, cache_dir: Path, content_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.content_dir = content_dir
        self._tts_lock = threading.Lock()
        self._stt_lock = threading.Lock()
        self._tts_model = None
        self._tts_tokenizer = None
        self._svara = SvaraTtsEngine()
        self._vaani = VaaniWhisperEngine()
        self._vaani_warned = False
        self._stt_warmed = False
        self._stock_backend = None

    def _stock_whisper(self):
        """The first backend in the active profile's order whose wheels are importable."""
        if self._stock_backend is None:
            profile = active_profile()
            backend = resolve_stt_backend(profile.stt_backends)
            if backend is None:
                raise SttUnavailable(
                    f"no stock Whisper backend is installed; profile '{profile.name}' wanted "
                    f"{', '.join(profile.stt_backends) or 'nothing'}"
                )
            logger.info(
                "Stock Whisper backend: %s (profile %s on %s)",
                backend.name,
                profile.name,
                torch_placement().device,
            )
            self._stock_backend = backend
        return self._stock_backend

    def runtime_summary(self) -> dict[str, object]:
        """What this machine resolved, for the parent dashboard and the logs."""
        profile = active_profile()
        backend = None
        try:
            backend = self._stock_whisper()
        except SttUnavailable:
            pass
        return {
            "profile": profile.name,
            "sttBackends": describe_stt_backends(profile.stt_backends),
            "sttBackend": backend.name if backend else None,
            "ttsEngines": list(profile.tts_backends),
            "device": torch_placement().describe(),
        }

    def warmup_models(
        self,
        stt_model: str = DEFAULT_STT_MODEL,
        stt_engine: str = DEFAULT_STT_ENGINE,
        stt_model_path: str | None = None,
    ) -> None:
        """Warm up local TTS and the configured recognizer so the first voice turn is fast."""
        try:
            self._ensure_tts_loaded()
        except Exception as exc:
            logger.warning("TTS warmup skipped: %s", exc)
        if normalize_stt_engine(stt_engine) == DEFAULT_STT_ENGINE:
            try:
                dummy = np.zeros(16000, dtype=np.float32)
                self._vaani.transcribe(dummy, language="kn")
                self._stt_warmed = True
                return
            except Exception as exc:
                logger.warning("Vaani warmup skipped, stock Whisper will answer: %s", exc)
        try:
            backend = self._stock_whisper()
            model = backend.resolve_model(stt_model)
            with self._stt_lock:
                if not self._stt_warmed:
                    backend.transcribe(
                        np.zeros(4000, dtype=np.float32),
                        model=model,
                        language="kn",
                        initial_prompt=None,
                    )
                    self._stt_warmed = True
        except Exception as exc:
            logger.warning("STT warmup skipped: %s", exc)

    def _ensure_tts_loaded(self) -> None:
        if self._tts_model is not None and self._tts_tokenizer is not None:
            return
        with self._tts_lock:
            if self._tts_model is not None:
                return
            from transformers import AutoTokenizer, VitsModel

            model_id = settings.mms_model_id
            local_only = settings.offline_only
            self._tts_tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_only)
            self._tts_model = VitsModel.from_pretrained(model_id, local_files_only=local_only)
            self._tts_model.eval()

    def synthesize_kannada_wav(
        self,
        text: str,
        speed: float = 0.90,
        voice: str = "female",
        pronunciation_overrides: dict[str, str] | None = None,
        story_lexicon: dict[str, str] | None = None,
        output_path: Path | None = None,
        engine: str | None = None,
    ) -> Path:
        """Synthesize Kannada text to a local WAV file, caching by text, speed, voice and engine."""
        safe_text = ensure_kannada_only(text)
        prepared = prepare_kannada_for_tts(safe_text, pronunciation_overrides, story_lexicon)
        profile = get_voice_profile(voice)
        chosen_engine = (engine or DEFAULT_TTS_ENGINE).lower()
        cache_key = hashlib.sha256(
            f"{prepared}|{speed:.2f}|{profile.name}|{chosen_engine}".encode("utf-8")
        ).hexdigest()[:24]
        target_path = output_path or (self.cache_dir / f"{cache_key}.wav")

        if target_path.exists() and target_path.stat().st_size > 1024:
            return target_path

        target_path.parent.mkdir(parents=True, exist_ok=True)

        if chosen_engine == "svara" and svara_available():
            try:
                self._render_svara(prepared, voice, speed, target_path)
                return target_path
            except SvaraUnavailable as exc:
                # A story turn must never fail because a large model did not load.
                logger.warning("Svara TTS unavailable, using mms instead: %s", exc)

        self._render_mms(prepared, speed, profile, target_path)
        return target_path

    def _render_svara(self, prepared: str, voice: str, speed: float, target_path: Path) -> None:
        """Render one line with Svara; the voice is a real Kannada speaker, no pitch shifting."""
        audio, sample_rate = self._svara.synthesize(prepared, voice)
        peak = float(np.max(np.abs(audio))) if audio.size else 1.0
        audio = audio / max(peak, 1e-5) * 0.88
        pcm16 = (audio * 32767.0).astype(np.int16)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_raw:
            raw_path = Path(tmp_raw.name)
        try:
            wavfile.write(str(raw_path), sample_rate, pcm16)
            # Neutral profile: Svara already has a female and a male speaker, so only speed is applied.
            self.render_voice_clip(raw_path, target_path, VoiceProfile(name=f"svara-{voice}"), speed, sample_rate)
        finally:
            raw_path.unlink(missing_ok=True)

    def _render_mms(self, prepared: str, speed: float, profile: VoiceProfile, target_path: Path) -> None:
        """Small offline fallback: single-speaker VITS, male voice is the same speaker pitched down."""
        self._ensure_tts_loaded()
        import torch

        assert self._tts_tokenizer is not None and self._tts_model is not None
        inputs = self._tts_tokenizer(prepared, return_tensors="pt")
        with torch.no_grad():
            waveform = self._tts_model(**inputs).waveform.squeeze().cpu().numpy()

        peak = float(np.max(np.abs(waveform))) if waveform.size > 0 else 1.0
        if peak > 0:
            waveform = waveform / max(peak, 1e-5) * 0.88
        pcm16 = (waveform * 32767.0).astype(np.int16)
        sample_rate = int(self._tts_model.config.sampling_rate)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_raw:
            raw_path = Path(tmp_raw.name)
        wavfile.write(str(raw_path), sample_rate, pcm16)

        try:
            self.render_voice_clip(raw_path, target_path, profile, speed, sample_rate)
        finally:
            if raw_path.exists():
                raw_path.unlink(missing_ok=True)

    def render_voice_clip(
        self,
        raw_path: Path,
        target_path: Path,
        profile: VoiceProfile,
        speed: float,
        sample_rate: int,
    ) -> None:
        """
        Apply voice profile and speaking speed to a raw TTS clip.

        ffmpeg failures degrade to the unprocessed clip so a story turn never fails
        because of an audio filter problem.
        """
        filters = profile.pitch_filters(sample_rate)
        if abs(speed - 1.0) >= 0.03:
            clamped = max(0.70, min(1.30, speed))
            filters.append(f"atempo={clamped:.2f}")

        if not filters:
            raw_path.replace(target_path)
            return

        try:
            subprocess.run(
                [
                    settings.ffmpeg,
                    "-y",
                    "-i",
                    str(raw_path),
                    "-filter:a",
                    ",".join(filters),
                    "-ar",
                    "24000",
                    str(target_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            logger.warning("Voice rendering failed for profile '%s': %s", profile.name, exc)
            raw_path.replace(target_path)

    def pre_render_story_audio(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        speed: float = 0.90,
        voice: str = "female",
        pronunciation_overrides: dict[str, str] | None = None,
        force: bool = False,
        engine: str | None = None,
    ) -> list[str]:
        """Pre-render all Kannada story beat audio clips for one voice onto local disk."""
        generated: list[str] = []
        story_root = self.content_dir / "stories" / story.storyId
        for beat in story.beats:
            audio_rel = beat_audio_path(beat, voice)
            if not audio_rel:
                continue
            out_path = story_root / audio_rel
            if force and out_path.exists():
                out_path.unlink()
            text = locale.resolve_key(beat.textKey)
            self.synthesize_kannada_wav(
                text=text,
                speed=speed,
                voice=voice,
                pronunciation_overrides=pronunciation_overrides,
                story_lexicon=locale.tts_lexicon(),
                output_path=out_path,
                engine=engine,
            )
            generated.append(audio_rel)
        return generated

    def _trim_active_speech(self, samples: np.ndarray, sample_rate: int = 16000) -> tuple[np.ndarray, float]:
        """
        Compute peak 100ms-window RMS and trim leading/trailing dead silence
        so delayed child utterances are never rejected and Whisper runs fast.
        """
        win = max(1, int(sample_rate * 0.10))
        if samples.size <= win:
            rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size > 0 else 0.0
            return samples, rms

        num_windows = samples.size // win
        trimmed = samples[: num_windows * win].reshape(num_windows, win)
        win_rms = np.sqrt(np.mean(np.square(trimmed), axis=1))
        peak_rms = float(np.max(win_rms))
        active_thresh = max(0.010, peak_rms * 0.18)
        active_idx = np.where(win_rms >= active_thresh)[0]
        if active_idx.size == 0:
            return samples, peak_rms

        start_win = max(0, int(active_idx[0]) - 2)
        end_win = min(num_windows, int(active_idx[-1]) + 3)
        sliced = samples[start_win * win : end_win * win]
        return sliced, peak_rms

    def _decode_audio(self, audio_bytes: bytes, filename_hint: str) -> tuple[np.ndarray, int, float, float]:
        """Convert browser audio to 16kHz mono and return active samples plus timing/energy."""
        suffix = Path(filename_hint).suffix or ".webm"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as src_file:
            src_file.write(audio_bytes)
            src_path = Path(src_file.name)

        wav_path = src_path.with_suffix(".16k.wav")
        try:
            subprocess.run(
                [
                    settings.ffmpeg,
                    "-y",
                    "-i",
                    str(src_path),
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-af",
                    "highpass=f=80,lowpass=f=7600",
                    str(wav_path),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            with wave.open(str(wav_path), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                sr = wf.getframerate() or 16000
                duration_sec = wf.getnframes() / float(sr)

            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            active_samples, peak_rms = self._trim_active_speech(samples, sr)
            return active_samples, sr, duration_sec, peak_rms
        finally:
            src_path.unlink(missing_ok=True)
            wav_path.unlink(missing_ok=True)

    def _run_whisper(
        self,
        samples: np.ndarray,
        model_name: str,
        language: str | None,
        initial_prompt: str | None,
    ) -> tuple[str, str]:
        """Stock Whisper through whichever backend this machine can run."""
        backend = self._stock_whisper()
        model = backend.resolve_model(model_name or DEFAULT_STT_MODEL)
        with self._stt_lock:
            transcript, detected = backend.transcribe(
                samples,
                model=model,
                language=language,
                initial_prompt=initial_prompt,
            )
            self._stt_warmed = True
        return transcript, detected

    def _run_vaani(
        self,
        samples: np.ndarray,
        language: str | None,
        initial_prompt: str | None,
        model_path: str | None,
    ) -> tuple[str, str]:
        self._vaani.model_path = model_path or self._vaani.model_path
        try:
            transcript, detected = self._vaani.transcribe(samples, language, initial_prompt)
            self._stt_warmed = True
            return transcript, detected
        except VaaniUnavailable as exc:
            if not self._vaani_warned:
                logger.warning("Vaani Whisper unavailable, stock Whisper will answer: %s", exc)
                self._vaani_warned = True
            raise

    def _run_recognizer(
        self,
        samples: np.ndarray,
        engine: str,
        model_name: str,
        model_path: str | None,
        language: str | None,
        initial_prompt: str | None,
    ) -> tuple[str, str]:
        """One recognition pass through the configured engine, falling back to stock Whisper."""
        if normalize_stt_engine(engine) == DEFAULT_STT_ENGINE and vaani_available(model_path):
            try:
                return self._run_vaani(samples, language, initial_prompt, model_path)
            except VaaniUnavailable:
                pass
        return self._run_whisper(samples, model_name, language, initial_prompt)

    def _build_stt_result(
        self,
        transcript: str,
        detected_language: str,
        duration_sec: float,
        rms_energy: float,
        language_probability: float = 1.0,
    ) -> SttResult:
        return SttResult(
            transcript=transcript,
            is_silence=not bool(transcript),
            language_probability=language_probability,
            duration_sec=round(duration_sec, 2),
            rms_energy=round(rms_energy, 4),
            detected_language=detected_language,
            has_latin=bool(_LATIN_LETTER_RE.search(transcript)),
            has_kannada=bool(_KANNADA_LETTER_RE.search(transcript)),
        )

    def transcribe_kannada_audio(
        self,
        audio_bytes: bytes,
        filename_hint: str = "utterance.webm",
        model_name: str = DEFAULT_STT_MODEL,
        initial_prompt: str | None = None,
        language_mode: str = "auto",
        engine: str = DEFAULT_STT_ENGINE,
        model_path: str | None = None,
    ) -> SttResult:
        """Single-pass transcription of a child's answer in Kannada or English."""
        return self.transcribe_bilingual(
            audio_bytes=audio_bytes,
            filename_hint=filename_hint,
            model_name=model_name,
            initial_prompt=initial_prompt,
            language_mode=language_mode,
            evaluate=None,
            engine=engine,
            model_path=model_path,
        )

    def transcribe_bilingual(
        self,
        audio_bytes: bytes,
        filename_hint: str = "utterance.webm",
        model_name: str = DEFAULT_STT_MODEL,
        initial_prompt: str | None = None,
        language_mode: str = "auto",
        evaluate: Callable[[str], tuple[bool, float]] | None = None,
        engine: str = DEFAULT_STT_ENGINE,
        model_path: str | None = None,
    ) -> SttResult:
        """
        Transcribe with language auto-detect, then retry once forced-Kannada and once
        forced-English when the answer did not match, keeping the best-scoring pass.

        Children answer in whichever language they think in; Whisper's forced-Kannada
        mode turns "yellow" into Kannada script, so a miss gets a second reading.
        """
        active_samples, _sr, duration_sec, peak_rms = self._decode_audio(audio_bytes, filename_hint)

        if duration_sec < 0.18 or peak_rms < 0.010:
            return self._build_stt_result("", "unknown", duration_sec, peak_rms, language_probability=0.0)

        primary_language = None if language_mode == "auto" else "kn"
        transcript, detected = self._run_recognizer(
            active_samples, engine, model_name, model_path, primary_language, initial_prompt
        )
        best = self._build_stt_result(transcript, detected, duration_sec, peak_rms)

        if evaluate is None or not best.transcript:
            return best

        matched, confidence = evaluate(best.transcript)
        if matched:
            return best

        best_score = confidence
        for forced_language in ("kn", "en"):
            candidate_text, candidate_detected = self._run_recognizer(
                active_samples, engine, model_name, model_path, forced_language, initial_prompt
            )
            candidate = self._build_stt_result(candidate_text, candidate_detected, duration_sec, peak_rms)
            if not candidate.transcript:
                continue
            candidate_matched, candidate_confidence = evaluate(candidate.transcript)
            score = (1.0 if candidate_matched else 0.0) + candidate_confidence
            if score > best_score:
                best_score = score
                best = candidate

        return best
