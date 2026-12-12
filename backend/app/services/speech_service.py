from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import wave

import numpy as np
from scipy.io import wavfile

from app.engine.kannada_guard import ensure_kannada_only
from app.engine.kannada_pronunciation import (
    SEGMENT_PAUSE_SECONDS,
    SentenceSegment,
    prepare_kannada_for_tts,
    split_sentences,
)
from app.models.story import LocaleBundle, StoryDefinition
from app.services.audio_paths import beat_audio_path
from app.services.svara_tts import SvaraTtsEngine, SvaraUnavailable, svara_available
from app.services.vaani_stt import (
    VaaniUnavailable,
    VaaniWhisperEngine,
    looks_hallucinated,
    vaani_available,
)

logger = logging.getLogger(__name__)

_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_KANNADA_LETTER_RE = re.compile(r"[\u0C80-\u0CFF]")
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_.-]")

# A clip this small is a truncated write, not audio (~20 ms at 24 kHz).
MIN_CLIP_BYTES = 1024
# Part of every cache key: bump it when the audio pipeline changes (resampling, filters), so a clip
# rendered by the previous pipeline is re-rendered instead of served.
RENDER_PIPELINE_VERSION = 3
PRERENDER_MANIFEST_VERSION = 1


@dataclass(frozen=True)
class SttResult:
    transcript: str
    is_silence: bool
    # None when the recognizer does not report one: an unmeasured probability is not a certainty.
    language_probability: float | None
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


@dataclass(frozen=True)
class RenderedClip:
    """What a render actually produced: the file, the engine that ran, and its fingerprint."""

    path: Path
    engine: str
    fingerprint: str


class VoiceRenderError(RuntimeError):
    """ffmpeg could not apply the voice profile or the speaking speed."""


# mms measured clearer than svara on real story lines and runs ~15x faster, so it stays the
# default; svara is available when a parent picks it.
DEFAULT_TTS_ENGINE = "mms-tts-kan"
# turbo and large-v3 tie on Kannada accuracy; turbo is faster, so it is the MLX default.
DEFAULT_STT_MODEL = "mlx-community/whisper-large-v3-turbo"
# Vaani Kannada Whisper measured about half the errors of turbo on this project's audio.
DEFAULT_STT_ENGINE = "vaani-whisper"
# The English retry goes to stock Whisper: Vaani is a Kannada fine-tune and cannot read an English
# pass, so forcing "en" into it only spends a pass.
ENGLISH_RETRY_ENGINE = "mlx-whisper"

VOICE_PROFILES: dict[str, VoiceProfile] = {
    "female": VoiceProfile(name="female", pitch_ratio=1.0),
    "male": VoiceProfile(name="male", pitch_ratio=0.86),
}


def get_voice_profile(voice: str) -> VoiceProfile:
    return VOICE_PROFILES.get(voice, VOICE_PROFILES["female"])


def _temp_beside(target_path: Path, suffix: str) -> Path:
    """A unique temp path inside the target's own directory.

    Publishing is then a same-directory rename: atomic for a reader, and never the cross-device
    `EXDEV` failure a rename out of the OS temp directory raises when the target is on another
    volume (an external drive holding the model or the content).
    """
    handle, name = tempfile.mkstemp(
        dir=target_path.parent, prefix=f".{target_path.name}.", suffix=suffix
    )
    os.close(handle)
    return Path(name)


def _clip_is_complete(path: Path) -> bool:
    return path.exists() and path.stat().st_size > MIN_CLIP_BYTES


class LocalKannadaSpeechService:
    """
    100% local Kannada speech: mms-tts-kan by default with Svara as the selectable engine, Vaani
    Kannada Whisper with stock MLX Whisper as its fallback, plus ffmpeg pacing, active-speech
    trimming, and disk audio caching.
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
        if stt_engine == "vaani-whisper":
            # Warm the checkpoint the parent configured, not whichever one the default finds.
            self._vaani.model_path = stt_model_path
            try:
                dummy = np.zeros(16000, dtype=np.float32)
                self._vaani.transcribe(dummy, language="kn")
                self._stt_warmed = True
                return
            except Exception as exc:
                logger.warning("Vaani warmup skipped, MLX Whisper will answer: %s", exc)
        try:
            import mlx_whisper

            repo_id = stt_model if "/" in stt_model else DEFAULT_STT_MODEL
            with self._stt_lock:
                if not self._stt_warmed:
                    dummy = np.zeros(4000, dtype=np.float32)
                    mlx_whisper.transcribe(dummy, path_or_hf_repo=repo_id, language="kn")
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

            self._tts_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-kan", local_files_only=True)
            self._tts_model = VitsModel.from_pretrained("facebook/mms-tts-kan", local_files_only=True)
            self._tts_model.eval()

    def _prepared(
        self,
        text: str,
        pronunciation_overrides: dict[str, str] | None = None,
        story_lexicon: dict[str, str] | None = None,
    ) -> str:
        return prepare_kannada_for_tts(
            ensure_kannada_only(text), pronunciation_overrides, story_lexicon
        )

    def _fingerprint(self, prepared: str, speed: float, voice: str, engine: str) -> str:
        return hashlib.sha256(
            f"{RENDER_PIPELINE_VERSION}|{prepared}|{speed:.2f}|{voice}|{engine}".encode("utf-8")
        ).hexdigest()[:24]

    def _resolved_engine(self, engine: str | None) -> str:
        """The engine that can actually run here, decided before the cache key is computed."""
        requested = (engine or DEFAULT_TTS_ENGINE).lower()
        if requested == "svara" and not svara_available():
            logger.debug("Svara TTS is not installed here; rendering with %s", DEFAULT_TTS_ENGINE)
            return DEFAULT_TTS_ENGINE
        return requested

    def render_fingerprint(
        self,
        text: str,
        speed: float = 0.90,
        voice: str = "female",
        engine: str | None = None,
        pronunciation_overrides: dict[str, str] | None = None,
        story_lexicon: dict[str, str] | None = None,
    ) -> str:
        """Everything that changes what a child hears, as one hash.

        `pre_render_story_audio` records this per clip, so changing the engine, the voice, the
        speed, a pronunciation override or the story lexicon re-renders the clip instead of
        playing yesterday's audio.
        """
        return self._fingerprint(
            self._prepared(text, pronunciation_overrides, story_lexicon),
            speed,
            get_voice_profile(voice).name,
            self._resolved_engine(engine),
        )

    def synthesize_kannada_wav(
        self,
        text: str,
        speed: float = 0.90,
        voice: str = "female",
        pronunciation_overrides: dict[str, str] | None = None,
        story_lexicon: dict[str, str] | None = None,
        output_path: Path | None = None,
        engine: str | None = None,
        force: bool = False,
    ) -> Path:
        """Synthesize Kannada text to a local WAV file, caching by text, speed, voice and engine.

        `force` re-renders over an existing clip instead of returning it, atomically, so a failed
        render leaves the previous clip in place.
        """
        return self._synthesize_line(
            text=text,
            speed=speed,
            voice=voice,
            pronunciation_overrides=pronunciation_overrides,
            story_lexicon=story_lexicon,
            output_path=output_path,
            engine=engine,
            use_cache=not force,
        ).path

    def _synthesize_line(
        self,
        text: str,
        speed: float = 0.90,
        voice: str = "female",
        pronunciation_overrides: dict[str, str] | None = None,
        story_lexicon: dict[str, str] | None = None,
        output_path: Path | None = None,
        engine: str | None = None,
        use_cache: bool = True,
    ) -> RenderedClip:
        """Render one line into a staging file, then publish it with a single rename."""
        prepared = self._prepared(text, pronunciation_overrides, story_lexicon)
        profile = get_voice_profile(voice)
        chosen_engine = self._resolved_engine(engine)
        fingerprint = self._fingerprint(prepared, speed, profile.name, chosen_engine)
        target_path = output_path or (self.cache_dir / f"{fingerprint}.wav")

        if use_cache and _clip_is_complete(target_path):
            return RenderedClip(target_path, chosen_engine, fingerprint)

        target_path.parent.mkdir(parents=True, exist_ok=True)
        staged = _temp_beside(target_path, ".part.wav")
        try:
            rendered_by = chosen_engine
            try:
                if chosen_engine == "svara":
                    self._render_svara(prepared, voice, speed, staged)
                else:
                    self._render_mms(prepared, speed, profile, staged)
            except SvaraUnavailable as exc:
                # A story turn must never fail because a large model did not load. The mms clip is
                # published under mms's own key, so restoring Svara later renders again instead of
                # serving an mms clip from Svara's cache entry.
                logger.warning("Svara TTS unavailable, using %s instead: %s", DEFAULT_TTS_ENGINE, exc)
                rendered_by = DEFAULT_TTS_ENGINE
                self._render_mms(prepared, speed, profile, staged)

            rendered_fingerprint = self._fingerprint(prepared, speed, profile.name, rendered_by)
            publish_to = target_path
            if output_path is None and rendered_by != chosen_engine:
                publish_to = self.cache_dir / f"{rendered_fingerprint}.wav"
            os.replace(staged, publish_to)
            return RenderedClip(publish_to, rendered_by, rendered_fingerprint)
        finally:
            staged.unlink(missing_ok=True)

    @staticmethod
    def _pause_seconds_before_speed(segment: SentenceSegment, speed: float) -> float:
        """Silence to insert after a segment, pre-compensated for the speed stage.

        ``render_voice_clip`` stretches the joined clip by ``1/speed`` (atempo)
        when a speed filter applies, so the inserted silence is shortened by
        the same factor to land on the target output pause.
        """
        target = SEGMENT_PAUSE_SECONDS.get(segment.terminator, 0.0)
        if target <= 0:
            return 0.0
        factor = max(0.70, min(1.30, speed)) if abs(speed - 1.0) >= 0.03 else 1.0
        return target * factor

    @staticmethod
    def _trim_edges(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Drop near-silent lead-in/out (30ms pad kept), so inserted pauses are exact.

        Keeping the sentence terminator in the segment text preserves the
        model's question/exclamation intonation, but the model also spends
        its own variable pause on that token; trimming the silent edges
        removes most of that while leaving the voiced contour intact.
        """
        samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return samples
        win = max(1, int(sample_rate * 0.005))
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak <= 0:
            return samples
        threshold = max(0.004, peak * 0.03)
        active = [
            start
            for start in range(0, samples.size, win)
            if float(np.sqrt(np.mean(np.square(samples[start : start + win])))) >= threshold
        ]
        if not active:
            return samples
        pad = int(sample_rate * 0.03)
        lo = max(0, active[0] - pad)
        hi = min(samples.size, active[-1] + win + pad)
        return samples[lo:hi]

    def _join_segments(
        self,
        rendered: list[tuple[np.ndarray, SentenceSegment]],
        sample_rate: int,
        speed: float,
    ) -> np.ndarray:
        """Concatenate per-sentence waveforms with fixed silences between them."""
        parts: list[np.ndarray] = []
        for index, (waveform, segment) in enumerate(rendered):
            if waveform.size:
                parts.append(self._trim_edges(waveform, sample_rate))
            if index < len(rendered) - 1:
                pause = self._pause_seconds_before_speed(segment, speed)
                if pause > 0:
                    parts.append(np.zeros(int(round(sample_rate * pause)), dtype=np.float32))
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts)

    @staticmethod
    def _normalize_pcm16(waveform: np.ndarray) -> np.ndarray:
        peak = float(np.max(np.abs(waveform))) if waveform.size else 1.0
        if peak > 0:
            waveform = waveform / max(peak, 1e-5) * 0.88
        return (waveform * 32767.0).astype(np.int16)

    def _render_svara(self, prepared: str, voice: str, speed: float, target_path: Path) -> None:
        """Render one line with Svara; the voice is a real Kannada speaker, no pitch shifting.

        Multi-sentence lines render sentence by sentence and are joined with
        fixed silences, because neither engine places a reliable pause at "."
        (VITS samples its duration, so the gap varies run to run).
        """
        segments = split_sentences(prepared) or [SentenceSegment(text=prepared)]
        rendered: list[tuple[np.ndarray, SentenceSegment]] = []
        sample_rate = 24000
        for segment in segments:
            audio, sample_rate = self._svara.synthesize(segment.text, voice)
            rendered.append((audio, segment))
        audio = self._join_segments(rendered, sample_rate, speed)
        pcm16 = self._normalize_pcm16(audio)

        raw_path = _temp_beside(target_path, ".raw.wav")
        try:
            wavfile.write(str(raw_path), sample_rate, pcm16)
            # Neutral profile: Svara already has a female and a male speaker, so only speed is applied.
            self.render_voice_clip(raw_path, target_path, VoiceProfile(name=f"svara-{voice}"), speed, sample_rate)
        finally:
            raw_path.unlink(missing_ok=True)

    def _render_mms_segment(self, segment_text: str) -> np.ndarray:
        """One VITS inference for a single sentence; the lock covers the Metal backend."""
        import torch

        assert self._tts_tokenizer is not None and self._tts_model is not None
        inputs = self._tts_tokenizer(segment_text, return_tensors="pt")
        # The lock covers inference, not just loading: two narration lines on the Metal backend at
        # the same time spike memory and slow each other down.
        with self._tts_lock, torch.no_grad():
            return self._tts_model(**inputs).waveform.squeeze().cpu().numpy()

    def _render_mms(self, prepared: str, speed: float, profile: VoiceProfile, target_path: Path) -> None:
        """Small offline fallback: single-speaker VITS, male voice is the same speaker pitched down."""
        self._ensure_tts_loaded()

        assert self._tts_tokenizer is not None and self._tts_model is not None
        segments = split_sentences(prepared) or [SentenceSegment(text=prepared)]
        rendered = [(self._render_mms_segment(segment.text), segment) for segment in segments]
        sample_rate = int(self._tts_model.config.sampling_rate)
        waveform = self._join_segments(rendered, sample_rate, speed)
        pcm16 = self._normalize_pcm16(waveform)

        raw_path = _temp_beside(target_path, ".raw.wav")
        try:
            wavfile.write(str(raw_path), sample_rate, pcm16)
            self.render_voice_clip(raw_path, target_path, profile, speed, sample_rate)
        finally:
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
        Apply voice profile and speaking speed to a raw TTS clip, publishing it atomically.

        The clip is written beside the target and renamed into place, so a concurrent reader never
        sees half a WAV. ffmpeg failures raise `VoiceRenderError` and leave the target untouched: a
        half-processed clip must not be cached forever under a key that promises the voice and the
        speed that failed.
        """
        filters = profile.pitch_filters(sample_rate)
        if abs(speed - 1.0) >= 0.03:
            clamped = max(0.70, min(1.30, speed))
            filters.append(f"atempo={clamped:.2f}")

        if not filters:
            os.replace(raw_path, target_path)
            return

        rendered = _temp_beside(target_path, ".ffmpeg.wav")
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(raw_path),
                    "-filter:a",
                    ",".join(filters),
                    "-ar",
                    "24000",
                    str(rendered),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=120,
            )
            os.replace(rendered, target_path)
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
            detail = str(exc)
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                detail = exc.stderr.strip().splitlines()[-1]
            logger.warning("Voice rendering failed for profile '%s': %s", profile.name, detail)
            raise VoiceRenderError(f"ffmpeg could not render {raw_path.name}: {detail}") from exc
        finally:
            rendered.unlink(missing_ok=True)

    def _prerender_manifest_path(self, story_id: str, voice: str) -> Path:
        story = _UNSAFE_FILENAME_RE.sub("_", story_id)
        voiced = _UNSAFE_FILENAME_RE.sub("_", voice)
        return self.cache_dir / "prerender" / f"{story}.{voiced}.json"

    def _load_prerender_manifest(self, story_id: str, voice: str) -> dict[str, str]:
        """Fingerprint recorded for each clip the last time this story and voice were rendered."""
        path = self._prerender_manifest_path(story_id, voice)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        clips = payload.get("clips") if isinstance(payload, dict) else None
        if not isinstance(clips, dict):
            return {}
        return {str(name): str(value) for name, value in clips.items()}

    def _save_prerender_manifest(self, story_id: str, voice: str, clips: dict[str, str]) -> None:
        path = self._prerender_manifest_path(story_id, voice)
        path.parent.mkdir(parents=True, exist_ok=True)
        staged = _temp_beside(path, ".tmp")
        try:
            staged.write_text(
                json.dumps(
                    {
                        "version": PRERENDER_MANIFEST_VERSION,
                        "storyId": story_id,
                        "voice": voice,
                        "clips": clips,
                    },
                    ensure_ascii=False,
                    indent=1,
                ),
                encoding="utf-8",
            )
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)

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
        """Pre-render all Kannada story beat audio clips for one voice onto local disk.

        A clip is rendered when `force` is set, when it is missing, or when the fingerprint recorded
        last time no longer matches the text, engine, voice, speed or lexicon of this call. Existing
        clips are replaced atomically, so a failed render never leaves a story without audio.
        """
        generated: list[str] = []
        story_root = self.content_dir / "stories" / story.storyId
        lexicon = locale.tts_lexicon()
        rendered = self._load_prerender_manifest(story.storyId, voice)
        for beat in story.beats:
            audio_rel = beat_audio_path(beat, voice)
            if not audio_rel:
                continue
            out_path = story_root / audio_rel
            text = locale.resolve_key(beat.textKey)
            wanted = self.render_fingerprint(
                text, speed, voice, engine, pronunciation_overrides, lexicon
            )
            if not force and out_path.exists() and rendered.get(audio_rel) == wanted:
                generated.append(audio_rel)
                continue
            clip = self._synthesize_line(
                text=text,
                speed=speed,
                voice=voice,
                pronunciation_overrides=pronunciation_overrides,
                story_lexicon=lexicon,
                output_path=out_path,
                engine=engine,
                use_cache=False,
            )
            rendered[audio_rel] = clip.fingerprint
            self._save_prerender_manifest(story.storyId, voice, rendered)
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

        # Windows start every 100 ms and the last one is usually partial. It still counts: a quiet
        # one-word answer that ends 40 ms before the upload stops lives only there.
        starts = np.arange(0, samples.size, win)
        win_rms = np.array(
            [float(np.sqrt(np.mean(np.square(samples[start : start + win])))) for start in starts]
        )
        peak_rms = float(np.max(win_rms))
        active_thresh = max(0.010, peak_rms * 0.18)
        active_idx = np.where(win_rms >= active_thresh)[0]
        if active_idx.size == 0:
            return samples, peak_rms

        start = max(0, int(starts[active_idx[0]]) - 2 * win)
        end = min(samples.size, int(starts[active_idx[-1]]) + 3 * win)
        return samples[start:end], peak_rms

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
                    "ffmpeg",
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
                timeout=60,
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
        import mlx_whisper

        repo_id = model_name if "/" in model_name else DEFAULT_STT_MODEL
        with self._stt_lock:
            res = mlx_whisper.transcribe(
                samples,
                path_or_hf_repo=repo_id,
                language=language,
                condition_on_previous_text=False,
                initial_prompt=initial_prompt,
            )
            self._stt_warmed = True
        transcript = str(res.get("text", "")).strip()
        detected = str(res.get("language") or language or "kn")
        return transcript, detected

    def _run_vaani(
        self,
        samples: np.ndarray,
        language: str | None,
        initial_prompt: str | None,
        model_path: str | None,
    ) -> tuple[str, str]:
        self._vaani.model_path = model_path
        try:
            transcript, detected = self._vaani.transcribe(samples, language, initial_prompt)
            self._stt_warmed = True
            return transcript, detected
        except VaaniUnavailable as exc:
            if not self._vaani_warned:
                logger.warning("Vaani Whisper unavailable, using MLX Whisper instead: %s", exc)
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
        """One recognition pass through the configured engine, falling back to MLX."""
        if engine == "vaani-whisper" and vaani_available(model_path):
            try:
                return self._run_vaani(samples, language, initial_prompt, model_path)
            except VaaniUnavailable:
                pass
        return self._run_whisper(samples, model_name, language, initial_prompt)

    @staticmethod
    def _clean_transcript(transcript: str, initial_prompt: str | None) -> str:
        """Drop a prompt echo or a looping phrase before the branch evaluator can match it."""
        reason = looks_hallucinated(transcript, initial_prompt)
        if reason:
            # The text itself is a child's speech: log the failure mode, not the words.
            logger.info("Discarding a %s transcript (%d characters)", reason, len(transcript))
            return ""
        return transcript

    def _build_stt_result(
        self,
        transcript: str,
        detected_language: str,
        duration_sec: float,
        rms_energy: float,
        language_probability: float | None = None,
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
        transcript = self._clean_transcript(transcript, initial_prompt)
        best = self._build_stt_result(transcript, detected, duration_sec, peak_rms)

        if evaluate is None or not best.transcript:
            return best

        matched, confidence = evaluate(best.transcript)
        if matched:
            return best

        best_score = confidence
        # Skip a pass that repeats the language the first one already forced, and send the English
        # pass to stock Whisper: Vaani is a Kannada fine-tune and returns Kannada script for English.
        for forced_language, pass_engine in (("kn", engine), ("en", ENGLISH_RETRY_ENGINE)):
            if forced_language == primary_language:
                continue
            candidate_text, candidate_detected = self._run_recognizer(
                active_samples, pass_engine, model_name, model_path, forced_language, initial_prompt
            )
            candidate = self._build_stt_result(
                self._clean_transcript(candidate_text, initial_prompt),
                candidate_detected,
                duration_sec,
                peak_rms,
            )
            if not candidate.transcript:
                continue
            candidate_matched, candidate_confidence = evaluate(candidate.transcript)
            score = (1.0 if candidate_matched else 0.0) + candidate_confidence
            if score > best_score:
                best_score = score
                best = candidate

        return best
