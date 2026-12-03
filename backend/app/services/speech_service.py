from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import subprocess
import tempfile
import threading
import wave

import numpy as np
from scipy.io import wavfile

from app.engine.kannada_guard import ensure_kannada_only
from app.engine.kannada_pronunciation import prepare_kannada_for_tts
from app.models.story import LocaleBundle, StoryDefinition

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SttResult:
    transcript: str
    is_silence: bool
    language_probability: float
    duration_sec: float
    rms_energy: float


class LocalKannadaSpeechService:
    """
    100% local Kannada TTS (facebook/mms-tts-kan) and Apple Silicon Metal STT (mlx-whisper)
    with ffmpeg pitch-preserving pacing, active-speech trimming, and disk audio caching.
    """

    def __init__(self, cache_dir: Path, content_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.content_dir = content_dir
        self._tts_lock = threading.Lock()
        self._stt_lock = threading.Lock()
        self._tts_model = None
        self._tts_tokenizer = None
        self._stt_warmed = False

    def warmup_models(self, stt_model: str = "mlx-community/whisper-large-v3-turbo") -> None:
        """Warm up local TTS and MLX Whisper in background so first voice turn is fast."""
        try:
            self._ensure_tts_loaded()
        except Exception as exc:
            logger.warning("TTS warmup skipped: %s", exc)
        try:
            import mlx_whisper

            repo_id = stt_model if "/" in stt_model else "mlx-community/whisper-large-v3-turbo"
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

    def synthesize_kannada_wav(
        self,
        text: str,
        speed: float = 0.90,
        pronunciation_overrides: dict[str, str] | None = None,
        output_path: Path | None = None,
    ) -> Path:
        """Synthesize Kannada text to a local WAV file, caching by text + speed + overrides."""
        safe_text = ensure_kannada_only(text)
        prepared = prepare_kannada_for_tts(safe_text, pronunciation_overrides)
        cache_key = hashlib.sha256(f"{prepared}|{speed:.2f}".encode("utf-8")).hexdigest()[:24]
        target_path = output_path or (self.cache_dir / f"{cache_key}.wav")

        if target_path.exists() and target_path.stat().st_size > 1024:
            return target_path

        target_path.parent.mkdir(parents=True, exist_ok=True)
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
            if abs(speed - 1.0) >= 0.03:
                clamped = max(0.70, min(1.30, speed))
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        str(raw_path),
                        "-filter:a",
                        f"atempo={clamped:.2f}",
                        "-ar",
                        "24000",
                        str(target_path),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                raw_path.replace(target_path)
        finally:
            if raw_path.exists():
                raw_path.unlink(missing_ok=True)

        return target_path

    def pre_render_story_audio(
        self,
        story: StoryDefinition,
        locale: LocaleBundle,
        speed: float = 0.90,
        pronunciation_overrides: dict[str, str] | None = None,
        force: bool = False,
    ) -> list[str]:
        """Pre-render all Kannada story beat audio clips onto local disk."""
        generated: list[str] = []
        story_root = self.content_dir / "stories" / story.storyId
        for beat in story.beats:
            if not beat.audioKey:
                continue
            out_path = story_root / beat.audioKey
            if force and out_path.exists():
                out_path.unlink()
            text = locale.resolve_key(beat.textKey)
            self.synthesize_kannada_wav(
                text=text,
                speed=speed,
                pronunciation_overrides=pronunciation_overrides,
                output_path=out_path,
            )
            generated.append(beat.audioKey)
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

    def transcribe_kannada_audio(
        self,
        audio_bytes: bytes,
        filename_hint: str = "utterance.webm",
        model_name: str = "mlx-community/whisper-large-v3-turbo",
        initial_prompt: str | None = None,
    ) -> SttResult:
        """Convert browser audio bytes to 16kHz mono WAV and transcribe strictly in Kannada via MLX Whisper."""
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
            )

            with wave.open(str(wav_path), "rb") as wf:
                frames = wf.readframes(wf.getnframes())
                sr = wf.getframerate() or 16000
                duration_sec = wf.getnframes() / float(sr)

            samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            active_samples, peak_rms = self._trim_active_speech(samples, sr)

            if duration_sec < 0.18 or peak_rms < 0.010:
                return SttResult(
                    transcript="",
                    is_silence=True,
                    language_probability=0.0,
                    duration_sec=round(duration_sec, 2),
                    rms_energy=round(peak_rms, 4),
                )

            import mlx_whisper

            prompt = initial_prompt or "ಕನ್ನಡ ಮಕ್ಕಳ ಕಥೆ: ಹೌದು, ಇಲ್ಲ, ಒಂದು, ಎರಡು, ಮೂರು, ಕ್ಲಿಕ್, ನಕ್ಷತ್ರ, ಹೊಳೆಯುವ ದಾರಿ, ದೊಡ್ಡ ಬಂಡೆ, ಹಾರು."
            repo_id = model_name if "/" in model_name else "mlx-community/whisper-large-v3-turbo"
            with self._stt_lock:
                res = mlx_whisper.transcribe(
                    active_samples,
                    path_or_hf_repo=repo_id,
                    language="kn",
                    condition_on_previous_text=False,
                    initial_prompt=prompt,
                )
                self._stt_warmed = True

            transcript = str(res.get("text", "")).strip()
            return SttResult(
                transcript=transcript,
                is_silence=not bool(transcript),
                language_probability=1.0,
                duration_sec=round(duration_sec, 2),
                rms_energy=round(peak_rms, 4),
            )
        finally:
            src_path.unlink(missing_ok=True)
            wav_path.unlink(missing_ok=True)
