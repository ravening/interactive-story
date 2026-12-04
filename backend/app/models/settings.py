from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field


class ParentSettings(BaseModel):
    voiceEnabled: bool = True
    touchOnlyMode: bool = False
    autoListenAfterQuestion: bool = True
    waitTimeoutSeconds: int = Field(default=15, ge=5, le=45)
    trailingSilenceMs: int = Field(default=1100, ge=600, le=3000)
    # mms-tts-kan measured clearer than svara on 12 story lines (skeleton CER 0.152 vs 0.169)
    # and renders ~15x faster; svara is offered for parents who prefer its voice.
    ttsEngine: Literal["mms-tts-kan", "svara", "browser"] = "mms-tts-kan"
    voiceGender: Literal["female", "male"] = "female"
    ttsSpeed: float = Field(default=0.90, ge=0.70, le=1.20)
    # Stock Whisper models, used when the Vaani checkpoint is not on disk.
    sttModel: str = "mlx-community/whisper-large-v3-turbo"
    # vaani-whisper is a Kannada fine-tune: on this project's clips it measured 0.059 consonant
    # CER against turbo's 0.105, and picked the right branch 12/15 times against 9/15.
    # mlx-whisper is the built-in fallback, so an unplugged drive never breaks a turn.
    sttEngine: Literal["vaani-whisper", "mlx-whisper"] = "vaani-whisper"
    # Empty means KATHE_VAANI_DIR, or /Volumes/T7 1/story-sprout/models/vaani-whisper-kannada.
    sttModelPath: str = ""
    sttLanguageMode: Literal["auto", "kn"] = "auto"
    micSensitivity: float = Field(default=0.18, ge=0.05, le=0.60)
    maxAttemptsPerBeat: int = Field(default=3, ge=1, le=5)
    calmMode: bool = True
    saveTranscripts: bool = False
    retainRawAudio: bool = False
    enabledStories: list[str] = Field(default_factory=lambda: ["muni_and_the_lost_star"])
    # Every story this family has ever seen. Startup reconciliation enables ids that appear
    # on disk for the first time and never touches a story the parent already decided about.
    knownStoryIds: list[str] = Field(default_factory=lambda: ["muni_and_the_lost_star"])
    pronunciationOverrides: dict[str, str] = Field(
        default_factory=lambda: {
            "ಸೂಪರ್": "ತುಂಬಾ ಚೆನ್ನಾಗಿ",
        }
    )


class VerifyPinRequest(BaseModel):
    pin: str


class UpdatePinRequest(BaseModel):
    currentPin: str
    newPin: str = Field(min_length=4, max_length=8)


class ActivityLogEntry(BaseModel):
    id: int | None = None
    eventType: str
    storyId: str | None = None
    beatId: str | None = None
    transcript: str | None = None
    intent: str | None = None
    confidence: float | None = None
    details: str | None = None
    createdAt: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
