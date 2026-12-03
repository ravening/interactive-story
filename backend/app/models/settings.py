from datetime import datetime, timezone
from pydantic import BaseModel, Field


class ParentSettings(BaseModel):
    voiceEnabled: bool = True
    touchOnlyMode: bool = False
    autoListenAfterQuestion: bool = True
    waitTimeoutSeconds: int = Field(default=15, ge=5, le=45)
    trailingSilenceMs: int = Field(default=1100, ge=600, le=3000)
    ttsEngine: str = "mms-tts-kan"  # mms-tts-kan | browser
    ttsSpeed: float = Field(default=0.90, ge=0.70, le=1.20)
    sttModel: str = "mlx-community/whisper-large-v3-turbo"
    micSensitivity: float = Field(default=0.18, ge=0.05, le=0.60)
    maxAttemptsPerBeat: int = Field(default=3, ge=1, le=5)
    calmMode: bool = True
    saveTranscripts: bool = False
    retainRawAudio: bool = False
    enabledStories: list[str] = Field(default_factory=lambda: ["muni_and_the_lost_star"])
    pronunciationOverrides: dict[str, str] = Field(
        default_factory=lambda: {
            "ಟ್ವಿಂಕಲ್": "ಟ್ವಿಂಕಲ್",
            "ಟ್ವಿ": "ಟ್ವಿ",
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
