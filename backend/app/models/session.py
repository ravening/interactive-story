from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field

from app.models.story import ResolvedBeatView


class SessionStatus(str, Enum):
    CREATED = "created"
    ACTIVE = "active"
    PAUSED = "paused"
    SAFETY_PAUSED = "safety_paused"
    COMPLETED = "completed"


class SessionState(BaseModel):
    sessionId: str
    childProfileId: str = "local_child"
    storyId: str
    language: str = "kn-IN"
    status: SessionStatus = SessionStatus.CREATED
    currentBeatId: str
    voiceGender: Literal["female", "male"] = "female"
    attempts: int = 0
    hintsUsed: int = 0
    tapProgress: int = 0
    completedBeats: list[str] = Field(default_factory=list)
    variables: dict[str, str] = Field(default_factory=dict)
    unlockedRewards: list[str] = Field(default_factory=list)
    startedAt: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    lastActiveAt: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CreateSessionRequest(BaseModel):
    storyId: str
    childProfileId: str = "local_child"
    language: str = "kn-IN"


class SpeechAnswerRequest(BaseModel):
    transcript: str
    confidence: float = 1.0


class ChoiceRequest(BaseModel):
    optionId: str


class SoundEventRequest(BaseModel):
    eventType: str = "clap"
    confidence: float = 1.0
    count: int = 1


class TouchEventRequest(BaseModel):
    targetId: str
    value: str | None = None


class SafetyEscalateRequest(BaseModel):
    reason: str = "child_safety_trigger"


class SetVoiceRequest(BaseModel):
    """Kid-facing voice switch for the current session, not a saved parent setting."""

    voice: Literal["female", "male"]


class IntentSummary(BaseModel):
    intent: str
    matched: bool
    confidence: float = 0.0
    normalizedText: str = ""
    explanation: str = ""
    rawTranscript: str = ""


class TurnResult(BaseModel):
    outcome: str
    feedbackText: str
    feedbackAudioUrl: str | None = None
    praiseText: str | None = None
    praiseAudioUrl: str | None = None
    sfx: str | None = None
    session: SessionState
    currentBeat: ResolvedBeatView
    totalInteractiveSteps: int
    completedInteractiveSteps: int
    intentInfo: IntentSummary | None = None
