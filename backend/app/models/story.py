from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class BeatType(str, Enum):
    NARRATION = "narration"
    CHOICE = "choice"
    SOUND_PROMPT = "sound_prompt"
    MOVEMENT_PROMPT = "movement_prompt"
    COUNTING = "counting"
    SPEECH_QUESTION = "speech_question"
    ENDING = "ending"


class CharacterDef(BaseModel):
    id: str
    nameKey: str


class ChoiceOption(BaseModel):
    id: str
    labelKey: str
    illustration: str | None = None
    setVariable: dict[str, str] = Field(default_factory=dict)


class QuickChoice(BaseModel):
    id: str
    labelKey: str
    value: str | None = None


class InteractionConfig(BaseModel):
    mode: str = "touch_or_speech"
    maxAttempts: int = 3
    expectedSoundEvent: str | None = None
    minSoundCount: int = 1
    targetId: str | None = None
    requiredTaps: int = 1
    expectedNumber: int | None = None
    options: list[ChoiceOption] = Field(default_factory=list)
    quickChoices: list[QuickChoice] = Field(default_factory=list)


class TransitionConfig(BaseModel):
    next: str | None = None
    onSuccess: str | None = None
    onMaxAttempts: str | None = None
    branches: dict[str, str] = Field(default_factory=dict)


class RewardDef(BaseModel):
    id: str
    titleKey: str
    descriptionKey: str


class BeatDefinition(BaseModel):
    id: str
    type: BeatType
    illustration: str
    textKey: str
    hintKey: str | None = None
    audioKey: str | None = None
    sfx: str | None = None
    interaction: InteractionConfig | None = None
    transitions: TransitionConfig = Field(default_factory=TransitionConfig)
    reward: RewardDef | None = None


class StoryDefinition(BaseModel):
    storyId: str
    defaultLanguage: str = "kn-IN"
    supportedLanguages: list[str] = Field(default_factory=lambda: ["kn-IN"])
    ageRange: tuple[int, int] = (4, 7)
    estimatedDurationMinutes: int = 6
    characters: list[CharacterDef] = Field(default_factory=list)
    startBeatId: str
    beats: list[BeatDefinition]

    def beat_map(self) -> dict[str, BeatDefinition]:
        return {b.id: b for b in self.beats}


class LocaleBundle(BaseModel):
    language: str
    title: str
    subtitle: str
    theme: str
    characters: dict[str, str] = Field(default_factory=dict)
    pronunciation: dict[str, Any] = Field(default_factory=dict)
    rewards: dict[str, dict[str, str]] = Field(default_factory=dict)
    feedback: dict[str, Any] = Field(default_factory=dict)
    beats: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def tts_lexicon(self) -> dict[str, str]:
        """Story-level spellings the TTS model reads correctly, keyed by display text."""
        tts = self.pronunciation.get("tts")
        if not isinstance(tts, dict):
            return {}
        return {str(k): str(v) for k, v in tts.items() if k and v}

    def resolve_key(self, dotted_key: str) -> str:
        """Resolve a dotted translation key such as 'beats.intro.narration'."""
        parts = dotted_key.split(".")
        current: Any = self.model_dump()
        for part in parts:
            if not isinstance(current, dict) or part not in current:
                raise KeyError(f"Missing translation key '{dotted_key}' in locale '{self.language}'")
            current = current[part]
        if not isinstance(current, str):
            raise KeyError(f"Translation key '{dotted_key}' did not resolve to string")
        return current


class StorySummary(BaseModel):
    storyId: str
    language: str
    title: str
    subtitle: str
    theme: str
    ageRange: tuple[int, int]
    estimatedDurationMinutes: int
    totalBeats: int
    coverIllustration: str


class ResolvedOptionView(BaseModel):
    id: str
    label: str
    illustrationUrl: str | None = None
    value: str | None = None


class ResolvedBeatView(BaseModel):
    id: str
    type: BeatType
    text: str
    hint: str | None = None
    illustrationUrl: str
    audioUrl: str | None = None
    sfx: str | None = None
    interactionMode: str | None = None
    maxAttempts: int = 3
    requiredTaps: int = 1
    expectedSoundEvent: str | None = None
    targetId: str | None = None
    expectedNumber: int | None = None
    options: list[ResolvedOptionView] = Field(default_factory=list)
    reward: dict[str, str] | None = None
