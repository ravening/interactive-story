export type BeatType =
  | "narration"
  | "choice"
  | "sound_prompt"
  | "movement_prompt"
  | "counting"
  | "speech_question"
  | "ending";

export type SessionStatus =
  | "created"
  | "active"
  | "paused"
  | "safety_paused"
  | "completed";

export interface StorySummary {
  storyId: string;
  language: string;
  title: string;
  subtitle: string;
  theme: string;
  ageRange: [number, number];
  estimatedDurationMinutes: number;
  totalBeats: number;
  coverIllustration: string;
}

export interface ResolvedOption {
  id: string;
  label: string;
  illustrationUrl?: string | null;
  value?: string | null;
}

export interface ResolvedBeat {
  id: string;
  type: BeatType;
  text: string;
  hint?: string | null;
  illustrationUrl: string;
  audioUrl?: string | null;
  sfx?: string | null;
  interactionMode?: string | null;
  maxAttempts: number;
  requiredTaps: number;
  expectedSoundEvent?: string | null;
  options: ResolvedOption[];
  reward?: {
    id: string;
    title: string;
    description: string;
  } | null;
}

export interface SessionState {
  sessionId: string;
  childProfileId: string;
  storyId: string;
  language: string;
  status: SessionStatus;
  currentBeatId: string;
  voiceGender?: "female" | "male";
  attempts: number;
  hintsUsed: number;
  tapProgress: number;
  completedBeats: string[];
  variables: Record<string, string>;
  unlockedRewards: string[];
  startedAt?: string;
  lastActiveAt?: string;
}

export interface IntentSummary {
  intent: string;
  matched: boolean;
  confidence: number;
  normalizedText: string;
  explanation: string;
  rawTranscript: string;
}

export interface TurnResult {
  outcome: string;
  feedbackText: string;
  feedbackAudioUrl?: string | null;
  praiseText?: string | null;
  praiseAudioUrl?: string | null;
  sfx?: string | null;
  session: SessionState;
  currentBeat: ResolvedBeat;
  totalInteractiveSteps: number;
  completedInteractiveSteps: number;
  intentInfo?: IntentSummary | null;
}

export interface KidPreferences {
  voiceEnabled: boolean;
  touchOnlyMode: boolean;
  autoListenAfterQuestion: boolean;
  waitTimeoutSeconds: number;
  trailingSilenceMs: number;
  ttsSpeed: number;
  ttsEngine: "svara" | "mms-tts-kan" | "browser";
  voiceGender: "female" | "male";
  micSensitivity: number;
  calmMode: boolean;
}

export interface ParentSettings extends KidPreferences {
  sttModel: string;
  sttEngine: "vaani-whisper" | "stock-whisper";
  sttModelPath: string;
  maxAttemptsPerBeat: number;
  saveTranscripts: boolean;
  retainRawAudio: boolean;
  enabledStories: string[];
  pronunciationOverrides: Record<string, string>;
}

export interface SpeechBackendInfo {
  name: string;
  available: boolean;
  detail: string;
}

export interface SpeechRuntime {
  profile: string;
  sttBackends: SpeechBackendInfo[];
  sttBackend: string | null;
  ttsEngines: string[];
  device: string;
  sttEngines: Array<"vaani-whisper" | "stock-whisper">;
}

export interface ActivityLogEntry {
  id: number;
  eventType: string;
  storyId?: string | null;
  beatId?: string | null;
  transcript?: string | null;
  intent?: string | null;
  confidence?: number | null;
  details?: string | null;
  createdAt: string;
}

export interface SttTestResult {
  transcript: string;
  isSilence: boolean;
  durationSec: number;
  rmsEnergy: number;
  languageProbability: number;
  intent?: {
    intent: string;
    matched: boolean;
    confidence: number;
    normalizedText: string;
    explanation: string;
  } | null;
}
