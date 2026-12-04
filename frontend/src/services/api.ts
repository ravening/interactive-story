import {
  ActivityLogEntry,
  KidPreferences,
  ParentSettings,
  SessionState,
  SpeechRuntime,
  StorySummary,
  SttTestResult,
  TurnResult
} from "../types/story";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {})
    }
  });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(body || `HTTP ${response.status}`);
  }
  return (await response.json()) as T;
}

export const storyApi = {
  listStories: (includeDisabled = false) =>
    requestJson<StorySummary[]>(`/api/v1/stories?language=kn-IN&includeDisabled=${includeDisabled}`),
  getStoryDetail: (storyId: string) =>
    requestJson<{
      storyId: string;
      title: string;
      beats: Array<{ id: string; type: string; text: string }>;
    }>(`/api/v1/stories/${storyId}`),
  getKidPreferences: () => requestJson<KidPreferences>("/api/v1/kid/preferences"),
  getSpeechRuntime: () => requestJson<SpeechRuntime>("/api/v1/runtime/speech"),
  getChildProgress: (childId = "local_child") =>
    requestJson<SessionState[]>(`/api/v1/children/${childId}/progress`),

  createSession: (storyId: string) =>
    requestJson<TurnResult>("/api/v1/sessions", {
      method: "POST",
      body: JSON.stringify({ storyId, language: "kn-IN", childProfileId: "local_child" })
    }),
  advance: (sessionId: string) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/advance`, { method: "POST" }),
  submitChoice: (sessionId: string, optionId: string) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/choice`, {
      method: "POST",
      body: JSON.stringify({ optionId })
    }),
  submitAnswer: (sessionId: string, transcript: string) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/answer`, {
      method: "POST",
      body: JSON.stringify({ transcript, confidence: 1.0 })
    }),
  submitVoiceTurn: async (sessionId: string, audioBlob: Blob): Promise<TurnResult> => {
    const ext = audioBlob.type.includes("mp4") ? "mp4" : audioBlob.type.includes("ogg") ? "ogg" : "webm";
    const form = new FormData();
    form.append("audio", audioBlob, `utterance.${ext}`);
    const response = await fetch(`/api/v1/sessions/${sessionId}/voice-turn`, {
      method: "POST",
      body: form
    });
    if (!response.ok) {
      throw new Error(await response.text());
    }
    return (await response.json()) as TurnResult;
  },
  submitSound: (sessionId: string, eventType: string, confidence: number, count = 1) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/sound`, {
      method: "POST",
      body: JSON.stringify({ eventType, confidence, count })
    }),
  submitTouch: (sessionId: string, targetId: string, value?: string | null) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/touch`, {
      method: "POST",
      body: JSON.stringify({ targetId, value: value ?? null })
    }),
  setSessionVoice: (sessionId: string, voice: "female" | "male") =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/voice`, {
      method: "POST",
      body: JSON.stringify({ voice })
    }),
  requestHint: (sessionId: string) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/hint`, { method: "POST" }),
  pause: (sessionId: string) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/pause`, { method: "POST" }),
  resume: (sessionId: string) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/resume`, { method: "POST" }),
  escalateSafety: (sessionId: string) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/safety-escalate`, { method: "POST" }),
  clearSafety: (sessionId: string, pin: string) =>
    requestJson<TurnResult>(`/api/v1/sessions/${sessionId}/safety-clear`, {
      method: "POST",
      headers: { "X-Parent-Pin": pin }
    }),

  // Parent Dashboard APIs
  verifyParentPin: (pin: string) =>
    requestJson<{ valid: boolean }>("/api/v1/parent/verify-pin", {
      method: "POST",
      body: JSON.stringify({ pin })
    }),
  getParentSettings: (pin: string) =>
    requestJson<ParentSettings>("/api/v1/parent/settings", {
      headers: { "X-Parent-Pin": pin }
    }),
  updateParentSettings: (pin: string, settings: ParentSettings) =>
    requestJson<ParentSettings>("/api/v1/parent/settings", {
      method: "PUT",
      headers: { "X-Parent-Pin": pin },
      body: JSON.stringify(settings)
    }),
  changeParentPin: (currentPin: string, newPin: string) =>
    requestJson<{ updated: boolean }>("/api/v1/parent/pin", {
      method: "POST",
      body: JSON.stringify({ currentPin, newPin })
    }),
  getParentLogs: (pin: string) =>
    requestJson<ActivityLogEntry[]>("/api/v1/parent/logs?limit=50", {
      headers: { "X-Parent-Pin": pin }
    }),
  clearChildData: (pin: string) =>
    requestJson<{ cleared: boolean }>("/api/v1/parent/child-data", {
      method: "DELETE",
      headers: { "X-Parent-Pin": pin }
    }),
  prerenderAudio: (pin: string, storyId: string) =>
    requestJson<{ storyId: string; generatedFiles: string[]; count: number }>(
      `/api/v1/parent/prerender-audio/${storyId}`,
      {
        method: "POST",
        headers: { "X-Parent-Pin": pin }
      }
    ),
  synthesizeTts: (text: string, speed?: number, voice?: "female" | "male") =>
    requestJson<{ audioUrl: string; preparedText: string }>("/api/v1/speech/tts", {
      method: "POST",
      body: JSON.stringify({ text, speed, voice })
    }),
  pronunciationCandidates: (word: string) =>
    requestJson<{ word: string; candidates: string[] }>("/api/v1/speech/pronunciation-candidates", {
      method: "POST",
      body: JSON.stringify({ word })
    }),
  testStt: async (audioBlob: Blob, storyId?: string, beatId?: string): Promise<SttTestResult> => {
    const ext = audioBlob.type.includes("mp4") ? "mp4" : audioBlob.type.includes("ogg") ? "ogg" : "webm";
    const form = new FormData();
    form.append("audio", audioBlob, `test.${ext}`);
    if (storyId) form.append("storyId", storyId);
    if (beatId) form.append("beatId", beatId);
    const response = await fetch("/api/v1/speech/stt", {
      method: "POST",
      body: form
    });
    if (!response.ok) {
      throw new Error(await response.text());
    }
    return (await response.json()) as SttTestResult;
  }
};
