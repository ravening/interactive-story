import { useEffect, useState } from "react";
import {
  Activity,
  ArrowLeft,
  CheckCircle2,
  FlaskConical,
  KeyRound,
  Mic,
  MicOff,
  Plus,
  RefreshCw,
  Shield,
  Sliders,
  Trash2,
  Volume2,
  X
} from "lucide-react";
import { useVoiceTurnRecorder } from "../../audio/useVoiceTurnRecorder";
import { storyApi } from "../../services/api";
import {
  ActivityLogEntry,
  ParentSettings,
  SessionState,
  SpeechRuntime,
  StorySummary,
  SttTestResult
} from "../../types/story";

interface ParentDashboardProps {
  pin: string;
  onExitToKidMode: () => Promise<void>;
}

type ParentTab = "permissions" | "voice" | "lab" | "activity";

// The backend names the model, not the runtime: "stock-whisper" is MLX on one laptop and
// CTranslate2 on the next, and only the label has to stay stable.
const STT_ENGINE_LABELS: Record<ParentSettings["sttEngine"], string> = {
  "vaani-whisper": "Vaani Kannada (recommended)",
  "stock-whisper": "Whisper large-v3 (built in)"
};

export function ParentDashboard({ pin, onExitToKidMode }: ParentDashboardProps) {
  const [activeTab, setActiveTab] = useState<ParentTab>("permissions");
  const [settings, setSettings] = useState<ParentSettings | null>(null);
  const [allStories, setAllStories] = useState<StorySummary[]>([]);
  const [logs, setLogs] = useState<ActivityLogEntry[]>([]);
  const [progress, setProgress] = useState<SessionState[]>([]);
  const [runtime, setRuntime] = useState<SpeechRuntime | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);

  const [newWord, setNewWord] = useState("");
  const [newPronunciation, setNewPronunciation] = useState("");

  const [selectedStoryId, setSelectedStoryId] = useState("muni_and_the_lost_star");
  const [labWord, setLabWord] = useState("");
  const [labCandidates, setLabCandidates] = useState<string[]>([]);
  const [labBusy, setLabBusy] = useState(false);
  const [voicePreview, setVoicePreview] = useState<"female" | "male" | null>(null);

  const [currentPinInput, setCurrentPinInput] = useState(pin);
  const [newPinInput, setNewPinInput] = useState("");

  const [ttsTestText, setTtsTestText] = useState("ನಮಸ್ಕಾರ ಪುಟ್ಟಾ! ಮುನಿ ಜೊತೆ ಕಥೆ ಕೇಳೋಣ್ವಾ?");
  const [ttsResultUrl, setTtsResultUrl] = useState<string | null>(null);
  const [ttsPreparedText, setTtsPreparedText] = useState<string | null>(null);
  const [storyBeats, setStoryBeats] = useState<Array<{ id: string; type: string; text: string }>>([]);
  const [selectedBeatId, setSelectedBeatId] = useState("count_fruits");
  const [sttResult, setSttResult] = useState<SttTestResult | null>(null);
  const [prerenderBusy, setPrerenderBusy] = useState(false);

  const {
    phase: labMicPhase,
    level: labMicLevel,
    error: labMicError,
    startWaitingForAnswer,
    finishEarlyAndSubmit,
    cancelListening
  } = useVoiceTurnRecorder();

  const loadDashboardData = async () => {
    const [s, stories, logEntries, childProg, detail, speechRuntime] = await Promise.all([
      storyApi.getParentSettings(pin),
      storyApi.listStories(true),
      storyApi.getParentLogs(pin),
      storyApi.getChildProgress("local_child"),
      storyApi.getStoryDetail(selectedStoryId),
      storyApi.getSpeechRuntime()
    ]);
    setSettings(s);
    setAllStories(stories);
    setLogs(logEntries);
    setProgress(childProg);
    setRuntime(speechRuntime);
    const interactive = detail.beats.filter((b) => b.type !== "narration" && b.type !== "ending");
    setStoryBeats(interactive);
    setSelectedBeatId(interactive[0]?.id ?? "");
  };

  useEffect(() => {
    void loadDashboardData();
  }, [pin, selectedStoryId]);

  const handleSaveSettings = async (next: ParentSettings) => {
    setSaving(true);
    setStatusMessage(null);
    try {
      const updated = await storyApi.updateParentSettings(pin, next);
      setSettings(updated);
      setStatusMessage("Parent settings saved.");
    } catch {
      setStatusMessage("Failed to save settings.");
    } finally {
      setSaving(false);
    }
  };

  const toggleStory = (storyId: string) => {
    if (!settings) return;
    const exists = settings.enabledStories.includes(storyId);
    const updated = exists
      ? settings.enabledStories.filter((id) => id !== storyId)
      : [...settings.enabledStories, storyId];
    setSettings({ ...settings, enabledStories: updated });
  };

  const previewVoice = async (voice: "female" | "male") => {
    setVoicePreview(voice);
    setStatusMessage(null);
    try {
      const res = await storyApi.synthesizeTts(
        "ನಮಸ್ಕಾರ ಪುಟ್ಟಾ! ನಾನು ಕಥೆ ಹೇಳುತ್ತೇನೆ. ಕೇಳೋಣ್ವಾ?",
        settings?.ttsSpeed,
        voice
      );
      await new Audio(res.audioUrl).play();
    } catch {
      setStatusMessage("Kannada voice preview failed.");
    } finally {
      setVoicePreview(null);
    }
  };

  const findPronunciationCandidates = async () => {
    if (!labWord.trim()) return;
    setLabBusy(true);
    setStatusMessage(null);
    try {
      const res = await storyApi.pronunciationCandidates(labWord.trim());
      setLabCandidates(res.candidates);
      if (res.candidates.length === 0) {
        setStatusMessage("No simpler spelling found for that word.");
      }
    } catch {
      setStatusMessage("Could not build pronunciation candidates.");
    } finally {
      setLabBusy(false);
    }
  };

  const previewPronunciation = async (text: string) => {
    setStatusMessage(null);
    try {
      const res = await storyApi.synthesizeTts(text, settings?.ttsSpeed, settings?.voiceGender);
      await new Audio(res.audioUrl).play();
    } catch {
      setStatusMessage("Kannada TTS preview failed (text must be in Kannada script).");
    }
  };

  const usePronunciationCandidate = (candidate: string) => {
    if (!settings || !labWord.trim()) return;
    setSettings({
      ...settings,
      pronunciationOverrides: {
        ...settings.pronunciationOverrides,
        [labWord.trim()]: candidate
      }
    });
    setStatusMessage("Added to overrides. Press Save Voice Settings to keep it.");
  };

  const addOverride = () => {
    if (!settings || !newWord.trim() || !newPronunciation.trim()) return;
    setSettings({
      ...settings,
      pronunciationOverrides: {
        ...settings.pronunciationOverrides,
        [newWord.trim()]: newPronunciation.trim()
      }
    });
    setNewWord("");
    setNewPronunciation("");
  };

  const removeOverride = (key: string) => {
    if (!settings) return;
    const copy = { ...settings.pronunciationOverrides };
    delete copy[key];
    setSettings({ ...settings, pronunciationOverrides: copy });
  };

  const handlePrerenderAudio = async (storyId: string) => {
    setPrerenderBusy(true);
    setStatusMessage(null);
    try {
      const res = await storyApi.prerenderAudio(pin, storyId);
      setStatusMessage(`Generated ${res.count} Kannada audio clips locally.`);
    } catch {
      setStatusMessage("Failed to pre-render story audio.");
    } finally {
      setPrerenderBusy(false);
    }
  };

  const handleTtsTest = async () => {
    setStatusMessage(null);
    try {
      const res = await storyApi.synthesizeTts(ttsTestText, settings?.ttsSpeed);
      setTtsPreparedText(res.preparedText);
      setTtsResultUrl(res.audioUrl);
      const audio = new Audio(res.audioUrl);
      await audio.play();
    } catch {
      setStatusMessage("Kannada TTS test failed (input text must be in Kannada script).");
    }
  };

  const handleLabMicStart = () => {
    if (!settings) return;
    setSttResult(null);
    void startWaitingForAnswer({
      waitTimeoutSeconds: settings.waitTimeoutSeconds,
      trailingSilenceMs: settings.trailingSilenceMs,
      micSensitivity: settings.micSensitivity,
      onAudioCaptured: async (blob) => {
        const res = await storyApi.testStt(blob, "muni_and_the_lost_star", selectedBeatId);
        setSttResult(res);
      },
      onWaitTimeout: () => {
        setStatusMessage("No speech detected on the microphone. Please try again.");
      }
    });
  };

  if (!settings) {
    return (
      <div className="card-cream">
        <p>Loading Parent Dashboard...</p>
      </div>
    );
  }

  return (
    <section className="card-cream" aria-label="Parent Dashboard">
      <div className="controls-row" style={{ marginTop: 0, marginBottom: "1rem" }}>
        <div>
          <h2 style={{ margin: 0, fontSize: "1.4rem" }}>Parent Control Dashboard</h2>
          <p style={{ margin: "0.2rem 0 0 0", color: "var(--text-muted)", fontSize: "0.95rem" }}>
            Manage child permissions, Kannada TTS/STT tuning, pronunciation overrides, and progress.
          </p>
        </div>
        <button type="button" className="btn btn-primary" onClick={() => void onExitToKidMode()}>
          <ArrowLeft size={18} /> Back to Kids Section
        </button>
      </div>

      {/* Dashboard navigation tabs */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem", marginBottom: "1rem" }}>
        <button
          type="button"
          className={`btn ${activeTab === "permissions" ? "btn-gold" : "btn-secondary"}`}
          onClick={() => setActiveTab("permissions")}
        >
          <Shield size={18} /> Permissions & Safety
        </button>
        <button
          type="button"
          className={`btn ${activeTab === "voice" ? "btn-gold" : "btn-secondary"}`}
          onClick={() => setActiveTab("voice")}
        >
          <Sliders size={18} /> Voice & Listening
        </button>
        <button
          type="button"
          className={`btn ${activeTab === "lab" ? "btn-gold" : "btn-secondary"}`}
          onClick={() => setActiveTab("lab")}
        >
          <FlaskConical size={18} /> TTS / STT & Intent Lab
        </button>
        <button
          type="button"
          className={`btn ${activeTab === "activity" ? "btn-gold" : "btn-secondary"}`}
          onClick={() => setActiveTab("activity")}
        >
          <Activity size={18} /> Child Progress & Logs
        </button>
      </div>

      {statusMessage && (
        <div className="feedback-banner success" role="status" style={{ marginBottom: "1rem" }}>
          <CheckCircle2 size={18} />
          <span>{statusMessage}</span>
        </div>
      )}

      {/* TAB 1: Permissions & Safety */}
      {activeTab === "permissions" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <h3 style={{ marginTop: 0 }}>Child Permissions</h3>
            <label style={{ display: "flex", alignItems: "center", gap: "0.65rem", marginBottom: "0.65rem" }}>
              <input
                type="checkbox"
                checked={settings.voiceEnabled}
                onChange={(e) => setSettings({ ...settings, voiceEnabled: e.target.checked })}
              />
              <span>Allow voice microphone responses</span>
            </label>

            <label style={{ display: "flex", alignItems: "center", gap: "0.65rem", marginBottom: "0.65rem" }}>
              <input
                type="checkbox"
                checked={settings.touchOnlyMode}
                onChange={(e) => setSettings({ ...settings, touchOnlyMode: e.target.checked })}
              />
              <span>Touch-only mode (disables microphone in Kids Section)</span>
            </label>

            <label style={{ display: "flex", alignItems: "center", gap: "0.65rem", marginBottom: "0.65rem" }}>
              <input
                type="checkbox"
                checked={settings.autoListenAfterQuestion}
                onChange={(e) => setSettings({ ...settings, autoListenAfterQuestion: e.target.checked })}
              />
              <span>Auto-listen and wait for answer right after each Kannada question</span>
            </label>

            <label style={{ display: "flex", alignItems: "center", gap: "0.65rem", marginBottom: "0.65rem" }}>
              <input
                type="checkbox"
                checked={settings.saveTranscripts}
                onChange={(e) => setSettings({ ...settings, saveTranscripts: e.target.checked })}
              />
              <span>Save recognized Kannada transcript logs locally for review</span>
            </label>

            <label style={{ display: "flex", alignItems: "center", gap: "0.65rem", color: "var(--text-muted)" }}>
              <input type="checkbox" checked={false} disabled />
              <span>Do not retain raw audio recordings (always off for privacy)</span>
            </label>
          </div>

          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <h3 style={{ marginTop: 0 }}>Visible Stories for Kids</h3>
            {allStories.map((story) => (
              <label key={story.storyId} style={{ display: "flex", alignItems: "center", gap: "0.65rem", marginBottom: "0.5rem" }}>
                <input
                  type="checkbox"
                  checked={settings.enabledStories.includes(story.storyId)}
                  onChange={() => toggleStory(story.storyId)}
                />
                <span>{story.storyId} — <span lang="kn">{story.title}</span></span>
              </label>
            ))}
          </div>

          <button
            type="button"
            className="btn btn-primary"
            disabled={saving}
            onClick={() => void handleSaveSettings(settings)}
          >
            Save Permissions
          </button>

          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <h3 style={{ marginTop: 0, display: "flex", alignItems: "center", gap: "0.4rem" }}>
              <KeyRound size={18} /> Change Parent PIN
            </h3>
            <div className="kannada-input-row">
              <input
                type="password"
                className="kannada-input"
                placeholder="Current PIN (default: 1234)"
                value={currentPinInput}
                onChange={(e) => setCurrentPinInput(e.target.value)}
              />
              <input
                type="password"
                className="kannada-input"
                placeholder="New PIN (4–8 digits)"
                value={newPinInput}
                onChange={(e) => setNewPinInput(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-secondary"
                onClick={async () => {
                  try {
                    await storyApi.changeParentPin(currentPinInput, newPinInput);
                    setStatusMessage("Parent PIN updated.");
                    setNewPinInput("");
                  } catch {
                    setStatusMessage("Current PIN is incorrect or new PIN must be 4–8 characters.");
                  }
                }}
              >
                Update PIN
              </button>
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: Voice, Pronunciation & Listening */}
      {activeTab === "voice" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <h3 style={{ marginTop: 0 }}>Narrator Voice</h3>
            <p style={{ margin: "0 0 0.6rem 0", color: "var(--text-muted)" }}>
              Female is the default. This is the family baseline; a child can switch voice inside the
              player for that one story, and switching there never changes this setting.
            </p>
            <div role="radiogroup" aria-label="Default narrator voice" style={{ display: "grid", gap: "0.5rem" }}>
              {(["female", "male"] as const).map((voice) => (
                <div key={voice} style={{ display: "flex", alignItems: "center", gap: "0.6rem", flexWrap: "wrap" }}>
                  <label style={{ display: "flex", alignItems: "center", gap: "0.5rem", minHeight: "44px" }}>
                    <input
                      type="radio"
                      name="voiceGender"
                      checked={settings.voiceGender === voice}
                      onChange={() => setSettings({ ...settings, voiceGender: voice })}
                    />
                    <span>{voice === "female" ? "Female (default)" : "Male"}</span>
                  </label>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ minHeight: "44px" }}
                    disabled={voicePreview !== null}
                    onClick={() => void previewVoice(voice)}
                  >
                    <Volume2 size={16} /> {voicePreview === voice ? "Playing..." : "Listen"}
                  </button>
                </div>
              ))}
            </div>
            <small style={{ color: "var(--text-muted)" }}>
              Female is the model's neutral voice; male is the same model pitched down, so it sounds
              different but stays equally clear.
            </small>
          </div>

          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <h3 style={{ marginTop: 0 }}>Answer Recognition</h3>
            <p style={{ margin: "0 0 0.6rem 0", color: "var(--text-muted)" }}>
              Vaani is a Kannada fine-tune that measured about half the recognition errors of stock
              Whisper on this project's own clips. It needs its checkpoint on disk; without it the
              app falls back to the Whisper this machine can run, so a story never gets stuck.
            </p>
            {runtime && (
              <p style={{ margin: "0 0 0.6rem 0", color: "var(--text-muted)" }}>
                This machine ({runtime.profile}) hears answers with {runtime.sttBackend ?? "no recognizer"} on {runtime.device}.
              </p>
            )}
            <div role="radiogroup" aria-label="Answer recognition model" style={{ display: "grid", gap: "0.5rem" }}>
              {(runtime?.sttEngines ?? (Object.keys(STT_ENGINE_LABELS) as Array<ParentSettings["sttEngine"]>)).map((engine) => (
                <label
                  key={engine}
                  style={{ display: "flex", alignItems: "center", gap: "0.5rem", minHeight: "44px" }}
                >
                  <input
                    type="radio"
                    name="sttEngine"
                    checked={settings.sttEngine === engine}
                    onChange={() => setSettings({ ...settings, sttEngine: engine })}
                  />
                  <span>{STT_ENGINE_LABELS[engine]}</span>
                </label>
              ))}
            </div>
          </div>

          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <h3 style={{ marginTop: 0 }}>Pronunciation Lab</h3>
            <p style={{ margin: "0 0 0.6rem 0", color: "var(--text-muted)" }}>
              Type a Kannada word the voice says badly. Listen to a few clearer spellings and pick the
              one that sounds right. Your choice always beats the spelling a story ships with.
            </p>
            <div className="kannada-input-row">
              <input
                type="text"
                className="kannada-input"
                lang="kn"
                placeholder="Kannada word, e.g. ಟ್ವಿ"
                value={labWord}
                onChange={(e) => {
                  setLabWord(e.target.value);
                  setLabCandidates([]);
                }}
              />
              <button
                type="button"
                className="btn btn-secondary"
                disabled={!labWord.trim() || labBusy}
                onClick={() => void findPronunciationCandidates()}
              >
                <FlaskConical size={16} /> {labBusy ? "Thinking..." : "Find clearer spellings"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={!labWord.trim()}
                onClick={() => void previewPronunciation(labWord)}
              >
                <Volume2 size={16} /> Listen to the word
              </button>
            </div>

            {labCandidates.length > 0 && (
              <div style={{ display: "grid", gap: "0.4rem", marginTop: "0.75rem" }}>
                {labCandidates.map((candidate) => (
                  <div
                    key={candidate}
                    style={{
                      display: "flex",
                      justifyContent: "space-between",
                      alignItems: "center",
                      gap: "0.6rem",
                      padding: "0.45rem 0.75rem",
                      background: "var(--surface-warm)",
                      borderRadius: "10px",
                      flexWrap: "wrap"
                    }}
                  >
                    <span lang="kn" style={{ fontSize: "1.1rem" }}>{candidate}</span>
                    <div style={{ display: "flex", gap: "0.4rem" }}>
                      <button
                        type="button"
                        className="btn btn-secondary"
                        style={{ minHeight: "38px", padding: "0.25rem 0.7rem" }}
                        onClick={() => void previewPronunciation(candidate)}
                      >
                        <Volume2 size={15} /> Listen
                      </button>
                      <button
                        type="button"
                        className="btn btn-gold"
                        style={{ minHeight: "38px", padding: "0.25rem 0.7rem" }}
                        onClick={() => usePronunciationCandidate(candidate)}
                      >
                        Use this
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="subtitle-box" style={{ fontSize: "1rem", display: "grid", gap: "0.9rem" }}>
            <h3 style={{ margin: 0 }}>Kannada TTS & Waiting Behavior</h3>

            <label>
              <strong>Kannada Speaking Speed: {settings.ttsSpeed.toFixed(2)}x</strong>
              <input
                type="range"
                min="0.75"
                max="1.15"
                step="0.05"
                value={settings.ttsSpeed}
                onChange={(e) => setSettings({ ...settings, ttsSpeed: Number(e.target.value) })}
                style={{ width: "100%" }}
              />
              <small style={{ color: "var(--text-muted)" }}>0.85x–0.90x gives clearest Kannada pronunciation for young children.</small>
            </label>

            <label>
              <strong>Wait Timeout After Question: {settings.waitTimeoutSeconds} seconds</strong>
              <input
                type="range"
                min="5"
                max="35"
                step="1"
                value={settings.waitTimeoutSeconds}
                onChange={(e) => setSettings({ ...settings, waitTimeoutSeconds: Number(e.target.value) })}
                style={{ width: "100%" }}
              />
            </label>

            <label>
              <strong>Trailing Silence Before Submit: {settings.trailingSilenceMs} ms</strong>
              <input
                type="range"
                min="700"
                max="2600"
                step="100"
                value={settings.trailingSilenceMs}
                onChange={(e) => setSettings({ ...settings, trailingSilenceMs: Number(e.target.value) })}
                style={{ width: "100%" }}
              />
              <small style={{ color: "var(--text-muted)" }}>1100 ms balances snappy response with room for slow counting.</small>
            </label>

            <label>
              <strong>Microphone Sensitivity: {settings.micSensitivity.toFixed(2)}</strong>
              <input
                type="range"
                min="0.08"
                max="0.45"
                step="0.02"
                value={settings.micSensitivity}
                onChange={(e) => setSettings({ ...settings, micSensitivity: Number(e.target.value) })}
                style={{ width: "100%" }}
              />
            </label>

            <label>
              <strong>Max Attempts Per Question: {settings.maxAttemptsPerBeat}</strong>
              <input
                type="range"
                min="1"
                max="5"
                step="1"
                value={settings.maxAttemptsPerBeat}
                onChange={(e) => setSettings({ ...settings, maxAttemptsPerBeat: Number(e.target.value) })}
                style={{ width: "100%" }}
              />
            </label>
          </div>

          {/* Pronunciation overrides */}
          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <h3 style={{ marginTop: 0 }}>Kannada Pronunciation Overrides (for TTS)</h3>
            <div style={{ display: "grid", gap: "0.4rem", marginBottom: "0.75rem" }}>
              {Object.entries(settings.pronunciationOverrides).map(([word, replacement]) => (
                <div
                  key={word}
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    padding: "0.45rem 0.75rem",
                    background: "var(--surface-warm)",
                    borderRadius: "10px"
                  }}
                >
                  <span lang="kn">
                    <strong>{word}</strong> → {replacement}
                  </span>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ minHeight: "36px", padding: "0.25rem 0.6rem" }}
                    onClick={() => removeOverride(word)}
                    aria-label={`Remove ${word}`}
                  >
                    <X size={16} />
                  </button>
                </div>
              ))}
            </div>
            <div className="kannada-input-row">
              <input
                type="text"
                className="kannada-input"
                lang="kn"
                placeholder="Original Kannada word"
                value={newWord}
                onChange={(e) => setNewWord(e.target.value)}
              />
              <input
                type="text"
                className="kannada-input"
                lang="kn"
                placeholder="Clearer phonetic Kannada spelling"
                value={newPronunciation}
                onChange={(e) => setNewPronunciation(e.target.value)}
              />
              <button type="button" className="btn btn-secondary" onClick={addOverride}>
                <Plus size={18} /> Add
              </button>
            </div>
          </div>

          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem" }}>
            <button
              type="button"
              className="btn btn-primary"
              disabled={saving}
              onClick={() => void handleSaveSettings(settings)}
            >
              Save Voice Settings
            </button>

            <label style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              <span style={{ fontWeight: 700 }}>Story</span>
              <select
                className="kannada-input"
                value={selectedStoryId}
                onChange={(e) => setSelectedStoryId(e.target.value)}
                aria-label="Story for audio tools"
              >
                {allStories.map((story) => (
                  <option key={story.storyId} value={story.storyId}>
                    {story.title}
                  </option>
                ))}
              </select>
            </label>

            <button
              type="button"
              className="btn btn-gold"
              disabled={prerenderBusy}
              onClick={() => void handlePrerenderAudio(selectedStoryId)}
            >
              <RefreshCw size={18} /> {prerenderBusy ? "Generating Audio..." : "Re-generate Story Kannada Audio"}
            </button>
          </div>
        </div>
      )}

      {/* TAB 3: TTS / STT / Intent Testing Lab */}
      {activeTab === "lab" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <h3 style={{ marginTop: 0 }}>1. Test Local Kannada TTS</h3>
            <textarea
              className="kannada-input"
              lang="kn"
              style={{ width: "100%", minHeight: "84px" }}
              value={ttsTestText}
              onChange={(e) => setTtsTestText(e.target.value)}
            />
            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", marginTop: "0.75rem", alignItems: "center" }}>
              <button type="button" className="btn btn-primary" onClick={() => void handleTtsTest()}>
                <Volume2 size={18} /> Speak Kannada
              </button>
              {ttsResultUrl && <audio controls src={ttsResultUrl} />}
            </div>
            {ttsPreparedText && (
              <p style={{ margin: "0.5rem 0 0 0", color: "var(--text-muted)" }}>
                Prepared text for TTS: <strong lang="kn">{ttsPreparedText}</strong>
              </p>
            )}
          </div>

          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <h3 style={{ marginTop: 0 }}>2. Test Local Kannada STT & Intent (M1 MLX Whisper)</h3>
            <label style={{ display: "block", marginBottom: "0.65rem" }}>
              <strong>Select a story question beat to test against:</strong>
              <select
                className="kannada-input"
                style={{ width: "100%", marginTop: "0.35rem" }}
                value={selectedBeatId}
                onChange={(e) => setSelectedBeatId(e.target.value)}
              >
                {storyBeats.map((b) => (
                  <option key={b.id} value={b.id}>
                    {b.id} — {b.text.slice(0, 65)}...
                  </option>
                ))}
              </select>
            </label>

            <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", alignItems: "center" }}>
              {labMicPhase === "idle" ? (
                <button type="button" className="btn btn-gold" onClick={handleLabMicStart}>
                  <Mic size={18} /> Record Kannada Answer
                </button>
              ) : (
                <>
                  <button type="button" className="btn btn-primary" onClick={finishEarlyAndSubmit}>
                    Send Now ({labMicPhase})
                  </button>
                  <button type="button" className="btn btn-stop" onClick={cancelListening}>
                    <MicOff size={18} /> Cancel
                  </button>
                </>
              )}
              <div style={{ flex: "1 1 180px" }}>
                <div className="meter-track">
                  <div className="meter-fill" style={{ width: `${Math.round(labMicLevel * 100)}%` }} />
                </div>
              </div>
            </div>
            {labMicError && <p style={{ color: "var(--danger-soft)" }}>{labMicError}</p>}

            {sttResult && (
              <div style={{ marginTop: "0.85rem", padding: "0.85rem", background: "var(--surface-warm)", borderRadius: "12px" }}>
                <p style={{ margin: "0 0 0.35rem 0" }}>
                  <strong>Transcribed Kannada:</strong>{" "}
                  <span lang="kn">{sttResult.isSilence ? "(silence detected)" : sttResult.transcript}</span>
                </p>
                <p style={{ margin: "0 0 0.35rem 0", fontSize: "0.9rem", color: "var(--text-muted)" }}>
                  Duration: {sttResult.durationSec}s · Peak RMS: {sttResult.rmsEnergy}
                </p>
                {sttResult.intent && (
                  <p style={{ margin: 0 }}>
                    <strong>Intent:</strong> {sttResult.intent.intent} ·{" "}
                    <strong>Matched:</strong> {sttResult.intent.matched ? "Yes" : "No"} (
                    {Math.round(sttResult.intent.confidence * 100)}%) — {sttResult.intent.explanation}
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 4: Child Progress & Logs */}
      {activeTab === "activity" && (
        <div style={{ display: "grid", gap: "1rem" }}>
          <div className="subtitle-box" style={{ fontSize: "1rem" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
              <h3 style={{ margin: 0 }}>Child Progress ({progress.length} sessions)</h3>
              <button
                type="button"
                className="btn btn-stop"
                onClick={async () => {
                  await storyApi.clearChildData(pin);
                  await loadDashboardData();
                  setStatusMessage("Cleared all child progress and activity logs.");
                }}
              >
                <Trash2 size={16} /> Clear Child Data
              </button>
            </div>
            <div style={{ display: "grid", gap: "0.5rem", marginTop: "0.75rem" }}>
              {progress.length === 0 ? (
                <p style={{ margin: 0, color: "var(--text-muted)" }}>No story sessions recorded yet.</p>
              ) : (
                progress.slice(0, 10).map((s) => (
                  <div key={s.sessionId} style={{ padding: "0.6rem 0.75rem", background: "var(--surface-warm)", borderRadius: "10px" }}>
                    <strong>{s.storyId}</strong> · Status: {s.status} · Beat: {s.currentBeatId} · Badges:{" "}
                    {s.unlockedRewards.join(", ") || "None"}
                  </div>
                ))
              )}
            </div>
          </div>

          <div className="subtitle-box" style={{ fontSize: "0.95rem" }}>
            <h3 style={{ marginTop: 0 }}>Recent Activity & Safety Logs</h3>
            <div style={{ display: "grid", gap: "0.45rem" }}>
              {logs.length === 0 ? (
                <p style={{ margin: 0, color: "var(--text-muted)" }}>No activity logs yet.</p>
              ) : (
                logs.map((log) => (
                  <div key={log.id} style={{ padding: "0.5rem 0.75rem", background: "var(--surface-warm)", borderRadius: "10px" }}>
                    <strong>{log.eventType}</strong> {log.beatId ? `(${log.beatId})` : ""}
                    {log.transcript ? ` · "${log.transcript}"` : ""}
                    {log.intent ? ` → ${log.intent}` : ""}
                    {log.details ? ` — ${log.details}` : ""}
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
