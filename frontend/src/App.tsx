import { useCallback, useEffect, useState } from "react";
import { BookOpen, Lock, Sparkles } from "lucide-react";
import { stopNarrationAudio } from "./audio/soundEngine";
import { ParentDashboard } from "./components/ParentDashboard/ParentDashboard";
import { StoryComplete } from "./components/StoryComplete/StoryComplete";
import { StoryLibrary } from "./components/StoryLibrary/StoryLibrary";
import { StoryPlayer } from "./components/StoryPlayer/StoryPlayer";
import { storyApi } from "./services/api";
import { KidPreferences, StorySummary, TurnResult } from "./types/story";

const DEFAULT_PREFS: KidPreferences = {
  voiceEnabled: true,
  touchOnlyMode: false,
  autoListenAfterQuestion: true,
  waitTimeoutSeconds: 15,
  trailingSilenceMs: 1100,
  ttsSpeed: 0.9,
  ttsEngine: "mms-tts-kan",
  voiceGender: "female",
  micSensitivity: 0.18,
  calmMode: true
};

export function App() {
  const [mode, setMode] = useState<"kid" | "parent">("kid");
  const [parentPin, setParentPin] = useState<string>("");
  const [showPinPrompt, setShowPinPrompt] = useState(false);
  const [pinInput, setPinInput] = useState("");
  const [pinError, setPinError] = useState<string | null>(null);

  const [stories, setStories] = useState<StorySummary[]>([]);
  const [preferences, setPreferences] = useState<KidPreferences>(DEFAULT_PREFS);
  const [earnedRewards, setEarnedRewards] = useState<string[]>([]);
  const [loadingStories, setLoadingStories] = useState(true);
  const [activeTurn, setActiveTurn] = useState<TurnResult | null>(null);
  const [turnSequence, setTurnSequence] = useState(0);
  const [isBusy, setIsBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshKidData = useCallback(async () => {
    setLoadingStories(true);
    try {
      const [list, prefs, sessions] = await Promise.all([
        storyApi.listStories(false),
        storyApi.getKidPreferences(),
        storyApi.getChildProgress("local_child")
      ]);
      setStories(list);
      setPreferences(prefs);
      const rewards = Array.from(new Set(sessions.flatMap((s) => s.unlockedRewards)));
      setEarnedRewards(rewards);
      setError(null);
    } catch {
      setError("Failed to load stories. Please check that the Python backend is running on port 8080.");
    } finally {
      setLoadingStories(false);
    }
  }, []);

  useEffect(() => {
    void refreshKidData();
  }, [refreshKidData]);

  const runAction = async (fn: () => Promise<TurnResult>) => {
    setIsBusy(true);
    setError(null);
    try {
      const next = await fn();
      setActiveTurn(next);
      setTurnSequence((n) => n + 1);
      if (next.session.unlockedRewards.length > 0) {
        setEarnedRewards((prev) => Array.from(new Set([...prev, ...next.session.unlockedRewards])));
      }
    } catch {
      setError("Something went wrong. Please try again.");
    } finally {
      setIsBusy(false);
    }
  };

  const handleStartStory = (storyId: string) => runAction(() => storyApi.createSession(storyId));

  const handleVerifyPin = async (e: React.FormEvent) => {
    e.preventDefault();
    setPinError(null);
    try {
      const res = await storyApi.verifyParentPin(pinInput.trim());
      if (res.valid) {
        stopNarrationAudio();
        setParentPin(pinInput.trim());
        setPinInput("");
        setShowPinPrompt(false);
        setMode("parent");
      } else {
        setPinError("Incorrect PIN (default: 1234)");
      }
    } catch {
      setPinError("Unable to verify PIN.");
    }
  };

  const handleSwitchToKidsSection = async () => {
    stopNarrationAudio();
    if (mode === "parent") {
      setMode("kid");
      setParentPin("");
      await refreshKidData();
      if (activeTurn && activeTurn.session.status === "safety_paused") {
        setActiveTurn(null);
      }
      return;
    }
    // If already in Kids Section and inside a story, return to Kids Story Library
    if (activeTurn) {
      setActiveTurn(null);
      await refreshKidData();
    }
  };

  const handleOpenParentTab = () => {
    if (mode === "parent") return;
    setPinError(null);
    setPinInput("");
    setShowPinPrompt(true);
  };

  return (
    <div className="app-shell">
      <div className="container">
        <header className="header-bar">
          <h1 className="brand-title">
            <Sparkles size={24} color="#FDE047" /> Story Sprout
          </h1>

          <nav aria-label="Section tabs" style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <button
              type="button"
              className={`btn ${mode === "kid" ? "btn-gold" : "btn-secondary"}`}
              style={{ minHeight: "44px", padding: "0.45rem 0.95rem", fontSize: "0.95rem" }}
              onClick={() => void handleSwitchToKidsSection()}
            >
              <BookOpen size={16} /> Kids Section
            </button>
            <button
              type="button"
              className={`btn ${mode === "parent" ? "btn-gold" : "btn-secondary"}`}
              style={{ minHeight: "44px", padding: "0.45rem 0.95rem", fontSize: "0.95rem" }}
              onClick={handleOpenParentTab}
            >
              <Lock size={16} /> Parent Dashboard
            </button>
          </nav>
        </header>

        {error && (
          <div className="feedback-banner" role="alert" style={{ marginBottom: "1rem", background: "var(--danger-bg)", borderColor: "#fca5a5" }}>
            {error}
          </div>
        )}

        {mode === "parent" ? (
          <ParentDashboard pin={parentPin} onExitToKidMode={handleSwitchToKidsSection} />
        ) : !activeTurn ? (
          <StoryLibrary
            stories={stories}
            earnedRewards={earnedRewards}
            voiceEnabled={preferences.voiceEnabled && !preferences.touchOnlyMode}
            isLoading={loadingStories}
            onSelectStory={(id) => void handleStartStory(id)}
          />
        ) : activeTurn.session.status === "completed" ? (
          <StoryComplete
            turn={activeTurn}
            preferences={preferences}
            onPlayAgain={() => handleStartStory(activeTurn.session.storyId)}
            onBackToLibrary={() => setActiveTurn(null)}
          />
        ) : (
          <StoryPlayer
            turn={activeTurn}
            turnSequence={turnSequence}
            preferences={preferences}
            isBusy={isBusy}
            onAdvance={() => runAction(() => storyApi.advance(activeTurn.session.sessionId))}
            onChoice={(optionId) => runAction(() => storyApi.submitChoice(activeTurn.session.sessionId, optionId))}
            onSubmitVoiceTurn={(audioBlob) => runAction(() => storyApi.submitVoiceTurn(activeTurn.session.sessionId, audioBlob))}
            onSubmitTouch={(targetId, value) =>
              runAction(() => storyApi.submitTouch(activeTurn.session.sessionId, targetId, value))
            }
            onRequestHint={() => runAction(() => storyApi.requestHint(activeTurn.session.sessionId))}
            onVoiceChange={(voice) =>
              runAction(() => storyApi.setSessionVoice(activeTurn.session.sessionId, voice))
            }
            onPause={() => runAction(() => storyApi.pause(activeTurn.session.sessionId))}
            onResume={() => runAction(() => storyApi.resume(activeTurn.session.sessionId))}
            onSafetyEscalate={() => runAction(() => storyApi.escalateSafety(activeTurn.session.sessionId))}
            onOpenParentDashboard={handleOpenParentTab}
            onExitToLibrary={() => setActiveTurn(null)}
          />
        )}

        {/* Parent PIN Gate Modal */}
        {showPinPrompt && (
          <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Parent PIN Gate">
            <div className="modal-panel">
              <h3 style={{ marginTop: 0 }}>Enter Parent PIN</h3>
              <p style={{ color: "var(--text-muted)" }}>
                Enter PIN to manage permissions, Kannada voice settings, and child progress (default: <strong>1234</strong>).
              </p>
              <form onSubmit={(e) => void handleVerifyPin(e)}>
                <input
                  type="password"
                  className="kannada-input"
                  style={{ width: "100%", marginBottom: "0.75rem" }}
                  value={pinInput}
                  onChange={(e) => setPinInput(e.target.value)}
                  placeholder="Enter PIN (1234)"
                  autoFocus
                />
                {pinError && <p style={{ color: "var(--danger-soft)", marginTop: 0 }}>{pinError}</p>}
                <div style={{ display: "flex", gap: "0.5rem", justifyContent: "flex-end" }}>
                  <button type="button" className="btn btn-secondary" onClick={() => setShowPinPrompt(false)}>
                    Cancel
                  </button>
                  <button type="submit" className="btn btn-primary">
                    Unlock
                  </button>
                </div>
              </form>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
