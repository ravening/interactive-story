import { useCallback, useEffect, useState } from "react";
import {
  ArrowRight,
  Footprints,
  Hand,
  HelpCircle,
  Lock,
  Mic,
  MicOff,
  Pause,
  Play,
  RotateCcw,
  ShieldAlert,
  Square,
  Star,
  Volume2,
  VolumeX
} from "lucide-react";
import { playKannadaNarration, playSfx, stopNarrationAudio } from "../../audio/soundEngine";
import { useVoiceTurnRecorder } from "../../audio/useVoiceTurnRecorder";
import { KidPreferences, TurnResult } from "../../types/story";

interface StoryPlayerProps {
  turn: TurnResult;
  turnSequence: number;
  preferences: KidPreferences;
  isBusy: boolean;
  onAdvance: () => Promise<void>;
  onChoice: (optionId: string) => Promise<void>;
  onSubmitVoiceTurn: (audioBlob: Blob) => Promise<void>;
  onSubmitTouch: (targetId: string, value?: string | null) => Promise<void>;
  onRequestHint: () => Promise<void>;
  onVoiceChange: (voice: "female" | "male") => Promise<void>;
  onPause: () => Promise<void>;
  onResume: () => Promise<void>;
  onSafetyEscalate: () => Promise<void>;
  onOpenParentDashboard: () => void;
  onExitToLibrary: () => void;
}

export function StoryPlayer({
  turn,
  turnSequence,
  preferences,
  isBusy,
  onAdvance,
  onChoice,
  onSubmitVoiceTurn,
  onSubmitTouch,
  onRequestHint,
  onVoiceChange,
  onPause,
  onResume,
  onSafetyEscalate,
  onOpenParentDashboard,
  onExitToLibrary
}: StoryPlayerProps) {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [waitBanner, setWaitBanner] = useState<string | null>(null);
  const [praiseBanner, setPraiseBanner] = useState<string | null>(null);
  const [isMuted, setIsMuted] = useState(false);

  const { currentBeat, session, feedbackText, outcome } = turn;
  const isPaused = session.status === "paused";
  const isSafetyPaused = session.status === "safety_paused";
  const canUseVoice = preferences.voiceEnabled && !preferences.touchOnlyMode;

  const {
    phase: voicePhase,
    level: voiceLevel,
    secondsLeft,
    error: voiceError,
    startWaitingForAnswer,
    finishEarlyAndSubmit,
    cancelListening
  } = useVoiceTurnRecorder();

  const isInteractiveBeat = currentBeat.type !== "narration" && currentBeat.type !== "ending";
  const activeVoice = session.voiceGender ?? preferences.voiceGender;
  // Muted means: silent, not listening, and every answer control is inert, so a child can
  // think, talk to a parent, and come back without spending an attempt.
  const canAnswer = !isMuted && !isBusy && !isPaused && !isSafetyPaused;

  const beginWaitingForVoice = useCallback(() => {
    if (!canUseVoice || isMuted || isPaused || isSafetyPaused || !isInteractiveBeat) return;
    setWaitBanner(null);
    void startWaitingForAnswer({
      waitTimeoutSeconds: preferences.waitTimeoutSeconds,
      trailingSilenceMs: preferences.trailingSilenceMs,
      micSensitivity: preferences.micSensitivity,
      onAudioCaptured: async (blob) => {
        await onSubmitVoiceTurn(blob);
      },
      onWaitTimeout: () => {
        setWaitBanner("Still waiting for your Kannada voice answer. Click 'Speak Answer' or speak again.");
      }
    });
  }, [
    canUseVoice,
    isInteractiveBeat,
    isMuted,
    isPaused,
    isSafetyPaused,
    onSubmitVoiceTurn,
    preferences.micSensitivity,
    preferences.trailingSilenceMs,
    preferences.waitTimeoutSeconds,
    startWaitingForAnswer
  ]);

  // Strict Storyteller Flow:
  // 1. Pause mic during narrator speech
  // 2. Speak complete Kannada beat/feedback
  // 3. Narration beats auto-advance smoothly; interactive beats stop & listen via microphone
  useEffect(() => {
    let active = true;
    let autoTimer: number | null = null;

    cancelListening();
    setWaitBanner(null);
    setPraiseBanner(turn.praiseText ?? null);

    if (isPaused || isSafetyPaused) {
      stopNarrationAudio();
      return;
    }

    if (isMuted) {
      stopNarrationAudio();
      cancelListening();
      setIsSpeaking(false);
      return;
    }

    if (turn.sfx) {
      playSfx(turn.sfx);
    }

    const speakAndThenAct = async () => {
      // Praise comes first, so the child hears the answer acknowledged before the next scene.
      if (turn.praiseText) {
        await playKannadaNarration(turn.praiseText, {
          audioUrl: turn.praiseAudioUrl,
          ttsEngine: preferences.ttsEngine,
          ttsSpeed: preferences.ttsSpeed,
          voice: activeVoice,
          onSpeakingChange: (speaking) => {
            if (active) setIsSpeaking(speaking);
          }
        });
        if (!active) return;
        // A breath between "you did it" and the next scene, so the praise
        // lands before the story moves on instead of running straight into it.
        await new Promise((resolve) => window.setTimeout(resolve, 300));
        if (!active) return;
      }

      const isSecondaryFeedback =
        outcome === "retry" || outcome === "hint" || outcome === "progress" || outcome === "silence_wait";
      const spokenText = isSecondaryFeedback ? feedbackText : currentBeat.text;
      const audioUrl = isSecondaryFeedback ? turn.feedbackAudioUrl : currentBeat.audioUrl;

      await playKannadaNarration(spokenText, {
        audioUrl,
        ttsEngine: preferences.ttsEngine,
        ttsSpeed: preferences.ttsSpeed,
        voice: activeVoice,
        onSpeakingChange: (speaking) => {
          if (active) setIsSpeaking(speaking);
        }
      });

      if (!active) return;

      if (currentBeat.type === "narration") {
        autoTimer = window.setTimeout(() => {
          if (active) {
            void onAdvance();
          }
        }, 450);
        return;
      }

      if (canUseVoice && preferences.autoListenAfterQuestion && isInteractiveBeat) {
        beginWaitingForVoice();
      }
    };

    void speakAndThenAct();
    return () => {
      active = false;
      if (autoTimer !== null) {
        window.clearTimeout(autoTimer);
      }
      stopNarrationAudio();
      cancelListening();
    };
  }, [turnSequence, isMuted]);

  const handleStop = () => {
    stopNarrationAudio();
    cancelListening();
    onExitToLibrary();
  };

  const handleRepeat = () => {
    cancelListening();
    if (turn.sfx) playSfx(turn.sfx);
    void playKannadaNarration(currentBeat.text, {
      audioUrl: currentBeat.audioUrl,
      ttsEngine: preferences.ttsEngine,
      ttsSpeed: preferences.ttsSpeed,
      voice: activeVoice,
      onSpeakingChange: setIsSpeaking
    }).then(() => {
      if (canUseVoice && preferences.autoListenAfterQuestion && isInteractiveBeat) {
        beginWaitingForVoice();
      }
    });
  };

  const starsArray = Array.from(
    { length: Math.max(1, turn.totalInteractiveSteps) },
    (_, i) => i < turn.completedInteractiveSteps
  );

  return (
    <section className="card-cream" aria-label="Story Player">
      {/* Top control & progress bar */}
      <div className="controls-row" style={{ marginTop: 0, marginBottom: "0.9rem" }}>
        <div className="stars-row" aria-label={`Progress ${turn.completedInteractiveSteps} of ${turn.totalInteractiveSteps}`}>
          {starsArray.map((earned, idx) => (
            <Star
              key={idx}
              size={24}
              fill={earned ? "#F59E0B" : "transparent"}
              color={earned ? "#D97706" : "#94A3B8"}
            />
          ))}
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.5rem" }}>
          <button
            type="button"
            className={`btn ${isMuted ? "btn-gold" : "btn-secondary"}`}
            style={{ minHeight: "44px" }}
            aria-pressed={isMuted}
            onClick={() => setIsMuted((muted) => !muted)}
            aria-label={isMuted ? "Unmute the story" : "Mute the story so you can think"}
          >
            {isMuted ? <Volume2 size={18} /> : <VolumeX size={18} />} {isMuted ? "Unmute" : "Mute to think"}
          </button>

          <div role="group" aria-label="Narrator voice" style={{ display: "flex", gap: "0.35rem" }}>
            {(["female", "male"] as const).map((voice) => (
              <button
                key={voice}
                type="button"
                className={`btn ${activeVoice === voice ? "btn-gold" : "btn-secondary"}`}
                style={{ minHeight: "44px", padding: "0.4rem 0.8rem" }}
                aria-pressed={activeVoice === voice}
                lang="kn"
                disabled={isBusy || isPaused || isSafetyPaused}
                onClick={() => {
                  if (activeVoice !== voice) void onVoiceChange(voice);
                }}
              >
                {voice === "female" ? "ಹೆಣ್ಣು ಧ್ವನಿ" : "ಗಂಡು ಧ್ವನಿ"}
              </button>
            ))}
          </div>

          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleRepeat}
            aria-label="Repeat narration"
            disabled={isMuted}
          >
            <RotateCcw size={18} /> Repeat
          </button>

          {isPaused ? (
            <button type="button" className="btn btn-primary" onClick={() => void onResume()} disabled={isBusy}>
              <Play size={18} /> Resume
            </button>
          ) : (
            <button type="button" className="btn btn-secondary" onClick={() => void onPause()} disabled={isBusy || isSafetyPaused}>
              <Pause size={18} /> Pause
            </button>
          )}

          <button type="button" className="btn btn-stop" onClick={handleStop} aria-label="Stop story">
            <Square size={18} /> Stop
          </button>
        </div>
      </div>

      {/* Scene illustration */}
      <div
        className={`scene-frame${isSpeaking ? " is-speaking" : ""}${
          voicePhase === "waiting_for_speech" || voicePhase === "hearing_speech" ? " is-listening" : ""
        }${praiseBanner ? " has-praise" : ""}`}
        key={currentBeat.id}
      >
        <img src={currentBeat.illustrationUrl} alt={currentBeat.text} />

        {/* Praise burst: stars fly out when the answer is celebrated */}
        {praiseBanner && (
          <div className="praise-burst" aria-hidden="true" key={turnSequence}>
            {Array.from({ length: 10 }, (_, i) => {
              const angle = (i / 10) * Math.PI * 2;
              const dist = 70 + ((i * 37) % 60);
              return (
                <span
                  key={i}
                  className="praise-star"
                  style={
                    {
                      "--tx": `${Math.round(Math.cos(angle) * dist)}px`,
                      "--ty": `${Math.round(Math.sin(angle) * dist - 30)}px`,
                      "--rot": `${(i * 53) % 260 - 130}deg`,
                      animationDelay: `${(i % 3) * 70}ms`
                    } as React.CSSProperties
                  }
                >
                  <Star size={20} fill="#F59E0B" color="#D97706" />
                </span>
              );
            })}
          </div>
        )}

        {/* Counting beats: the objects pop in one by one as they are counted */}
        {currentBeat.type === "counting" && currentBeat.expectedNumber != null && (
          <div className="count-pops" aria-hidden="true">
            {Array.from({ length: Math.min(currentBeat.expectedNumber, 10) }, (_, i) => (
              <span key={i} className="count-pop" style={{ animationDelay: `${600 + i * 650}ms` }}>
                <Star size={30} fill="#FDE047" color="#B45309" />
              </span>
            ))}
          </div>
        )}

        {/* Movement beats: filled dots show taps still needed */}
        {currentBeat.type === "movement_prompt" && (
          <div className="tap-dots" aria-hidden="true">
            {Array.from({ length: Math.max(1, currentBeat.requiredTaps) }, (_, i) => (
              <span key={i} className={`tap-dot${i < session.tapProgress ? " filled" : ""}`} />
            ))}
          </div>
        )}

        {/* Sound beats: expanding rings while the mic is open */}
        {currentBeat.type === "sound_prompt" &&
          (voicePhase === "waiting_for_speech" || voicePhase === "hearing_speech") && (
            <div className="sound-rings" aria-hidden="true">
              <span /><span /><span />
            </div>
          )}
        <div
          style={{
            position: "absolute",
            bottom: "0.75rem",
            right: "0.75rem",
            background: "rgba(24, 35, 56, 0.88)",
            color: "#FEF3C7",
            padding: "0.35rem 0.85rem",
            borderRadius: "999px",
            display: "inline-flex",
            alignItems: "center",
            gap: "0.45rem",
            fontSize: "0.9rem",
            fontWeight: 700
          }}
        >
          {isSpeaking ? (
            <>
              <Volume2 size={16} /> Speaking Kannada...
            </>
          ) : voicePhase === "waiting_for_speech" ? (
            <>
              <Mic size={16} color="#86EFAC" /> Waiting for Kannada answer ({secondsLeft}s)
            </>
          ) : voicePhase === "hearing_speech" ? (
            <>
              <Mic size={16} color="#FDE047" /> Listening...
            </>
          ) : voicePhase === "processing" || isBusy ? (
            <>Checking answer...</>
          ) : (
            <>
              <Volume2 size={16} /> Kannada Story Audio
            </>
          )}
        </div>
      </div>

      {/* Kannada Subtitles */}
      <div className="subtitle-box" aria-live="polite" lang="kn">
        {currentBeat.text}
      </div>

      {/* Mute / think panel: the child can talk to a grown-up without spending an attempt */}
      {isMuted && (
        <div className="feedback-banner" role="status" style={{ background: "var(--surface-warm)" }}>
          <VolumeX size={18} />
          <span>
            Story is silent. Think about your answer, ask a grown-up, then press{" "}
            <strong>Unmute</strong> to hear the question again.
          </span>
        </div>
      )}

      {/* Processing / Heard Status */}
      {(voicePhase === "processing" || isBusy) && (
        <div className="feedback-banner success" role="status">
          <span>Heard your voice! Checking your Kannada answer...</span>
        </div>
      )}

      {turn.intentInfo?.rawTranscript && voicePhase !== "processing" && !isBusy && (
        <div style={{ marginTop: "0.5rem", fontSize: "0.92rem", color: "var(--text-muted)" }}>
          Heard in Kannada: <strong lang="kn">"{turn.intentInfo.rawTranscript}"</strong>
        </div>
      )}

      {/* Voice-Only Listening Panel (active for all question/sound/movement beats when voice is enabled) */}
      {isInteractiveBeat && canUseVoice && !isMuted && !isPaused && !isSafetyPaused && (
        <div
          style={{
            marginTop: "0.75rem",
            padding: "0.85rem 1rem",
            borderRadius: "var(--radius-md)",
            background: "var(--surface-warm)",
            border: "2px solid var(--border-warm)",
            display: "grid",
            gap: "0.55rem"
          }}
        >
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.65rem", alignItems: "center" }}>
            {voicePhase === "idle" ? (
              <button type="button" className="btn btn-gold" onClick={beginWaitingForVoice} disabled={!canAnswer || isSpeaking}>
                <Mic size={18} /> {isSpeaking ? "Listen first..." : "Speak Kannada Answer"}
              </button>
            ) : (
              <>
                <button type="button" className="btn btn-primary" onClick={finishEarlyAndSubmit} disabled={voicePhase === "processing" || !canAnswer}>
                  Done Speaking
                </button>
                <button type="button" className="btn btn-stop" onClick={cancelListening} disabled={voicePhase === "processing"}>
                  <MicOff size={18} /> Stop Mic
                </button>
              </>
            )}

            <div style={{ flex: "1 1 180px" }}>
              <div className="meter-track" aria-label="Microphone level">
                <div className="meter-fill" style={{ width: `${Math.round(voiceLevel * 100)}%` }} />
              </div>
            </div>
          </div>

          {voicePhase === "waiting_for_speech" && (
            <small style={{ color: "var(--text-ink)", fontWeight: 600 }}>
              Speak your answer or make the sound in Kannada — listening patiently ({secondsLeft}s)
            </small>
          )}
          {voicePhase === "hearing_speech" && (
            <small style={{ color: "var(--accent-moss)", fontWeight: 700 }}>
              Hearing you! Keep speaking — it will process automatically right after you finish.
            </small>
          )}
          {voiceError && <small style={{ color: "var(--danger-soft)", fontWeight: 700 }}>{voiceError}</small>}
        </div>
      )}

      {/* Praise Banner: a correct answer is celebrated before the next scene */}
      {praiseBanner && (
        <div className="feedback-banner success" role="status">
          <Star size={18} fill="#F59E0B" color="#D97706" />
          <span lang="kn">{praiseBanner}</span>
        </div>
      )}

      {/* Feedback Banner */}
      {(waitBanner ||
        outcome === "retry" ||
        outcome === "hint" ||
        outcome === "progress" ||
        outcome === "fallback_advanced" ||
        outcome === "repeat" ||
        outcome === "silence_wait" ||
        isPaused) && (
        <div className={`feedback-banner ${outcome === "progress" ? "success" : ""}`} role="status">
          <span>{waitBanner || (isPaused ? "Story paused. Click Resume when ready." : feedbackText)}</span>
        </div>
      )}

      {/* Safety Pause Card */}
      {isSafetyPaused ? (
        <div className="card-cream" style={{ marginTop: "1rem", background: "var(--surface-warm)" }}>
          <h3 style={{ marginTop: 0 }}>Grown-Up Help Needed</h3>
          <p lang="kn">{feedbackText}</p>
          <button type="button" className="btn btn-gold" onClick={onOpenParentDashboard}>
            <Lock size={18} /> Open Parent Dashboard
          </button>
        </div>
      ) : (
        <>
          {currentBeat.type === "narration" && (
            <div style={{ marginTop: "0.9rem", display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem" }}>
              <span style={{ color: "var(--text-muted)", fontWeight: 600 }}>
                {isSpeaking ? "Listening to Kannada narration (auto-continues)..." : "Moving to next scene..."}
              </span>
              <button
                type="button"
                className="btn btn-secondary"
                style={{ minHeight: "42px", padding: "0.4rem 0.9rem", fontSize: "0.92rem" }}
                onClick={() => void onAdvance()}
                disabled={!canAnswer}
              >
                Skip <ArrowRight size={16} />
              </button>
            </div>
          )}

          {/* Visual Choice Cards: display-only in Voice mode, clickable ONLY if parent enabled Touch-Only mode */}
          {currentBeat.type === "choice" && (
            <div className="choice-grid">
              {currentBeat.options.map((opt, idx) =>
                canUseVoice ? (
                  <div
                    key={opt.id}
                    className="choice-card choice-pop"
                    style={{ cursor: "default", animationDelay: `${idx * 110}ms` }}
                  >
                    {opt.illustrationUrl && <img src={opt.illustrationUrl} alt={opt.label} />}
                    <span lang="kn">{opt.label}</span>
                  </div>
                ) : (
                  <button
                    key={opt.id}
                    type="button"
                    className="choice-card choice-pop"
                    style={{ animationDelay: `${idx * 110}ms` }}
                    disabled={!canAnswer}
                    onClick={() => void onChoice(opt.id)}
                  >
                    {opt.illustrationUrl && <img src={opt.illustrationUrl} alt={opt.label} />}
                    <span lang="kn">{opt.label}</span>
                  </button>
                )
              )}
            </div>
          )}

          {/* Touch-only accessibility fallbacks shown ONLY when Parent enables touchOnlyMode */}
          {!canUseVoice && currentBeat.type === "movement_prompt" && (
            <div style={{ marginTop: "1rem", display: "grid", gap: "0.75rem" }}>
              <button
                type="button"
                className="stomp-drum"
                disabled={!canAnswer}
                onClick={() => {
                  playSfx("stomp");
                  void onSubmitTouch(currentBeat.targetId ?? "stomp_drum");
                }}
              >
                {(currentBeat.targetId ?? "").includes("stomp") ? <Footprints size={34} /> : <Hand size={34} />}
                <span lang="kn">ತಟ್ಟು! ({session.tapProgress} / {currentBeat.requiredTaps})</span>
              </button>
            </div>
          )}

          {!canUseVoice && (currentBeat.type === "sound_prompt" || currentBeat.type === "counting" || currentBeat.type === "speech_question") && (
            <div style={{ marginTop: "1rem" }}>
              <div className="choice-grid" style={{ marginTop: 0 }}>
                {currentBeat.options.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className="btn btn-gold"
                    disabled={!canAnswer}
                    onClick={() => void onSubmitTouch(opt.id, opt.value)}
                  >
                    <span lang="kn">{opt.label}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* Bottom controls */}
          <div className="controls-row">
            {isInteractiveBeat ? (
              <button type="button" className="btn btn-secondary" onClick={() => void onRequestHint()} disabled={!canAnswer}>
                <HelpCircle size={18} /> Hint
              </button>
            ) : (
              <span />
            )}

            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => void onSafetyEscalate()}
              disabled={isBusy}
            >
              <ShieldAlert size={18} /> Pause for Grown-Up
            </button>
          </div>
        </>
      )}
    </section>
  );
}
