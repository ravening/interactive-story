import { useEffect, useState } from "react";
import { Award, BookOpen, RotateCcw, Star, Volume2 } from "lucide-react";
import { playKannadaNarration, playSfx, stopNarrationAudio } from "../../audio/soundEngine";
import { KidPreferences, TurnResult } from "../../types/story";

interface StoryCompleteProps {
  turn: TurnResult;
  preferences: KidPreferences;
  onPlayAgain: () => Promise<void>;
  onBackToLibrary: () => void;
}

export function StoryComplete({ turn, preferences, onPlayAgain, onBackToLibrary }: StoryCompleteProps) {
  const { currentBeat } = turn;
  const [isSpeaking, setIsSpeaking] = useState(false);

  const playEnding = () => {
    playSfx("celebration");
    void playKannadaNarration(currentBeat.text, {
      audioUrl: currentBeat.audioUrl,
      ttsEngine: preferences.ttsEngine,
      ttsSpeed: preferences.ttsSpeed,
      voice: turn.session.voiceGender ?? preferences.voiceGender,
      onSpeakingChange: setIsSpeaking
    });
  };

  useEffect(() => {
    playEnding();
    return () => {
      stopNarrationAudio();
    };
  }, [currentBeat.id, currentBeat.text, currentBeat.audioUrl]);

  return (
    <section className="card-cream" style={{ textAlign: "center" }} aria-label="Story Complete">
      <div className="scene-frame" style={{ marginBottom: "1rem" }}>
        <img src={currentBeat.illustrationUrl} alt={currentBeat.text} />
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
          <Volume2 size={16} />
          {isSpeaking ? "Speaking Kannada ending..." : "Story Complete"}
        </div>
      </div>

      <div style={{ display: "inline-flex", gap: "0.5rem", justifyContent: "center", marginBottom: "0.5rem" }}>
        <Star size={32} fill="#F59E0B" color="#D97706" />
        <Award size={36} color="#2E6F52" />
        <Star size={32} fill="#F59E0B" color="#D97706" />
      </div>

      <h2 style={{ margin: "0.25rem 0", fontSize: "1.55rem" }}>Great Job! Story Complete</h2>
      <p className="subtitle-box" style={{ textAlign: "left" }} lang="kn">{currentBeat.text}</p>

      {currentBeat.reward && (
        <div
          style={{
            marginTop: "1rem",
            padding: "1rem",
            borderRadius: "var(--radius-md)",
            background: "var(--accent-gold-soft)",
            border: "2px solid var(--accent-gold)"
          }}
        >
          <strong style={{ fontSize: "1.15rem" }}>
            Badge Unlocked: <span lang="kn">{currentBeat.reward.title}</span>
          </strong>
          <p style={{ margin: "0.35rem 0 0 0" }} lang="kn">{currentBeat.reward.description}</p>
        </div>
      )}

      <div className="controls-row" style={{ marginTop: "1.25rem" }}>
        <button type="button" className="btn btn-secondary" onClick={playEnding}>
          <Volume2 size={18} /> Repeat Ending
        </button>
        <button type="button" className="btn btn-primary" style={{ flex: 1 }} onClick={() => void onPlayAgain()}>
          <RotateCcw size={18} /> Play Again (Try Another Path)
        </button>
        <button type="button" className="btn btn-secondary" style={{ flex: 1 }} onClick={onBackToLibrary}>
          <BookOpen size={18} /> Back to Stories
        </button>
      </div>
    </section>
  );
}
