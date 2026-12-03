import { Award, BookOpen, Clock, Sparkles } from "lucide-react";
import { StorySummary } from "../../types/story";

interface StoryLibraryProps {
  stories: StorySummary[];
  earnedRewards: string[];
  voiceEnabled: boolean;
  isLoading: boolean;
  onSelectStory: (storyId: string) => void;
}

export function StoryLibrary({
  stories,
  earnedRewards,
  voiceEnabled,
  isLoading,
  onSelectStory
}: StoryLibraryProps) {
  if (isLoading) {
    return (
      <section className="card-cream" aria-live="polite">
        <p style={{ textAlign: "center", fontSize: "1.1rem" }}>Loading stories...</p>
      </section>
    );
  }

  return (
    <section aria-label="Kids Story Library">
      <div className="card-cream" style={{ marginBottom: "1rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.75rem", alignItems: "center" }}>
          <div>
            <h2 style={{ margin: "0 0 0.25rem 0", fontSize: "1.35rem" }}>Kids Story Corner</h2>
            <p style={{ margin: 0, color: "var(--text-muted)" }}>
              {voiceEnabled
                ? "Stories are narrated in Kannada. Listen, speak your answers in Kannada, clap, or tap!"
                : "Touch-only mode is active (microphone disabled by Parent Dashboard)."}
            </p>
          </div>
          {earnedRewards.length > 0 && (
            <div
              style={{
                padding: "0.5rem 0.9rem",
                borderRadius: "999px",
                background: "var(--accent-gold-soft)",
                border: "1px solid var(--accent-gold)",
                display: "inline-flex",
                alignItems: "center",
                gap: "0.4rem",
                fontWeight: 700
              }}
            >
              <Award size={18} color="#B45309" /> Badges Earned: {earnedRewards.length}
            </div>
          )}
        </div>
      </div>

      {stories.length === 0 ? (
        <div className="card-cream" style={{ textAlign: "center" }}>
          <p style={{ fontSize: "1.05rem", margin: "0.5rem 0" }}>
            No stories are currently enabled. Open the Parent Dashboard to enable a story.
          </p>
        </div>
      ) : (
        <div style={{ display: "grid", gap: "1rem" }}>
          {stories.map((story) => (
            <article key={story.storyId} className="card-cream">
              <div className="scene-frame" style={{ marginBottom: "1rem" }}>
                <img src={story.coverIllustration} alt={story.title} />
              </div>

              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.75rem", alignItems: "center", marginBottom: "0.5rem" }}>
                <span style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem", fontSize: "0.95rem", color: "var(--text-muted)" }}>
                  <Clock size={18} /> {story.estimatedDurationMinutes} min
                </span>
                <span style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem", fontSize: "0.95rem", color: "var(--text-muted)" }}>
                  <BookOpen size={18} /> Ages {story.ageRange[0]}–{story.ageRange[1]}
                </span>
                <span style={{ display: "inline-flex", alignItems: "center", gap: "0.3rem", fontSize: "0.95rem", color: "var(--text-muted)" }}>
                  <Sparkles size={18} /> Kannada Audio
                </span>
              </div>

              <h3 style={{ margin: "0 0 0.25rem 0", fontSize: "1.35rem" }}>{story.title}</h3>
              <p style={{ margin: "0 0 1rem 0", color: "var(--text-muted)" }}>{story.subtitle}</p>

              <button
                type="button"
                className="btn btn-primary"
                style={{ width: "100%" }}
                onClick={() => onSelectStory(story.storyId)}
              >
                <Sparkles size={20} /> Start Story
              </button>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
