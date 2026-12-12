import { storyApi } from "../services/api";

let audioCtx: AudioContext | null = null;
let activeAudioElement: HTMLAudioElement | null = null;
let playbackToken = 0;

function getAudioContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  if (!Ctx) return null;
  if (!audioCtx) {
    audioCtx = new Ctx();
  }
  if (audioCtx.state === "suspended") {
    void audioCtx.resume();
  }
  return audioCtx;
}

function playTone(freq: number, durationSec: number, delaySec = 0, type: OscillatorType = "sine", gainVal = 0.14): void {
  const ctx = getAudioContext();
  if (!ctx) return;
  const start = ctx.currentTime + delaySec;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = type;
  osc.frequency.setValueAtTime(freq, start);
  gain.gain.setValueAtTime(0.001, start);
  gain.gain.exponentialRampToValueAtTime(gainVal, start + 0.02);
  gain.gain.exponentialRampToValueAtTime(0.001, start + durationSec);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(start);
  osc.stop(start + durationSec + 0.02);
}

export function playSfx(sfx?: string | null): void {
  if (!sfx) return;
  switch (sfx) {
    case "sparkle":
    case "twinkle":
      playTone(523.25, 0.22, 0, "sine", 0.12);
      playTone(659.25, 0.22, 0.11, "sine", 0.12);
      playTone(783.99, 0.3, 0.22, "sine", 0.12);
      break;
    case "gate_open":
      playTone(392.0, 0.18, 0, "triangle", 0.14);
      playTone(523.25, 0.26, 0.16, "triangle", 0.14);
      break;
    case "stomp":
      playTone(115, 0.2, 0, "triangle", 0.24);
      playTone(85, 0.18, 0.05, "sine", 0.22);
      break;
    case "celebration":
      playTone(523.25, 0.2, 0, "sine", 0.13);
      playTone(659.25, 0.2, 0.14, "sine", 0.13);
      playTone(783.99, 0.2, 0.28, "sine", 0.13);
      playTone(1046.5, 0.45, 0.42, "sine", 0.15);
      break;
    default:
      playTone(440, 0.18, 0, "sine", 0.1);
  }
}

export function stopNarrationAudio(): void {
  playbackToken += 1;
  if (activeAudioElement) {
    activeAudioElement.pause();
    activeAudioElement.currentTime = 0;
    activeAudioElement = null;
  }
  if (typeof window !== "undefined" && "speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
}

function playAudioUrl(url: string, token: number, onSpeakingChange?: (speaking: boolean) => void): Promise<boolean> {
  return new Promise((resolve) => {
    if (token !== playbackToken) {
      resolve(false);
      return;
    }
    const audio = new Audio(url);
    activeAudioElement = audio;
    onSpeakingChange?.(true);
    audio.onended = () => {
      if (activeAudioElement === audio) activeAudioElement = null;
      onSpeakingChange?.(false);
      resolve(true);
    };
    audio.onerror = () => {
      if (activeAudioElement === audio) activeAudioElement = null;
      onSpeakingChange?.(false);
      resolve(false);
    };
    audio.play().catch(() => {
      onSpeakingChange?.(false);
      resolve(false);
    });
  });
}

/**
 * Play local Kannada narration audio and resolve ONLY when speaking completes,
 * enabling strict turn-taking ("speak clearly -> wait for child's answer").
 */
export async function playKannadaNarration(
  text: string,
  options: {
    audioUrl?: string | null;
    ttsEngine?: string;
    ttsSpeed?: number;
    voice?: "female" | "male";
    onSpeakingChange?: (speaking: boolean) => void;
  }
): Promise<void> {
  stopNarrationAudio();
  const token = playbackToken;
  const { audioUrl, ttsEngine = "mms-tts-kan", ttsSpeed = 0.9, voice, onSpeakingChange } = options;

  // 1. Try pre-rendered story clip if present
  if (audioUrl) {
    try {
      const check = await fetch(audioUrl, { method: "HEAD" });
      if (check.ok && token === playbackToken) {
        const played = await playAudioUrl(audioUrl, token, onSpeakingChange);
        if (played) return;
      }
    } catch {
      // Fall through to on-demand local Kannada TTS synthesis
    }
  }

  // 2. Synthesize on demand via the local Python TTS (svara, or the mms fallback).
  //    "browser" skips this and goes straight to the OS voice.
  if (ttsEngine !== "browser" && token === playbackToken) {
    try {
      const res = await storyApi.synthesizeTts(text, ttsSpeed, voice);
      if (token === playbackToken && res.audioUrl) {
        const played = await playAudioUrl(res.audioUrl, token, onSpeakingChange);
        if (played) return;
      }
    } catch {
      // Fall through to local browser kn-IN voice if available
    }
  }

  // 3. Browser speechSynthesis fallback (strictly kn-IN only)
  if (typeof window !== "undefined" && "speechSynthesis" in window && token === playbackToken) {
    const voices = window.speechSynthesis.getVoices();
    const kannadaVoice = voices.find((v) => v.lang.toLowerCase().startsWith("kn"));
    if (kannadaVoice) {
      await new Promise<void>((resolve) => {
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.voice = kannadaVoice;
        utterance.lang = "kn-IN";
        utterance.rate = ttsSpeed;
        utterance.onstart = () => onSpeakingChange?.(true);
        utterance.onend = () => {
          onSpeakingChange?.(false);
          resolve();
        };
        utterance.onerror = () => {
          onSpeakingChange?.(false);
          resolve();
        };
        window.speechSynthesis.speak(utterance);
      });
      return;
    }
  }

  onSpeakingChange?.(false);
}
