import { useCallback, useEffect, useRef, useState } from "react";

export type VoiceTurnPhase = "idle" | "waiting_for_speech" | "hearing_speech" | "processing";

interface StartTurnOptions {
  waitTimeoutSeconds: number;
  trailingSilenceMs: number;
  micSensitivity: number;
  onAudioCaptured: (blob: Blob) => Promise<void>;
  onWaitTimeout: () => void;
}

/**
 * Adaptive turn-taking voice recorder:
 * 1. Calibrates room noise floor during the first 280ms so fan/ambient noise never stalls stop detection.
 * 2. Waits patiently up to `waitTimeoutSeconds` after a question finishes.
 * 3. Finalizes cleanly `trailingSilenceMs` after the child finishes speaking (or max 7s of active speech).
 */
export function useVoiceTurnRecorder() {
  const [phase, setPhase] = useState<VoiceTurnPhase>("idle");
  const [level, setLevel] = useState(0);
  const [secondsLeft, setSecondsLeft] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const rafRef = useRef<number | null>(null);
  const cancelledRef = useRef<boolean>(false);

  const cleanupMedia = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      try {
        recorderRef.current.stop();
      } catch {
        // Ignore stop error if stream already ended
      }
    }
    recorderRef.current = null;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (ctxRef.current) {
      void ctxRef.current.close();
      ctxRef.current = null;
    }
    setLevel(0);
  }, []);

  const cancelListening = useCallback(() => {
    cancelledRef.current = true;
    cleanupMedia();
    setPhase("idle");
    setSecondsLeft(0);
  }, [cleanupMedia]);

  const finishEarlyAndSubmit = useCallback(() => {
    if (recorderRef.current && recorderRef.current.state === "recording") {
      recorderRef.current.stop();
    }
  }, []);

  const startWaitingForAnswer = useCallback(
    async (opts: StartTurnOptions) => {
      cancelListening();
      cancelledRef.current = false;
      setError(null);

      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
        setError("Microphone recording is not supported in this browser. Please use the buttons below.");
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true
          }
        });
        if (cancelledRef.current) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        const ctx = new AudioContext();
        const source = ctx.createMediaStreamSource(stream);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 512;
        source.connect(analyser);

        const chunks: BlobPart[] = [];
        const recorder = new MediaRecorder(stream);
        recorder.ondataavailable = (ev) => {
          if (ev.data.size > 0) chunks.push(ev.data);
        };

        streamRef.current = stream;
        ctxRef.current = ctx;
        recorderRef.current = recorder;

        let hasSpoken = false;
        let speechFrames = 0;
        const startedAt = Date.now();
        let speechStartedAt = startedAt;
        let lastSpeechAt = startedAt;

        // Calibrate room baseline noise during first 280ms
        let baselineSamples = 0;
        let baselineSum = 0;
        let noiseFloor = 0.008;

        recorder.onstop = async () => {
          cleanupMedia();
          if (cancelledRef.current) {
            setPhase("idle");
            return;
          }
          if (!hasSpoken || chunks.length === 0) {
            setPhase("idle");
            opts.onWaitTimeout();
            return;
          }
          setPhase("processing");
          try {
            const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
            await opts.onAudioCaptured(blob);
          } catch {
            setError("Could not process your voice response. Please try again.");
          } finally {
            setPhase("idle");
          }
        };

        recorder.start(200);
        setPhase("waiting_for_speech");
        setSecondsLeft(opts.waitTimeoutSeconds);

        const buffer = new Uint8Array(analyser.fftSize);
        const tick = () => {
          if (cancelledRef.current) return;
          analyser.getByteTimeDomainData(buffer);
          let sumSq = 0;
          for (let i = 0; i < buffer.length; i += 1) {
            const norm = (buffer[i] - 128) / 128;
            sumSq += norm * norm;
          }
          const rms = Math.sqrt(sumSq / buffer.length);
          setLevel(Math.min(1, rms * 5.0));

          const now = Date.now();
          const elapsedMs = now - startedAt;

          if (elapsedMs < 280) {
            baselineSum += rms;
            baselineSamples += 1;
            noiseFloor = baselineSum / Math.max(1, baselineSamples);
            rafRef.current = requestAnimationFrame(tick);
            return;
          }

          const startThreshold = Math.max(0.022, noiseFloor * 2.4, opts.micSensitivity * 0.16);
          const continueThreshold = Math.max(0.016, noiseFloor * 1.7, opts.micSensitivity * 0.11);
          const activeThreshold = hasSpoken ? continueThreshold : startThreshold;

          if (rms >= activeThreshold) {
            speechFrames += 1;
            lastSpeechAt = now;
            if (!hasSpoken && speechFrames >= 2) {
              hasSpoken = true;
              speechStartedAt = now;
              setPhase("hearing_speech");
            }
          } else {
            speechFrames = Math.max(0, speechFrames - 1);
          }

          if (!hasSpoken) {
            const elapsedSec = elapsedMs / 1000;
            const remaining = Math.max(0, Math.ceil(opts.waitTimeoutSeconds - elapsedSec));
            setSecondsLeft(remaining);
            if (elapsedSec >= opts.waitTimeoutSeconds) {
              recorder.stop();
              return;
            }
          } else {
            const silenceMs = now - lastSpeechAt;
            const speechDurationMs = now - speechStartedAt;
            if (silenceMs >= opts.trailingSilenceMs || speechDurationMs >= 7000) {
              recorder.stop();
              return;
            }
          }

          rafRef.current = requestAnimationFrame(tick);
        };

        rafRef.current = requestAnimationFrame(tick);
      } catch {
        setError("Microphone permission denied. You can use the tap buttons below.");
        cancelListening();
      }
    },
    [cancelListening, cleanupMedia]
  );

  useEffect(() => () => cancelListening(), [cancelListening]);

  return {
    phase,
    level,
    secondsLeft,
    error,
    startWaitingForAnswer,
    finishEarlyAndSubmit,
    cancelListening
  };
}
