import { useCallback, useEffect, useRef, useState } from "react";

interface UseClapDetectorResult {
  isListening: boolean;
  level: number;
  error: string | null;
  startListening: () => Promise<void>;
  stopListening: () => void;
}

/**
 * Local-only Web Audio API transient/clap detector.
 * Audio stays inside the browser AudioContext and is never recorded or uploaded.
 */
export function useClapDetector(onTransientDetected: (confidence: number) => void): UseClapDetectorResult {
  const [isListening, setIsListening] = useState(false);
  const [level, setLevel] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const streamRef = useRef<MediaStream | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastTriggerRef = useRef<number>(0);

  const stopListening = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (ctxRef.current) {
      void ctxRef.current.close();
      ctxRef.current = null;
    }
    setIsListening(false);
    setLevel(0);
  }, []);

  const startListening = useCallback(async () => {
    setError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setError("Microphone is not supported in this browser. Use the tap button below.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const ctx = new AudioContext();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      source.connect(analyser);

      const buffer = new Uint8Array(analyser.fftSize);
      streamRef.current = stream;
      ctxRef.current = ctx;
      setIsListening(true);

      const tick = () => {
        analyser.getByteTimeDomainData(buffer);
        let peak = 0;
        for (let i = 0; i < buffer.length; i += 1) {
          const deviation = Math.abs(buffer[i] - 128) / 128;
          if (deviation > peak) peak = deviation;
        }
        setLevel(Math.min(1, peak * 1.6));

        const now = Date.now();
        if (peak >= 0.24 && now - lastTriggerRef.current > 900) {
          lastTriggerRef.current = now;
          onTransientDetected(Math.min(1, peak * 1.4));
        }
        rafRef.current = requestAnimationFrame(tick);
      };

      rafRef.current = requestAnimationFrame(tick);
    } catch {
      setError("Microphone permission denied. Use the tap button below.");
      stopListening();
    }
  }, [onTransientDetected, stopListening]);

  useEffect(() => () => stopListening(), [stopListening]);

  return { isListening, level, error, startListening, stopListening };
}
