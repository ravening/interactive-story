# ಕಥೆ ಚಿಗುರು (Story Sprout) — Local Kannada Interactive Story App

100% local, zero-cloud interactive storytelling app for children (ages 4–8) in **Kannada (`kn-IN`)**, built for Apple Silicon (MacBook Pro M1).

## Key Features
- **100% Local Kannada Speech:**
  - **TTS:** `facebook/mms-tts-kan` with Kannada pronunciation preprocessing, digit-to-word conversion, and `ffmpeg` pitch-preserving speaking speed (`0.90x` default).
  - **STT:** Apple Silicon Metal-accelerated `mlx-whisper` (`mlx-community/whisper-large-v3-turbo`) with Kannada beat-vocabulary prompting.
  - **Strict Turn-Taking:** Speaks the complete Kannada question first (mic paused), then opens the mic and waits patiently for the child's answer.
- **Kannada Intent Engine:** Understands full Kannada sentences, phonetic variations, counting, choices, repeat/help/pause requests, and safety escalation.
- **Separate Kid & Parent Dashboards:**
  - **Kid Mode:** Play-only view of enabled stories, earned badges, repeat, help, pause, and stop.
  - **Parent Dashboard (PIN-protected, default `1234`):** Permissions, voice/touch toggles, wait timeout, speaking speed, pronunciation overrides, TTS/STT/Intent testing lab, audio pre-rendering, and activity logs.

## Run locally on Apple Silicon (MacBook Pro M1)

### 1. Start the Python FastAPI backend
```bash
cd backend
uv sync --python 3.12
uv run uvicorn app.main:app --reload --port 8080
```

### 2. Start the React + Vite frontend
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

### 3. Run backend tests
```bash
cd backend
uv run pytest -v
```
