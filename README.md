# 🎬 Dubbing Studio KH

**AI-powered video dubbing studio for Khmer (ភាសាខ្មែរ)** — transcribe, translate, voice-synthesize and mix professional Khmer dubs for any video, entirely from a local web app.

Dubbing Studio KH takes a video, separates the original voice from the background music/SFX, transcribes the dialogue, translates it into natural spoken Khmer, synthesizes a gender-matched Khmer voice-over, and mixes everything back into a professional dubbed MP4 with optional burned-in Khmer subtitles.

---

## ✨ Features

| | |
|---|---|
| 🎚 **AI Audio Separation** | Demucs (`htdemucs`) isolates original vocals from background music & SFX |
| 🗣 **Speech Recognition** | Faster-Whisper transcription with auto language detection (English / Chinese / auto) |
| 🌐 **Khmer Translation** | Multiple providers: Google Gemini API, **Gemini Chat website (browser account pool, no API key)**, any OpenAI-compatible API, or fully offline NLLB-200 |
| 🔊 **Khmer Text-to-Speech** | Microsoft Edge neural voices — **Piseth** (male) & **Sreymom** (female), with per-line speech speed |
| 🎭 **Gender Auto-Detection** | Pitch-based male/female detection per line, with per-segment manual override |
| 🎛 **Professional Mixer** | Streaming mix with SFX volume, speech ducking, original-voice removal/keep, soft-clip protection |
| 🎬 **MP4 Export** | FFmpeg mux with original video quality (`-c:v copy`) + optional burned-in Khmer subtitles |
| 📼 **Batch Queue** | Queue many videos overnight with per-item progress and status |
| 🖥 **Pro Timeline** | Multi-track editor: drag/trim dub clips, ruler scrubbing, waveform zoom, playhead sync |
| 👥 **Gemini Account Pool** | Manage up to 5 Google accounts in isolated browser profiles (see notes below) |
| 💾 **Crash-safe** | Projects saved incrementally to `workspace/`; translations resume where they stopped |

---

## 🚀 Quick Start

```bash
# 1. Create a virtual environment (Python 3.10 – 3.13)
python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell/CMD
# source .venv/bin/activate       # Linux/macOS

# 2. Install PyTorch FIRST (match your hardware)
# NVIDIA GPU (CUDA 12.4):
pip install torch==2.7.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu124
# CPU only:
pip install torch==2.7.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cpu

# 3. Install the remaining dependencies
pip install -r requirements.txt

# 4. Browser engine for the Gemini Chat account pool (optional)
playwright install chromium

# 5. Run
python app.py
```

Open **http://localhost:8080** in your browser.

> **FFmpeg is required** for export — install it and make sure `ffmpeg` is on your PATH.

---

## 🧭 Usage

### 1. Import a video
Click **Import Video** and either open a local file path (zero-copy) or drag & drop a clip (`.mp4`, `.mkv`, `.mov`, `.avi`, `.webm`).

### 2. One-click dub (or run steps manually)
- **AUTO-DUB ALL (1-CLICK)** runs the full pipeline:
  1. **Separate SFX** — Demucs splits original vocals from background
  2. **Transcribe** — Whisper detects speech and speakers
  3. **Translate** — your chosen provider translates to Khmer
  4. **Dub All (TTS)** — synthesizes Khmer voice lines with auto speech-rate fitting
- Every stage saves progress — interrupted jobs resume automatically.

### 3. Choose a translation provider (API Setup)
| Provider | Needs |
|---|---|
| Google Gemini API | API key (free tier works) |
| **Gemini Chat Website** | Your Google accounts in the Gemini Pool — no API key |
| Custom OpenAI-Compatible API | Base URL + key + model (OpenRouter, Ollama, …) |
| Offline NLLB-200 | Nothing — runs fully local |

### 4. Voice mode (Edge-TTS Voice dropdown)
- **Auto Detect (Male / Female)** — pitch detection picks Piseth or Sreymom per line
- **Piseth (Male) only** / **Sreymom (Female) only** — force one voice for everything

### 5. Original voice (Global Audio Mixer & Export)
- **Removed (professional dub)** — default: the final mix keeps only the Khmer dub + background music/SFX
- **Keep ducked (voice-over style)** — original vocals mixed back in, automatically ducked under the dub
- ⚠ Requires a real Demucs separation — **Bypass Demucs** disables it (warning shown in the UI)

### 6. Timeline editing
- Drag clips to move them; drag the edges to trim start/end
- Click or scrub the ruler to seek; the red playhead follows video playback
- Zoom slider scales the timeline (1–30 s tick adaptivity), waveforms zoom in sync

### 7. Export
- **Export SRT** — Khmer subtitles file
- **Export MP4** — dubbed audio muxed onto the video (or burn-in subtitles)

---

## 👥 Gemini Chat Account Pool

Runs translation through the **normal Gemini Chat website** using your own Google accounts — no Gemini API dependency.

- Each account gets an **isolated persistent browser profile** (`gemini_profiles/account_<id>/`)
- Sign in **manually** in the opened browser window; the login stays saved in that profile only
- Status per account: `AVAILABLE · CONNECTED · DISCONNECTED · LOGIN_REQUIRED · SESSION_EXPIRED · NEEDS_ATTENTION · LIMIT_REACHED · DISABLED`
- Jobs are assigned to eligible accounts; if Google shows a limit/restriction message the job **pauses with progress saved** and the account is marked `LIMIT_REACHED` — **accounts are never rotated past Google's limits automatically**
- Activity log records every assignment, batch and status change

> ⚠️ **Disclaimer**: automating the Gemini website may conflict with Google's Terms of Service. Use your own accounts, respect usage limits, and accept that accounts may be restricted. This tool intentionally contains no CAPTCHA bypass or anti-detection mechanisms. Never use accounts you don't own.

---

## 📁 Project layout

```
Dubbing Studio KH/
├── app.py                  # NiceGUI web app (UI, pipeline orchestration, timeline)
├── config.py               # Settings, project state, persistence schemas
├── requirements.txt
├── core/
│   ├── audio_separator.py  # Demucs vocal/SFX separation
│   ├── transcriber.py      # Faster-Whisper transcription + speaker detection
│   ├── translator.py       # Batched, resumable translation (all providers)
│   ├── synthesizer.py      # Edge-TTS synthesis with auto speech-rate fitting
│   ├── gender_detector.py  # Pitch-based M/F speaker detection
│   ├── mixer_exporter.py   # Streaming mixer, SRT + MP4 exporters
│   ├── batch_runner.py     # Multi-video batch queue
│   ├── model_manager.py    # Whisper/NLLB/Demucs model downloads
│   └── gemini_pool/        # Gemini Chat account pool
│       ├── store.py        #   SQLite: accounts, activity, jobs
│       ├── sessions.py     #   Playwright isolated browser sessions
│       └── controller.py   #   Pool controller + job scheduler
├── workspace/              # Per-video projects (audio, segments, mixes) [gitignored]
├── models_cache/           # Downloaded AI models [gitignored]
├── gemini_profiles/        # Isolated browser profiles [gitignored]
├── exports/                # Finished MP4/SRT files [gitignored]
└── exports_batch/          # Batch output [gitignored]
```

---

## 🧰 Troubleshooting

| Problem | Fix |
|---|---|
| Export fails / MP4 has no audio | Install FFmpeg and put it on PATH |
| Edge-TTS returns HTTP 403 | `edge-tts` must be **7.x** (older clients are rejected) |
| "Demucs model is not downloaded" | Open **Models & Hardware** → download `htdemucs` (or enable Bypass — not recommended) |
| Dub sentences cut off mid-speech | Re-run **Dub All (TTS)** — auto speech-rate fitting now completes sentences; remaining overflows fade out smoothly |
| Gemini sign-in blocked ("not secure") | Fixed by launching your real Chrome — complete any verification Google asks inside the opened window |
| Translation job paused | Open **Gemini Pool** → resolve the account status (sign in / clear limit) → press **Resume** → run Translate again |
| Mixes have no background music | Bypass Demucs is ON — turn it off and run Separation |

---

## 🛠 Tech stack

[NiceGUI](https://nicegui.io) (UI) · [Demucs](https://github.com/adefossez/demucs) (separation) · [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) (ASR) · [Edge-TTS](https://github.com/rany2/edge-tts) (Khmer voices) · [google-genai](https://github.com/googleapis/python-genai) / [OpenAI API](https://platform.openai.com) / [NLLB-200](https://github.com/facebookresearch/fairseq/tree/main/examples/m2m_100) (translation) · [Playwright](https://playwright.dev) (browser pool) · [WaveSurfer.js](https://wavesurfer.xyz) (timeline waveforms) · FFmpeg (export)
