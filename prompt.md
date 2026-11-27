# Role & Objective
Act as a Principal Full-Stack Python & AI Media Engineer. Build a complete, production-ready, local-first desktop/web application called **"Dubbing Studio KH"** in 100% Python.

The application dubs **single videos, long-form videos (30 min – 2+ hours), and multi-video batch queues** from **English, Chinese (Mandarin/Cantonese), or any auto-detected language into natural Khmer (`km-KH`)**, separating vocals from background music and sound effects (SFX), detecting Male vs. Female speakers, supporting **both 1-Click Automation and Manual Step-by-Step Dubbing**, and featuring a **CapCut-style dark-mode multi-track NLE editor**.

**Crucial Architecture Rules:**
1. **Lightweight & On-Demand Models:** Do NOT pre-bundle multi-gigabyte weights or auto-download models on startup. Keep the base app small, store all downloaded weights in `./models_cache/`, and let users download, switch, or delete models on demand via a built-in **Models & Hardware Manager**.
2. **VoxCPM 2 & Voice Library (UI / Schema Only — Coming Soon):** Build clean, clickable UI placeholders, preset selectors, and JSON schema slots labeled **"Coming Soon"** for VoxCPM 2 Voice Cloning & Genre Voice Library (Movie, Storytime, News, Custom Upload). Do NOT install or execute `voxcpm` inference yet; keep `edge-tts` as the active TTS engine.
3. **Complete Code Only:** Generate every file completely with zero placeholder functions or `TODO` stubs in the active pipeline.

---

# 1. Project Folder Structure
```text
dubbing_studio_kh/
├── app.py                     # Main NiceGUI CapCut-style NLE UI, Batch Drawer, Pipeline Bar & Modals
├── requirements.txt           # Pinned Python dependencies
├── config.py                  # Persistent JSON settings manager (API keys, GPU/CPU, active models)
├── core/
│   ├── model_manager.py       # Hardware detector (CUDA GPU vs CPU) + on-demand model downloader/deleter
│   ├── audio_separator.py     # FFmpeg extraction + chunk-safe Demucs (vocals vs. no_vocals SFX)
│   ├── transcriber.py         # faster-whisper (all model sizes, CPU/GPU) + SRT import parser
│   ├── gender_detector.py     # Male vs. Female detection + speaker reference WAV extractor
│   ├── translator.py          # Batched & rate-limit-safe Translator (Gemini, Custom API, NLLB-200)
│   ├── synthesizer.py         # Concurrent Edge-TTS Khmer synthesis + pending VoxCPM2Engine stub
│   ├── mixer_exporter.py      # Memory-safe timeline audio stitching, SFX ducking, SRT & FFmpeg MP4 export
│   └── batch_runner.py        # Multi-video queue manager with per-file progress, resume & error isolation
└── assets/
    └── fonts/                 # NotoSansKhmer-Bold.ttf for proper Khmer Unicode subtitle rendering
2. Long-Video & Multi-Video Batch Engineering Specifications
A. Long-Video Optimization (30 Minutes to 2+ Hours)
Design every stage so long movies, documentaries, and storytime videos run without RAM/VRAM crashes, API rate limits, or UI lag:

Chunked Vocal/SFX Separation (core/audio_separator.py):

Extract audio at 44.1kHz stereo WAV via FFmpeg.

Configure Demucs with --segment chunking (e.g., segment=10 seconds on GPU / CPU) so 2-hour movies never trigger CUDA Out-Of-Memory errors.

Batched & Rate-Limit-Safe Translation (core/translator.py):

Split long transcripts (e.g., 1,000+ lines) into batches of 25 segments per request with 2 lines of surrounding context.

Include exponential backoff retry logic (tenacity or custom async retry) for Gemini Free Tier / Custom API 429 rate limits, and save translation progress incrementally to project.json after every batch so interrupted jobs can resume.

Throttled Concurrent TTS & Disk Caching (core/synthesizer.py):

Synthesize Khmer segments using asyncio.Semaphore(4) so edge-tts runs quickly without connection throttling.

Cache each segment as workspace/<project_id>/seg_{id:04d}.mp3 and skip already-synthesized files on resume unless the text/voice changed.

Memory-Safe Audio Stitching (core/mixer_exporter.py):

Use streaming WAV writing (soundfile / wave with chunked NumPy buffers) rather than loading a 2-hour uncompressed float array into RAM all at once.

UI Virtualization / Pagination (app.py):

Paginate or virtualize the left-hand Script Bin (e.g., 50 segments per page with search/jump-to-timecode) and render visible timeline windows so 1,500+ segments stay smooth at 60fps.

B. Multi-Video Batch Dubbing Queue (core/batch_runner.py + app.py)
Add a "Batch Queue (Multi-Video)" drawer/modal accessible from the top header:

Multi-File Import: Drag-and-drop or select multiple .mp4, .mkv, .mov, or .avi files (or an entire folder).

Shared Batch Preset: Apply chosen Source Language, Translation Engine, Ducking dB, and Burn-in Subtitle option across all queued videos, with an output directory selector (./exports_batch/).

Queue Table & Controls: Shows each video's filename, duration, status badge (Queued, Separating SFX, Transcribing, Translating, Dubbing, Completed, Failed), progress percentage, and individual "Open in NLE Editor" button so the user can inspect or tweak any finished video in the CapCut timeline.

Fault Isolation: If one video fails, log the error and automatically continue to the next video in the queue.

3. Automation + Manual Step-by-Step Workflow Bar (app.py)
Provide both 1-click automation and individual manual controls in the Studio Toolbar:

Auto-Dub All (1-Click) Button: Chains all stages (Extract SFX -> Transcribe & Gender -> Translate -> Dub Khmer -> Sync Timeline) with live step progress and a Cancel button.

Manual Step Buttons:

1. Separate SFX: Extracts audio and loads vocals.wav + no_vocals.wav waveforms onto the timeline.

2. Transcribe (+ Import SRT): Runs faster-whisper and Male/Female detection, populating the Script Bin so users can edit source text before translating.

3. Translate: Translates segments into Khmer via the active provider so users can polish phrasing before synthesizing voice.

4. Dub All (TTS): Synthesizes Khmer audio for all segments (alongside single-line "Regenerate & Preview Clip" and "+ Add Line" controls).

5. Export SRT & 6. Export MP4: Exports .srt or muxes dubbed Khmer vocals + ducked SFX onto the original video (-c:v copy -c:a aac -b:a 192k).

4. Top-Bar Setup Modals (app.py + core/model_manager.py + config.py)
Save all user settings persistently to user_settings.json:

A. "Models & Hardware" Button -> Model Manager Modal
CPU vs. GPU Selector: Auto-detect NVIDIA CUDA GPU (showing GPU name & VRAM) vs. CPU. Allow choosing Auto-Detect, GPU (CUDA) (float16 / int8_float16), or CPU Mode (int8 / float32).

All Whisper Models On-Demand Downloader (faster-whisper): Table listing tiny (~75 MB), base (~142 MB), small (~466 MB), medium (~1.5 GB), large-v2 (~2.9 GB), large-v3 (~2.9 GB), and large-v3-turbo (~1.5 GB, recommended default) with cache status (Not Downloaded / Downloaded) and Download, Set Active, and Delete buttons (saving to ./models_cache/whisper/).

Other Models: Demucs (htdemucs, ~80 MB) Download/Delete + bypass toggle; Local Offline Translator (facebook/nllb-200-distilled-600M, ~1.2 GB) Download/Delete; and VoxCPM 2 (openbmb/VoxCPM2, 2B • 48kHz Voice Cloning & Design) listed with a muted "Coming Soon" badge.

B. "API & Engine Setup" Button -> Translation Provider Modal
Provider Selector: Google Gemini API (Free Tier / Pro), Custom OpenAI-Compatible API, or Offline Local (NLLB-200).

Google Gemini API (google-genai): Password-masked API key input, model selector (gemini-2.5-flash, gemini-2.5-pro, gemini-2.0-flash) + custom override, and "Test Gemini Connection" button.

Custom OpenAI-Compatible API (openai SDK): Preset chips for OpenRouter, Groq, DeepSeek, Ollama Local, and Custom, with Base URL, API Key, Model Name, and "Test Custom API" button.

C. "Voice Library & Cloning (Coming Soon)" Button -> UI Placeholder Modal
Create a polished, non-blocking UI modal showcasing the upcoming VoxCPM 2 Custom Voice & Cloning Studio (all action buttons clearly marked "Coming Soon"):

Dubbing Mode Selector UI:

Standard Neural (Edge-TTS — Active)

Clone Video Speakers (VoxCPM 2 — Coming Soon)

Custom Narrator / Character Voice (VoxCPM 2 — Coming Soon)

Genre Voice Presets Grid (Coming Soon): Cards for Movie Trailer / Epic Recap, Storytime / Warm Narrator, Breaking News Anchor, Suspense / Mystery, and Anime / Energetic Shorts.

Custom Voice Sample Uploader UI (Coming Soon): Disabled dropzone to upload a 5–15s .wav/.mp3 reference voice, name it, and assign a category (Movie, Storytime, News, Custom).

5. Core Pipeline & CapCut-Style 4-Pane Dark NLE Editor (app.py)
Build a dark-mode (#0D0D0D / #161618 with #00E5FF cyan accents) NLE workspace using NiceGUI and WaveSurfer.js v7:

Top Header: Title (Dubbing Studio KH), Import Video, Batch Queue, Source Language (Auto, English, Chinese), Models & Hardware, API Setup, Voice Library (Soon), plus the Automation & Manual Pipeline buttons.

Pane 1 (Top-Left) — Paginated Script Bin: Cards with #ID, timestamps, Gender badge (M blue / F pink), source text, Khmer text, duration overflow warning, + Add Line, Delete, and page navigation for long videos.

Pane 2 (Top-Center) — Live Video Monitor: HTML5 <video> synced to timeline playhead with live Khmer subtitle overlay box and transport controls.

Pane 3 (Top-Right) — Clip & Audio Mixer Inspector: Edit selected segment's Khmer text, Start/End, Voice (Male - Piseth / Female - Sreymom), Speech Speed (-25% to +35%), "Regenerate & Preview Clip" button, a collapsed/disabled "VoxCPM 2 Cloning & Emotion Tag (Coming Soon)" section (Clone Video Speaker toggle, Emotion/Style Tag input, Narrator Preset dropdown), and global SFX Volume (dB), Speech Ducking (dB), and Burn-in Khmer Subtitles controls.

Pane 4 (Bottom Full-Width) — Multi-Track Magnetic Timeline: Zoom slider + synced red playhead cursor, Track 1 (Khmer Dub) color-coded draggable/resizable blocks, Track 2 (Original Vocals) WaveSurfer.js waveform (vocals.wav), and Track 3 (BG Music & SFX) WaveSurfer.js waveform (no_vocals.wav).

Deliverables
Generate all complete Python files, requirements.txt (with clear CPU vs. CUDA PyTorch install instructions), and exact terminal commands to install FFmpeg and launch python app.py.


<FollowUp label="Want me to generate the core files (requirements.txt, config.py, model_manager.py, batch_runner.py) right now?" query="Generate the complete Python code for requirements.txt, config.py, core/model_manager.py, and core/batch_runner.py for Dubbing Studio KH."/>