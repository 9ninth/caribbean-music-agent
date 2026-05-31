# Caribbean Music Instructor Agent — Tech Stack

> **Version:** 1.0.0 | **Date:** 2026-05-31

---

## Core Stack

| Layer | Technology | Version | Purpose |
|---|---|---|---|
| **Language** | Python | ≥ 3.11 | Primary language |
| **Audio Separation** | Meta SAM Audio (sam-audio-small) | latest | Instrument isolation from mixed tracks |
| **Audio Processing** | torchaudio | ≥ 2.1 | Audio I/O, resampling, tensor ops |
| **Audio Analysis** | librosa | ≥ 0.10 | Onset detection, tempo analysis, spectral features |
| **Audio Export** | soundfile | latest | WAV file writing (numpy → WAV) |
| **Audio Conversion** | ffmpeg-python | latest | MP3/FLAC → WAV conversion |
| **API Server** | FastAPI | ≥ 0.110 | REST API with async support |
| **ASGI Server** | uvicorn | ≥ 0.27 | Production HTTP server |
| **Data Validation** | Pydantic | ≥ 2.0 | Request/response models |
| **LLM Tutor** | OpenAI API | ≥ 1.0 | GPT-4o for conversational tutoring |
| **Numeric** | numpy | latest | Tensor/audio array operations |
| **ML Runtime** | PyTorch + CUDA | ≥ 2.1 | GPU inference engine |

## Planned Additions (Phase 2)

| Technology | Purpose |
|---|---|
| **Spotify Basic Pitch** | Audio-to-MIDI note transcription |
| **music21** | Sheet music generation from MIDI |
| **midly** | Fast MIDI parsing |
| **librosa.onset** | Percussion rhythm extraction |

## Infrastructure

| Component | Technology | Notes |
|---|---|---|
| **Containerization** | Docker | Python 3.11-slim base + ffmpeg |
| **GPU Passthrough** | NVIDIA Container Runtime | Required for SAM Audio inference |
| **Orchestration** | docker-compose | Single-service deployment |
| **Model Hosting** | HuggingFace Hub | SAM Audio checkpoints (gated access) |
| **LLM Hosting** | OpenAI API | GPT-4o (swappable for Anthropic/local) |

## Hardware Requirements

### Minimum (Development)
- **GPU:** NVIDIA RTX 3060 12 GB or RTX 4060 Ti 16 GB
- **RAM:** 16 GB
- **Storage:** 20 GB (model weights + audio cache)
- **OS:** Windows 10/11 (with CUDA), Linux (Debian 12+), macOS (CPU-only, slow)

### Recommended (Production)
- **GPU:** NVIDIA RTX 4070 Ti 12 GB (confirmed working) or RTX 4090 24 GB
- **RAM:** 32 GB
- **Storage:** 50 GB SSD
- **OS:** Linux (Debian 12) with NVIDIA drivers + CUDA 12.x

### Performance Matrix

| GPU | VRAM | Model | Reranking | Clip Length | Inference Time |
|---|---|---|---|---|---|
| RTX 3060 | 12 GB | sam-audio-small | 4 | ≤ 20s | ~15s |
| **RTX 4070 Ti** | **12 GB** | **sam-audio-small** | **8** | **≤ 20s** | **~10s** |
| RTX 4070 Ti Super | 16 GB | sam-audio-base | 8 | ≤ 20s | ~12s |
| RTX 4090 | 24 GB | sam-audio-large | 8 | ≤ 20s | ~8s |
| Cloud (A10) | 24 GB | sam-audio-large | 8 | ≤ 20s | ~8s |

## External Dependencies

### Required Accounts / API Keys

| Service | Purpose | Get Access |
|---|---|---|
| **HuggingFace** | SAM Audio model checkpoints | https://huggingface.co/facebook/sam-audio-small (request access) |
| **OpenAI** | LLM tutor (GPT-4o) | https://platform.openai.com/api-keys |

### Optional / Swappable

| Alternative | Replaces | Notes |
|---|---|---|
| Anthropic Claude API | OpenAI | Swap `llm_tutor.py` client |
| Ollama (local) | OpenAI | Free, offline, lower quality |
| RunPod / Vast.ai | Local GPU | Cloud GPU rental for inference |

## Repository Structure

```
caribbean-music-agent/
├── pyproject.toml              # Python package config + dependencies
├── requirements.txt            # Flat pip requirements (Windows-friendly)
├── Dockerfile                  # Container build
├── docker-compose.yml          # GPU-enabled deployment
├── .env.example                # API key template
├── .gitignore
├── README.md
├── docs/
│   ├── PRD.md                  # Product Requirements Document
│   └── TECH_STACK.md           # This file
├── data/
│   ├── genres.json             # 6 Caribbean genres + SAM prompts
│   └── lessons/
│       └── salsa_beginner.json # Sample lesson plan
├── src/
│   ├── __init__.py
│   ├── audio/
│   │   ├── __init__.py
│   │   ├── sam_loader.py       # Model singleton (GPU loader)
│   │   ├── separate.py         # Text-prompt instrument separation
│   │   └── separate_span.py    # Time-window separation
│   ├── curriculum/
│   │   ├── __init__.py
│   │   ├── genres.py           # Genre data model + SAM prompt lookup
│   │   └── lessons.py          # Lesson plan loader + quiz engine
│   └── tutor/
│       ├── __init__.py
│       ├── api.py              # FastAPI server (REST endpoints)
│       ├── llm_tutor.py        # GPT-4o tutor with tool-calling
│       └── router.py           # Intent classifier + action dispatcher
├── tests/
│   ├── __init__.py
│   ├── test_separate.py        # Audio separation tests (mocked)
│   └── test_curriculum.py      # Curriculum tests
└── output/
    └── audio/                  # Separated WAV files (gitignored)
```

## Key Source Files

| File | Lines | Purpose |
|---|---|---|
| `src/audio/sam_loader.py` | 35 | Singleton GPU model loader with caching |
| `src/audio/separate.py` | 68 | Core separation function — text prompt → isolated WAV |
| `src/audio/separate_span.py` | 65 | Time-window separation for specific bars/phrases |
| `src/curriculum/genres.py` | 50 | Genre dataclass, SAM prompt lookup, caching |
| `src/curriculum/lessons.py` | 65 | Lesson plan dataclass, JSON loader, quiz support |
| `src/tutor/api.py` | 120 | FastAPI app, all REST endpoints |
| `src/tutor/llm_tutor.py` | 130 | OpenAI client, tool schemas, tool execution loop |
| `src/tutor/router.py` | 120 | Intent keywords, genre/instrument extraction, dispatch |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Agent info + version |
| `GET` | `/genres` | List all Caribbean genres with instruments |
| `GET` | `/genres/{name}` | Genre detail with SAM prompts |
| `GET` | `/lessons` | List available lesson plans |
| `POST` | `/lesson` | Get lesson plan (genre + level) |
| `POST` | `/separate` | Isolate instrument from audio track |
| `POST` | `/separate-span` | Isolate instrument in time window |
| `GET` | `/audio/{filename}` | Serve separated WAV file |
