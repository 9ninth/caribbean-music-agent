# 🎵 Caribbean Music Instructor Agent

AI-powered music tutor tailored to Caribbean genres. Uses Meta's [SAM Audio](https://github.com/facebookresearch/sam-audio) to isolate individual instruments from real music tracks for interactive, structured lessons.

**Teaches:** Salsa · Merengue · Bachata · Soca · Calypso · Reggaeton

---

## Quick Start

### Linux / macOS
```bash
git clone https://github.com/9ninth/caribbean-music-agent.git
cd caribbean-music-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # Add your OPENAI_API_KEY
huggingface-cli login    # Access: facebook/sam-audio-small
uvicorn src.tutor.api:app --host 0.0.0.0 --port 8000
```

### Windows
See **[docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md)** for full step-by-step guide (Python, CUDA, FFmpeg, PyTorch).

### Docker (GPU)
```bash
cp .env.example .env    # Add your OPENAI_API_KEY
docker compose up --build
```

---

## How It Works

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Full Track  │────▶│  SAM Audio   │────▶│ Isolated    │
│  (salsa.wav) │     │  Separation  │     │ instrument  │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                │
                                                ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Student     │◀───│  LLM Tutor   │◀───│  Curriculum  │
│  (chat/UI)   │     │  (GPT-4o)   │     │  Engine      │
└─────────────┘     └──────────────┘     └─────────────┘
```

1. **SAM Audio** isolates instruments via text prompts (`"conga drum"`, `"clave"`, `"steel pan"`)
2. **Curriculum Engine** drives structured lesson plans per genre
3. **LLM Tutor** explains rhythm patterns, timing, gives practice drills

### Example Interaction
```
You:    Teach me salsa
Agent:  Let's start with the clave — the backbone of salsa rhythm.
        I'm isolating the clave pattern from this track for you...
        [plays isolated clave.wav]
        Listen for the 3-2 son pattern: tap-tap-tap... tap-tap.
        Count along: 1, 2, 3, (pause), 2, 3...

You:    Now isolate the conga
Agent:  [isolates conga drum from track]
        The conga plays a pattern called "tumbao". Notice how it
        locks with the clave on beat 4 and the "and" of 2...
```

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Agent info |
| `GET` | `/genres` | List all Caribbean genres + instruments |
| `GET` | `/genres/{name}` | Genre detail with SAM prompts |
| `GET` | `/lessons` | List available lesson plans |
| `POST` | `/lesson` | Get lesson plan (`{genre, level}`) |
| `POST` | `/separate` | Isolate instrument from audio |
| `POST` | `/separate-span` | Isolate instrument in time window |
| `GET` | `/audio/{filename}` | Download separated WAV |

### Example API Call
```bash
# Isolate the conga from a salsa track
curl -X POST http://localhost:8000/separate \
  -H "Content-Type: application/json" \
  -d '{"audio_url": "my_salsa_track.wav", "instrument": "conga drum", "genre": "salsa"}'
```

---

## Hardware Requirements

| GPU | VRAM | Config | Performance |
|---|---|---|---|
| RTX 3060 | 12 GB | small, rerank=4 | ~15s/clip |
| **RTX 4070 Ti** | **12 GB** | **small, rerank=8** | **~10s/clip** ✅ |
| RTX 4070 Ti Super | 16 GB | base, rerank=8 | ~12s/clip |
| RTX 4090 | 24 GB | large, rerank=8 | ~8s/clip |

**Max clip length:** 20 seconds (SAM Audio limitation)

---

## Documentation

| Document | Description |
|---|---|
| [PRD.md](docs/PRD.md) | Product Requirements Document |
| [TECH_STACK.md](docs/TECH_STACK.md) | Full technology stack + architecture |
| [WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md) | Windows workstation setup guide |
| [Implementation Plan](docs/PLAN.md) | Phase-by-phase build plan |

---

## Environment Variables

```env
OPENAI_API_KEY=sk-.......
```

Copy `.env.example` to `.env` and fill in your keys.

**HuggingFace access required:** Visit https://huggingface.co/facebook/sam-audio-small and click "Request Access" before running.

---

## Project Structure

```
src/
├── audio/
│   ├── sam_loader.py          # GPU model singleton
│   ├── separate.py            # Text-prompt instrument isolation
│   └── separate_span.py       # Time-window separation
├── curriculum/
│   ├── genres.py              # 6 genres + SAM prompt mappings
│   └── lessons.py             # Structured lesson plans + quizzes
└── tutor/
    ├── api.py                 # FastAPI server
    ├── llm_tutor.py           # GPT-4o tutor with tool-calling
    └── router.py              # Intent classification + dispatch
data/
├── genres.json                # Genre definitions
└── lessons/                   # Lesson plans
tests/                         # Unit tests (mocked SAM Audio)
```

---

## Roadmap

- [x] **Phase 1:** SAM Audio separation + curriculum + API + LLM tutor
- [ ] **Phase 2:** Note transcription (Basic Pitch → MIDI), percussion rhythm extraction
- [ ] **Phase 3:** Discord bot, web UI, user progress tracking
- [ ] **Phase 4:** Additional genres, multi-instrument separation, real-time practice feedback

---

## License

MIT (application code). SAM Audio uses the [SAM License](https://github.com/facebookresearch/sam-audio/blob/main/LICENSE).
