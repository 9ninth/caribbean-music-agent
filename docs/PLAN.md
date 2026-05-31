# Caribbean Music Instructor Agent — Implementation Plan

> **For Hermes:** Use subagent-driven-development skill to implement this plan task-by-task.

**Goal:** A conversational AI agent that teaches Caribbean music (salsa, merengue, bachata, soca, calypso, reggaeton), using Meta's SAM Audio to isolate and analyze individual instruments in real music tracks for interactive lessons.

**Architecture:** FastAPI backend with a SAM Audio inference service, a curriculum engine with Caribbean-genre lesson plans, and an LLM-driven tutor interface (Discord/chat). Audio separation runs server-side on GPU; the tutor responds with instrument breakdowns, tempo/rhythm guidance, and practice drills.

**Tech Stack:** Python 3.11+, SAM Audio (`facebook/sam-audio-large`), FastAPI, torchaudio, librosa, ffmpeg, OpenAI / Anthropic LLM for tutor dialog, PostgreSQL or SQLite for curriculum storage

---

## Phase 1: Foundation (Core Audio Separation)

### Task 1: Project scaffold

**Objective:** Set up Python project structure with SAM Audio dependencies

**Files:**
- Create: `caribbean-agent/pyproject.toml`
- Create: `caribbean-agent/src/__init__.py`
- Create: `caribbean-agent/src/audio/__init__.py`
- Create: `caribbean-agent/src/curriculum/__init__.py`
- Create: `caribbean-agent/src/tutor/__init__.py`
- Create: `caribbean-agent/README.md`

**Steps:**

```bash
mkdir -p caribbean-agent/src/{audio,curriculum,tutor}
touch caribbean-agent/src/__init__.py
touch caribbean-agent/src/audio/__init__.py
touch caribbean-agent/src/curriculum/__init__.py
touch caribbean-agent/src/tutor/__init__.py
```

```toml
# pyproject.toml
[project]
name = "caribbean-music-agent"
version = "0.1.0"
requires-python = ">= 3.11"
dependencies = [
  "sam-audio",
  "torchaudio>=2.1",
  "librosa>=0.10",
  "fastapi",
  "uvicorn",
  "pydantic",
  "numpy",
  "soundfile",
  "ffmpeg-python",
]

[project.optional-dependencies]
dev = ["pytest", "pytest-asyncio", "httpx"]
```

```bash
cd caribbean-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
git init
git add .
git commit -m "chore: scaffold caribbean agent project"
```

---

### Task 2: SAM Audio wrapper — load model

**Objective:** Create a singleton SAM Audio model loader that lazy-loads the model to GPU

**Files:**
- Create: `src/audio/sam_loader.py`

**Code:**

```python
"""SAM Audio model singleton loader."""
from functools import lru_cache
from sam_audio import SAMAudio, SAMAudioProcessor
import torch

@lru_cache(maxsize=1)
def get_model(device: str = "cuda") -> tuple:
    """Load SAM Audio large model. Call once, reuse."""
    model = SAMAudio.from_pretrained("facebook/sam-audio-large")
    processor = SAMAudioProcessor.from_pretrained("facebook/sam-audio-large")
    model = model.eval().to(device)
    return model, processor

def get_sample_rate() -> int:
    _, processor = get_model()
    return processor.audio_sampling_rate
```

---

### Task 3: SAM Audio wrapper — separate by text prompt

**Objective:** Isolate a target instrument from an audio file using a text description

**Files:**
- Create: `src/audio/separate.py`
- Test: `tests/test_separate.py`

**Code:**

```python
"""Separate instruments from Caribbean music tracks using SAM Audio."""
import torch
import torchaudio
from pathlib import Path
from .sam_loader import get_model, get_sample_rate

def separate_instrument(
    audio_path: str | Path,
    instrument: str,      # e.g. "conga drum", "steel pan", "clave", "bass guitar"
    predict_spans: bool = True,
    reranking_candidates: int = 8,
    output_dir: str | Path | None = None,
) -> dict:
    """
    Separate `instrument` from the audio at `audio_path`.

    Returns dict with:
      - target_path: path to isolated instrument audio
      - residual_path: path to everything else
      - target_tensor, residual_tensor: raw tensors
      - sample_rate: int
    """
    model, processor = get_model()
    sample_rate = get_sample_rate()

    batch = processor(
        audios=[str(audio_path)],
        descriptions=[instrument],
    ).to("cuda")

    with torch.inference_mode():
        result = model.separate(
            batch,
            predict_spans=predict_spans,
            reranking_candidates=reranking_candidates,
        )

    target = result.target.cpu()
    residual = result.residual.cpu()

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(audio_path).stem
        target_path = out / f"{stem}_{instrument.replace(' ', '_')}.wav"
        residual_path = out / f"{stem}_residual.wav"
        torchaudio.save(str(target_path), target, sample_rate)
        torchaudio.save(str(residual_path), residual, sample_rate)
    else:
        target_path = residual_path = None

    return {
        "target_path": target_path,
        "residual_path": residual_path,
        "target_tensor": target,
        "residual_tensor": residual,
        "sample_rate": sample_rate,
    }
```

**Test:**

```python
# tests/test_separate.py
import pytest
from pathlib import Path
from src.audio.separate import separate_instrument

@pytest.fixture
def sample_audio(tmp_path):
    """Generate a short multi-instrument WAV for testing."""
    import torch, torchaudio
    sr = 48000
    sig = torch.randn(2, sr * 10)  # 10 sec stereo noise (placeholder)
    p = tmp_path / "test_track.wav"
    torchaudio.save(str(p), sig, sr)
    return str(p)

def test_separate_returns_tensors(sample_audio, tmp_path):
    result = separate_instrument(
        audio_path=sample_audio,
        instrument="conga drum",
        predict_spans=False,
        reranking_candidates=1,
        output_dir=tmp_path / "out",
    )
    assert "target_tensor" in result
    assert "residual_tensor" in result
    assert result["target_tensor"].shape[1] > 0
```

---

### Task 4: SAM Audio wrapper — separate by time span

**Objective:** Isolate an instrument only within a specific time range (e.g. a clave pattern in bars 1–4)

**Files:**
- Create: `src/audio/separate_span.py`

**Code:**

```python
"""Span-based separation — isolate instruments within a time window."""
import torch, torchaudio
from pathlib import Path
from .sam_loader import get_model, get_sample_rate

def separate_span(
    audio_path: str | Path,
    instrument: str,
    start_sec: float,
    end_sec: float,
    output_dir: str | Path | None = None,
) -> dict:
    """
    Use SAM Audio span prompting to isolate `instrument` between start_sec and end_sec.
    Useful for extracting specific rhythmic phrases, breaks, or fills.
    """
    model, processor = get_model()
    sample_rate = get_sample_rate()

    # Load and slice to span
    waveform, sr = torchaudio.load(str(audio_path))
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(sr, sample_rate)
        waveform = resampler(waveform)
        sr = sample_rate

    start_frame = int(start_sec * sr)
    end_frame = int(end_sec * sr)
    span_waveform = waveform[:, start_frame:end_frame]

    batch = processor(
        audios=[span_waveform],
        descriptions=[instrument],
    ).to("cuda")

    with torch.inference_mode():
        result = model.separate(batch, predict_spans=True, reranking_candidates=8)

    target = result.target.cpu()

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(audio_path).stem
        target_path = out / f"{stem}_{instrument.replace(' ', '_')}_{start_sec}s-{end_sec}s.wav"
        torchaudio.save(str(target_path), target, sr)
    else:
        target_path = None

    return {
        "target_path": target_path,
        "target_tensor": target,
        "sample_rate": sr,
        "start_sec": start_sec,
        "end_sec": end_sec,
    }
```

---

## Phase 2: Curriculum Engine (Caribbean Music Knowledge Base)

### Task 5: Genre & instrument data model

**Objective:** Define Caribbean genres, instruments, and prompt mappings

**Files:**
- Create: `src/curriculum/genres.py`
- Create: `data/genres.json`

**`data/genres.json`:**

```json
{
  "salsa": {
    "instruments": ["conga drum", "bongo drum", "timbales", "clave", "piano", "bass guitar", "brass section", "vocals"],
    "tempo_bpm": [150, 200],
    "time_signature": "4/4",
    "key_pattern": "clave 3-2 son",
    "description": "Afro-Cuban dance music with layered percussion and piano montunos.",
    "sam_prompts": {
      "conga": "conga drum",
      "bongo": "bongo drum",
      "clave": "clave",
      "piano": "piano",
      "bass": "bass guitar",
      "horns": "brass section"
    }
  },
  "merengue": {
    "instruments": ["güira", "tambora", "accordion", "bass guitar", "saxophone"],
    "tempo_bpm": [120, 160],
    "time_signature": "2/4",
    "description": "Dominican dance music with fast merengue rhythm.",
    "sam_prompts": {
      "guira": "guira scraping",
      "tambora": "tambora drum",
      "accordion": "accordion",
      "bass": "bass guitar",
      "sax": "saxophone"
    }
  },
  "bachata": {
    "instruments": ["requinto guitar", "segunda guitar", "bass guitar", "güira", "bongo drum"],
    "tempo_bpm": [120, 140],
    "time_signature": "4/4",
    "description": "Romantic Dominican music with interweaving guitars and soft bongos.",
    "sam_prompts": {
      "requinto": "lead guitar",
      "segunda": "rhythm guitar",
      "bass": "bass guitar",
      "guira": "guira scraping",
      "bongo": "bongo drum"
    }
  },
  "soca": {
    "instruments": ["brass section", "keyboards", "bass guitar", "drum kit", "vocals"],
    "tempo_bpm": [115, 160],
    "time_signature": "4/4",
    "description": "Trinidadian carnival music derived from calypso with heavy bass and brass.",
    "sam_prompts": {
      "brass": "brass section",
      "keys": "keyboard",
      "bass": "bass guitar",
      "drums": "drum kit"
    }
  },
  "calypso": {
    "instruments": ["steel pan", "guitar", "bass guitar", "drum kit", "vocals", "trumpet"],
    "tempo_bpm": [100, 140],
    "time_signature": "4/4",
    "description": "Afro-Caribbean storytelling music from Trinidad featuring steel drums.",
    "sam_prompts": {
      "steel_pan": "steel pan",
      "guitar": "guitar",
      "bass": "bass guitar",
      "drums": "drum kit",
      "trumpet": "trumpet"
    }
  },
  "reggaeton": {
    "instruments": ["drum machine", "bass guitar", "synthesizer", "vocals", "percussion"],
    "tempo_bpm": [80, 100],
    "time_signature": "4/4",
    "key_pattern": "dembow riddim",
    "description": "Puerto Rican genre blending hip-hop, reggae dancehall, and Latin rhythms.",
    "sam_prompts": {
      "drums": "drum machine",
      "bass": "bass guitar",
      "synth": "synthesizer",
      "snare": "snare drum"
    }
  }
}
```

**`src/curriculum/genres.py`:**

```python
"""Caribbean music genre and instrument data."""
import json
from pathlib import Path
from dataclasses import dataclass

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"

@dataclass
class Genre:
    name: str
    instruments: list[str]
    tempo_bpm: list[int]
    time_signature: str
    description: str
    sam_prompts: dict[str, str]
    key_pattern: str = ""

def load_genres() -> dict[str, Genre]:
    raw = json.loads((DATA_DIR / "genres.json").read_text())
    return {
        name: Genre(name=name, **params)
        for name, params in raw.items()
    }

def get_sam_prompt(genre: str, instrument_key: str) -> str:
    genres = load_genres()
    g = genres[genre.lower()]
    return g.sam_prompts[instrument_key]
```

---

### Task 6: Lesson plan data model

**Objective:** Define structured lesson plans per genre and difficulty level

**Files:**
- Create: `data/lessons/salsa_beginner.json`
- Create: `src/curriculum/lessons.py`

**`data/lessons/salsa_beginner.json`:**

```json
{
  "genre": "salsa",
  "level": "beginner",
  "title": "Intro to Salsa Rhythm",
  "duration_min": 45,
  "steps": [
    {
      "order": 1,
      "title": "Understand the clave",
      "description": "The clave is the backbone of salsa. Listen to the 3-2 son clave pattern.",
      "action": "listen",
      "instrument": "clave",
      "sam_prompt": "clave",
      "duration_sec": 120
    },
    {
      "order": 2,
      "title": "Hear the conga tumbao",
      "description": "Isolate the conga and count the pattern over the clave.",
      "action": "listen_isolated",
      "instrument": "conga",
      "sam_prompt": "conga drum",
      "duration_sec": 180
    },
    {
      "order": 3,
      "title": "Count the bass tumbao",
      "description": "Listen to how the bass plays on the 'and' of beat 2 and beat 4.",
      "action": "listen_isolated",
      "instrument": "bass",
      "sam_prompt": "bass guitar",
      "duration_sec": 180
    },
    {
      "order": 4,
      "title": "Practice piano montuno",
      "description": "The piano plays a syncopated pattern called montuno. Listen and tap along.",
      "action": "listen_isolated",
      "instrument": "piano",
      "sam_prompt": "piano",
      "duration_sec": 180
    }
  ],
  "reference_track": "https://example.com/salsa-reference.mp3",
  "quiz": [
    {"q": "What instrument provides the rhythmic backbone of salsa?", "a": "clave"},
    {"q": "How many beats does the son clave pattern span?", "a": "4"}
  ]
}
```

---

## Phase 3: Tutor API & LLM Integration

### Task 7: FastAPI server skeleton

**Objective:** Expose HTTP endpoints for lesson interaction

**Files:**
- Create: `src/tutor/api.py`

**Code:**

```python
"""Caribbean Music Tutor Agent — FastAPI server."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
from src.audio.separate import separate_instrument
from src.curriculum.genres import load_genres
from src.curriculum.lessons import load_lesson

app = FastAPI(title="Caribbean Music Instructor Agent")

OUTPUT_DIR = Path("output/audio")

class LessonRequest(BaseModel):
    genre: str
    level: str = "beginner"

class SeparateRequest(BaseModel):
    audio_path: str
    instrument: str
    genre: str | None = None

@app.get("/genres")
def list_genres():
    return {"genres": [g.name for g in load_genres().values()]}

@app.post("/lesson")
def get_lesson(req: LessonRequest):
    try:
        return load_lesson(req.genre, req.level)
    except FileNotFoundError:
        raise HTTPException(404, f"Lesson not found: {req.genre}/{req.level}")

@app.post("/separate")
def run_separation(req: SeparateRequest):
    """Separate an instrument from an audio track. Returns path to isolated WAV."""
    result = separate_instrument(
        audio_path=req.audio_path,
        instrument=req.instrument,
        output_dir=OUTPUT_DIR,
    )
    return {
        "target_path": str(result["target_path"]),
        "residual_path": str(result["residual_path"]),
        "sample_rate": result["sample_rate"],
    }

def start():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

---

### Task 8: LLM tutor dialog engine

**Objective:** Connect the audio API to an LLM that generates contextual lesson responses

**Files:**
- Create: `src/tutor/llm_tutor.py`

**Concept:**

```python
"""LLM-powered tutor that uses SAM Audio output + lesson context to teach."""
import os
from openai import OpenAI

SYSTEM_PROMPT = """You are a warm, knowledgeable Caribbean music instructor.
You teach salsa, merengue, bachata, soca, calypso, and reggaeton.
You have access to audio separation tools (SAM Audio) that can isolate
individual instruments from real music tracks.

When a user asks to hear an instrument, call the separation API.
Give practical advice: what to listen for, how to count the rhythm,
and what the instrument contributes to the overall groove.
Keep responses concise and encouraging. Use musical terminology but
explain it when first introduced."""

class Tutor:
    def __init__(self, api_key: str = os.getenv("OPENAI_API_KEY")):
        self.client = OpenAI(api_key=api_key)
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]

    def ask(self, user_msg: str, genre: str = "") -> str:
        context = f"[Genre: {genre}]\n" if genre else ""
        self.history.append({"role": "user", "content": context + user_msg})
        resp = self.client.chat.completions.create(
            model="gpt-4o",
            messages=self.history,
            temperature=0.7,
        )
        reply = resp.choices[0].message.content
        self.history.append({"role": "assistant", "content": reply})
        return reply

    async def ask_with_instrument(self, user_msg: str, genre: str, instrument: str, audio_path: str) -> dict:
        """Ask the tutor while simultaneously separating an instrument."""
        from src.audio.separate import separate_instrument
        result = separate_instrument(audio_path, instrument, output_dir="output/audio")
        audio_context = (
            f"I've isolated the {instrument} from the track. "
            f"Audio saved to: {result['target_path']}"
        )
        reply = self.ask(f"{user_msg}\n\n[AUDIO CONTEXT: {audio_context}]", genre)
        return {"reply": reply, "audio_path": str(result["target_path"])}
```

---

## Phase 4: Agent Loop (Discord / Chat Integration)

### Task 9: Agent command router

**Objective:** Map user intents to tutor actions (lesson, separate, quiz, explain)

**Files:**
- Create: `src/tutor/router.py`

**Intent routing:**

| User says | Agent does |
|---|---|
| "Teach me salsa" | Load lesson plan, start step 1 |
| "Isolate the conga" | Call SAM Audio, return WAV file |
| "Play me the clave in bars 1-4" | Span-based separation |
| "Quiz me on merengue" | Run quiz questions for genre |
| "What is the clave?" | LLM explanation with genre context |
| "Next step" | Advance lesson plan to next step |

---

## Phase 5: Deployment

### Task 10: Dockerfile & GPU setup

**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yml`

---

## Pitfalls & Notes

1. **SAM Audio requires HuggingFace access** — request checkpoint access at `facebook/sam-audio-large` before running. Use `huggingface-cli login` or set `HF_TOKEN` env var.
2. **PE-AV model required** — `facebook/pe-av-large` must also be accessible.
3. **CARIBBEAN SAM PROMPTS** — SAM Audio text prompts work best as lowercase noun phrases: `"conga drum"`, `"clave"`, `"steel pan"`. Avoid sentences.
4. **GPU memory** — `sam-audio-large` with `reranking_candidates=8` needs ~16GB VRAM. Use `sam-audio-base` or reduce candidates for smaller GPUs.
5. **Audio format** — SAM Audio expects specific sample rates (processor dependent). Always resample with `torchaudio.transforms.Resample` before inference.
6. **Latency** — full separation with span prediction + reranking takes 5-15 sec per track. Pre-separate commonly requested instruments and cache results.
7. **No audio prompting** — SAM Audio does NOT support using audio files as prompts (only text, visual, span). For "make it sound like X" features, use a different model.
8. **LLM + tool calling** — for production, use OpenAI function calling or Anthropic tool use to let the LLM decide when to call the separation API vs. answer from knowledge.

---

## File Tree (Final)

```
caribbean-agent/
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── README.md
├── data/
│   ├── genres.json
│   └── lessons/
│       └── salsa_beginner.json
├── src/
│   ├── __init__.py
│   ├── audio/
│   │   ├── __init__.py
│   │   ├── sam_loader.py
│   │   ├── separate.py
│   │   └── separate_span.py
│   ├── curriculum/
│   │   ├── __init__.py
│   │   ├── genres.py
│   │   └── lessons.py
│   └── tutor/
│       ├── __init__.py
│       ├── api.py
│       ├── llm_tutor.py
│       └── router.py
└── tests/
    ├── test_separate.py
    └── test_curriculum.py
```
