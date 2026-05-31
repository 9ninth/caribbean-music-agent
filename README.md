# 🎵 Caribbean Music Instructor Agent

AI-powered music tutor tailored to Caribbean genres (salsa, merengue, bachata, soca, calypso, reggaeton). Uses Meta's [SAM Audio](https://github.com/facebookresearch/sam-audio) to isolate individual instruments from real music tracks for interactive lessons.

## Architecture

1. **SAM Audio** isolates instruments via text prompts (e.g. "conga drum", "clave")
2. **Curriculum Engine** with genre-specific lesson plans
3. **LLM Tutor** explains rhythm patterns, timing, and gives practice drills

## Requirements

- Python 3.11+
- NVIDIA GPU with 12 GB VRAM (RTX 4070 Ti confirmed)
- HuggingFace access for `facebook/sam-audio-small` model
- OpenAI API key for the LLM tutor

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env  # Fill in your API keys
huggingface-cli login  # Required for SAM Audio checkpoint access
caribbean-agent        # Starts FastAPI server on port 8000
```

## API

| Endpoint | Method | Description |
|---|---|---|
| `/genres` | GET | List supported Caribbean genres |
| `/lesson` | POST | Get lesson plan for a genre/level |
| `/separate` | POST | Isolate instrument from audio track |

## Hardware Notes

| GPU | Model | Config |
|---|---|---|
| RTX 4070 Ti (12 GB) | sam-audio-small | reranking=8, clips ≤20s |
| RTX 3060 (12 GB) | sam-audio-small | reranking=4 |
| RTX 4090 (24 GB) | sam-audio-large | full quality |

## License

MIT (application code). SAM Audio uses the [SAM License](https://github.com/facebookresearch/sam-audio/blob/main/LICENSE).
