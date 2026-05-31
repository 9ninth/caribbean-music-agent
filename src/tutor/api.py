"""Caribbean Music Instructor Agent — FastAPI server."""
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.audio.separate import separate_instrument
from src.audio.separate_span import separate_span
from src.curriculum.genres import load_genres, get_genre
from src.curriculum.lessons import load_lesson, list_lessons

app = FastAPI(title="Caribbean Music Instructor Agent", version="0.1.0")

OUTPUT_DIR = Path("output/audio")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---- Request / Response models ----

class SeparateRequest(BaseModel):
    audio_url: str | None = None
    instrument: str  # e.g. "conga drum", "clave", "steel pan"
    genre: str | None = None  # optional context
    predict_spans: bool = True
    reranking_candidates: int = 8


class SeparateSpanRequest(BaseModel):
    audio_url: str
    instrument: str
    start_sec: float
    end_sec: float


class LessonRequest(BaseModel):
    genre: str
    level: str = "beginner"


# ---- Endpoints ----

@app.get("/")
def root():
    return {
        "agent": "Caribbean Music Instructor",
        "version": "0.1.0",
        "model": "SAM Audio Small",
        "gpu_required": "12 GB VRAM",
    }


@app.get("/genres")
def list_genres():
    genres = load_genres()
    return {
        "genres": [
            {
                "name": g.name,
                "instruments": g.instruments,
                "tempo_bpm": g.tempo_bpm,
                "description": g.description,
            }
            for g in genres.values()
        ]
    }


@app.get("/genres/{genre}")
def get_genre_detail(genre: str):
    try:
        g = get_genre(genre)
    except KeyError:
        raise HTTPException(404, f"Genre '{genre}' not found")
    return {
        "name": g.name,
        "instruments": g.instruments,
        "sam_prompts": g.sam_prompts,
        "tempo_bpm": g.tempo_bpm,
        "time_signature": g.time_signature,
        "key_pattern": g.key_pattern,
        "description": g.description,
    }


@app.post("/lesson")
def get_lesson(req: LessonRequest):
    try:
        lesson = load_lesson(req.genre, req.level)
    except FileNotFoundError:
        raise HTTPException(404, f"Lesson not found: {req.genre}/{req.level}")
    return {
        "title": lesson.title,
        "genre": lesson.genre,
        "level": lesson.level,
        "duration_min": lesson.duration_min,
        "steps": [
            {
                "order": s.order,
                "title": s.title,
                "description": s.description,
                "action": s.action,
                "instrument": s.instrument,
                "sam_prompt": s.sam_prompt,
            }
            for s in lesson.steps
        ],
        "quiz": [{"q": q.q, "a": q.a} for q in lesson.quiz],
    }


@app.get("/lessons")
def get_lesson_list():
    return {"lessons": list_lessons()}


@app.post("/separate")
def run_separation(req: SeparateRequest):
    """Separate an instrument from an audio track. Returns paths to isolated WAVs."""
    if not req.audio_url:
        raise HTTPException(400, "audio_url is required")

    result = separate_instrument(
        audio_path=req.audio_url,
        instrument=req.instrument,
        predict_spans=req.predict_spans,
        reranking_candidates=req.reranking_candidates,
        output_dir=OUTPUT_DIR,
    )
    return {
        "instrument": req.instrument,
        "target_path": str(result["target_path"]),
        "residual_path": str(result["residual_path"]),
        "sample_rate": result["sample_rate"],
    }


@app.post("/separate-span")
def run_span_separation(req: SeparateSpanRequest):
    """Isolate an instrument within a specific time window."""
    if not req.audio_url:
        raise HTTPException(400, "audio_url is required")

    result = separate_span(
        audio_path=req.audio_url,
        instrument=req.instrument,
        start_sec=req.start_sec,
        end_sec=req.end_sec,
        output_dir=OUTPUT_DIR,
    )
    return {
        "instrument": req.instrument,
        "target_path": str(result["target_path"]),
        "sample_rate": result["sample_rate"],
        "start_sec": result["start_sec"],
        "end_sec": result["end_sec"],
    }


@app.get("/audio/{filename}")
def get_audio(filename: str):
    """Serve separated audio files."""
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(404, "Audio file not found")
    return FileResponse(str(path), media_type="audio/wav")


def start():
    import uvicorn
    uvicorn.run("src.tutor.api:app", host="0.0.0.0", port=8000, reload=True)
