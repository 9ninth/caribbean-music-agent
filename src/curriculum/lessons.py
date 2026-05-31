"""Load structured lesson plans from data/lessons/*.json."""
import json
from pathlib import Path
from dataclasses import dataclass, field

LESSONS_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "lessons"


@dataclass
class LessonStep:
    order: int
    title: str
    description: str
    action: str  # "listen", "listen_isolated", "practice", "quiz"
    instrument: str = ""
    sam_prompt: str = ""
    duration_sec: int = 0


@dataclass
class QuizQuestion:
    q: str
    a: str


@dataclass
class Lesson:
    genre: str
    level: str
    title: str
    duration_min: int
    steps: list[LessonStep] = field(default_factory=list)
    reference_track: str = ""
    quiz: list[QuizQuestion] = field(default_factory=list)


def load_lesson(genre: str, level: str = "beginner") -> Lesson:
    """Load a lesson from data/lessons/<genre>_<level>.json."""
    filename = f"{genre.lower()}_{level.lower()}.json"
    path = LESSONS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Lesson not found: {path}")
    raw = json.loads(path.read_text())
    steps = [LessonStep(**s) for s in raw.get("steps", [])]
    quiz = [QuizQuestion(**q) for q in raw.get("quiz", [])]
    return Lesson(
        genre=raw["genre"],
        level=raw["level"],
        title=raw["title"],
        duration_min=raw["duration_min"],
        steps=steps,
        reference_track=raw.get("reference_track", ""),
        quiz=quiz,
    )


def list_lessons() -> list[dict]:
    """List all available lessons as [{genre, level, title}, ...]."""
    lessons = []
    for p in sorted(LESSONS_DIR.glob("*.json")):
        raw = json.loads(p.read_text())
        lessons.append({
            "genre": raw.get("genre", ""),
            "level": raw.get("level", ""),
            "title": raw.get("title", ""),
            "file": p.name,
        })
    return lessons
