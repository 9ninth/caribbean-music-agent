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


_GENRES_CACHE: dict[str, Genre] | None = None


def load_genres() -> dict[str, Genre]:
    """Load all genres from data/genres.json, cached after first call."""
    global _GENRES_CACHE
    if _GENRES_CACHE is not None:
        return _GENRES_CACHE
    raw = json.loads((DATA_DIR / "genres.json").read_text())
    _GENRES_CACHE = {name: Genre(name=name, **params) for name, params in raw.items()}
    return _GENRES_CACHE


def get_genre(name: str) -> Genre:
    """Get a single genre by name (case-insensitive). Raises KeyError if missing."""
    return load_genres()[name.lower()]


def get_sam_prompt(genre: str, instrument_key: str) -> str:
    """Get the SAM Audio text prompt for a specific instrument within a genre.

    Example:
        get_sam_prompt("salsa", "conga") -> "conga drum"
    """
    g = get_genre(genre)
    if instrument_key.lower() not in g.sam_prompts:
        raise KeyError(
            f"Instrument key '{instrument_key}' not found in {genre}. "
            f"Available: {list(g.sam_prompts.keys())}"
        )
    return g.sam_prompts[instrument_key.lower()]
