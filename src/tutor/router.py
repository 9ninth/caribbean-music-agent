"""Command router — maps user intents to tutor actions.

Intent → Action mapping:
  "Teach me salsa"         → load_lesson + start step 1
  "Isolate the conga"      → separate_instrument
  "Play the clave bars 1-4" → separate_span
  "Quiz me on merengue"    → load lesson quiz
  "What is the clave?"     → LLM explanation with genre context
  "Next step"              → advance lesson plan
"""
from dataclasses import dataclass, field
from typing import Optional

from src.curriculum.genres import get_genre, load_genres
from src.curriculum.lessons import load_lesson, Lesson


@dataclass
class RouterState:
    current_genre: str = ""
    current_level: str = "beginner"
    current_lesson: Optional[Lesson] = None
    current_step: int = 0
    active_track: str = ""


_INTENTS = {
    "teach": ["teach", "lesson", "class", "start", "begin"],
    "separate": ["isolate", "separate", "hear the", "play the", "show me the"],
    "span": ["bars", "measures", "seconds", "from ", "until "],
    "quiz": ["quiz", "test", "question"],
    "explain": ["what is", "explain", "tell me about", "describe", "how does"],
    "next": ["next step", "next", "continue", "advance"],
    "genre": ["what genres", "list genres", "which genres"],
}


def classify_intent(user_msg: str) -> str:
    msg = user_msg.lower()
    for intent, triggers in _INTENTS.items():
        if any(t in msg for t in triggers):
            return intent
    return "general"


def extract_genre(user_msg: str) -> str:
    """Try to extract a genre name from the user message."""
    msg = user_msg.lower()
    for genre in load_genres():
        if genre in msg:
            return genre
    return ""


def extract_instrument(user_msg: str, genre: str = "") -> str:
    """Try to extract an instrument from user message. Falls back to full msg."""
    msg = user_msg.lower()
    # Try genre instrument list first
    if genre:
        try:
            g = get_genre(genre)
            for key, prompt in g.sam_prompts.items():
                if key in msg or prompt.lower() in msg:
                    return prompt
        except KeyError:
            pass
    # Common instrument keywords
    for kw in ["conga", "clave", "piano", "bass", "bongo", "steel pan", "accordion",
                "brass", "trumpet", "saxophone", "guitar", "drum", "synthesizer"]:
        if kw in msg:
            return kw
    return ""


def route(state: RouterState, user_msg: str, tutor) -> dict:
    """Route user message to the right action. Returns dict with response + optional audio."""
    intent = classify_intent(user_msg)
    genre = extract_genre(user_msg) or state.current_genre
    instrument = extract_instrument(user_msg, genre)

    if intent == "teach":
        try:
            lesson = load_lesson(genre, state.current_level)
            state.current_lesson = lesson
            state.current_genre = genre
            state.current_step = 0
            step = lesson.steps[0]
            reply = tutor.ask(
                f"Starting lesson '{lesson.title}' step 1: {step.title} - {step.description}",
                genre=genre,
            )
            return {"intent": "teach", "reply": reply, "step": step.title, "audio": step.sam_prompt}
        except FileNotFoundError:
            reply = tutor.ask(f"User wants to learn {genre} but no lesson plan exists yet. Suggest genres.", genre)
            return {"intent": "teach", "reply": reply}

    elif intent == "next" and state.current_lesson:
        state.current_step += 1
        if state.current_step >= len(state.current_lesson.steps):
            return {"intent": "complete", "reply": "You've completed the lesson! Ready for the next one or a quiz?"}
        step = state.current_lesson.steps[state.current_step]
        reply = tutor.ask(
            f"Moving to step {step.order}: {step.title} - {step.description}",
            genre=genre,
        )
        return {"intent": "next", "reply": reply, "step": step.title, "audio": step.sam_prompt}

    elif intent == "separate" and instrument:
        reply = tutor.ask(
            f"User wants to hear the {instrument} isolated from the track.",
            genre=genre,
        )
        return {"intent": "separate", "reply": reply, "audio": instrument}

    elif intent == "quiz" and state.current_lesson:
        quiz = state.current_lesson.quiz
        if not quiz:
            return {"intent": "quiz", "reply": "No quiz for this lesson yet."}
        q = quiz[0]
        return {"intent": "quiz", "reply": f"Quiz time! {q.q}", "answer": q.a}

    elif intent == "genre":
        genres = load_genres()
        names = [f"**{g.name}** — {g.description}" for g in genres.values()]
        return {"intent": "genre", "reply": "I teach:\n" + "\n".join(names)}

    else:
        # General question
        reply = tutor.ask(user_msg, genre=genre)
        return {"intent": "general", "reply": reply}
