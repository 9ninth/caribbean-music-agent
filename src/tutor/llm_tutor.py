"""LLM-powered Caribbean music tutor.

Connects SAM Audio output + lesson context to an LLM that generates
interactive, music-aware lesson responses.
"""
import os
import json
from typing import Optional

from openai import OpenAI

SYSTEM_PROMPT = """You are a warm, knowledgeable Caribbean music instructor.
You teach salsa, merengue, bachata, soca, calypso, and reggaeton.

When a user asks to hear an instrument, you can isolate it from a track
using audio separation. Explain what to listen for: the rhythmic pattern,
how the instrument locks with the clave or bass, where it falls in the bar.

Keep responses concise and encouraging. Use musical terminology but
explain it when first introduced. Reference the genre's cultural roots
in the Caribbean when relevant.

You have access to these tools:
- "separate_instrument": isolate an instrument from a track
- "separate_span": isolate an instrument within a specific time window
- "get_lesson": load the next step in structured lesson plan
"""

FUNCTION_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "separate_instrument",
            "description": "Isolate a specific instrument from an audio track using SAM Audio.",
            "parameters": {
                "type": "object",
                "properties": {
                    "audio_path": {"type": "string", "description": "Path to the audio file"},
                    "instrument": {"type": "string", "description": "Instrument to isolate, lowercase noun phrase"},
                    "genre": {"type": "string", "description": "Genre context for the track"},
                },
                "required": ["audio_path", "instrument"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "separate_span",
            "description": "Isolate an instrument within a specific time range of a track.",
            "parameters": {
                "type": "object",
                "properties": {
                    "audio_path": {"type": "string"},
                    "instrument": {"type": "string"},
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                },
                "required": ["audio_path", "instrument", "start_sec", "end_sec"],
            },
        },
    },
]


class Tutor:
    def __init__(self, api_key: str | None = None, model: str = "gpt-4o"):
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self._active_track: str | None = None

    def set_active_track(self, audio_path: str):
        """Set the track the tutor is currently teaching from."""
        self._active_track = audio_path
        self.history.append({
            "role": "system",
            "content": f"Active track: {audio_path}",
        })

    def ask(self, user_msg: str, genre: str = "") -> str:
        context = f"[Genre: {genre}]\n" if genre else ""
        self.history.append({"role": "user", "content": context + user_msg})

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=self.history,
            tools=FUNCTION_SCHEMA,
            tool_choice="auto",
            temperature=0.7,
        )

        msg = resp.choices[0].message
        self.history.append(msg.model_dump())

        # If LLM calls a tool, execute and re-prompt
        if msg.tool_calls:
            return self._handle_tool_calls(msg.tool_calls, genre)

        return msg.content

    def _handle_tool_calls(self, tool_calls, genre: str) -> str:
        from src.audio.separate import separate_instrument
        from src.audio.separate_span import separate_span as do_span_sep

        for tc in tool_calls:
            args = json.loads(tc.function.arguments)

            if tc.function.name == "separate_instrument":
                result = separate_instrument(
                    audio_path=args["audio_path"],
                    instrument=args["instrument"],
                    output_dir="output/audio",
                )
                tool_result = json.dumps({
                    "status": "success",
                    "target_path": str(result["target_path"]),
                    "sample_rate": result["sample_rate"],
                })

            elif tc.function.name == "separate_span":
                result = do_span_sep(
                    audio_path=args["audio_path"],
                    instrument=args["instrument"],
                    start_sec=args["start_sec"],
                    end_sec=args["end_sec"],
                    output_dir="output/audio",
                )
                tool_result = json.dumps({
                    "status": "success",
                    "target_path": str(result["target_path"]),
                    "sample_rate": result["sample_rate"],
                    "duration_sec": result["duration_sec"],
                })
            else:
                tool_result = json.dumps({"error": f"Unknown tool: {tc.function.name}"})

            self.history.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": tool_result,
            })

        # Re-prompt LLM with tool results
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=self.history,
            temperature=0.7,
        )
        reply = resp.choices[0].message.content
        self.history.append({"role": "assistant", "content": reply})
        return reply
