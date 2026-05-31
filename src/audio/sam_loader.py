"""SAM Audio model singleton loader.

Uses sam-audio-small by default (fits in 12 GB VRAM with reranking=8).
Set SAM_MODEL env var to override (small/base/large).
"""
from functools import lru_cache
from os import getenv
import torch

DEFAULT_MODEL = getenv("SAM_MODEL", "facebook/sam-audio-small")


@lru_cache(maxsize=1)
def get_model(device: str | None = None) -> tuple:
    """Load SAM Audio model. Call once, reuse. Singleton."""
    from sam_audio import SAMAudio, SAMAudioProcessor

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[sam_loader] Loading {DEFAULT_MODEL} on {device}...")
    model = SAMAudio.from_pretrained(DEFAULT_MODEL)
    processor = SAMAudioProcessor.from_pretrained(DEFAULT_MODEL)
    model = model.eval().to(device)
    print(f"[sam_loader] Model loaded.")
    return model, processor


def get_sample_rate() -> int:
    _, processor = get_model()
    return processor.audio_sampling_rate


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"
