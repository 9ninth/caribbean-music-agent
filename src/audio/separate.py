"""Separate instruments from Caribbean music tracks using SAM Audio.

Usage:
    result = separate_instrument("track.wav", "conga drum", output_dir="./output")
    # result["target_path"] -> ./output/track_conga_drum.wav
"""
import torch
import torchaudio
from pathlib import Path

from .sam_loader import get_model, get_sample_rate, get_device


def separate_instrument(
    audio_path: str | Path,
    instrument: str,
    predict_spans: bool = True,
    reranking_candidates: int = 8,
    output_dir: str | Path | None = None,
) -> dict:
    """
    Separate `instrument` from the audio at `audio_path`.

    Args:
        audio_path: Path to input audio file (wav/mp3/flac).
        instrument: Text prompt in lowercase noun-phrase form (e.g. "conga drum", "clave", "steel pan").
        predict_spans: Auto-detect time spans where instrument is active. Improves quality but adds latency.
        reranking_candidates: Generate N candidates and pick the best. Higher = better quality, more VRAM/time.
                              Use 8 for 12 GB GPUs with sam-audio-small.
        output_dir: If set, save target and residual WAVs here.

    Returns:
        dict with target_path, residual_path, target_tensor, residual_tensor, sample_rate
    """
    model, processor = get_model()
    device = get_device()
    sample_rate = get_sample_rate()

    # Prepare input
    batch = processor(
        audios=[str(audio_path)],
        descriptions=[instrument],
    ).to(device)

    # Run separation
    with torch.inference_mode():
        result = model.separate(
            batch,
            predict_spans=predict_spans,
            reranking_candidates=reranking_candidates,
        )

    target = result.target.cpu()
    residual = result.residual.cpu()

    target_path = None
    residual_path = None

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(audio_path).stem
        instr_slug = instrument.replace(" ", "_")
        target_path = out / f"{stem}_{instr_slug}.wav"
        residual_path = out / f"{stem}_residual.wav"
        torchaudio.save(str(target_path), target, sample_rate)
        torchaudio.save(str(residual_path), residual, sample_rate)

    return {
        "target_path": target_path,
        "residual_path": residual_path,
        "target_tensor": target,
        "residual_tensor": residual,
        "sample_rate": sample_rate,
    }
