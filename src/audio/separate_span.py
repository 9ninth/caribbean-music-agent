"""Span-based separation — isolate instruments within a specific time window.

Useful for extracting a clave pattern in bars 1–4, a conga fill, or any
specific phrase from a longer track.
"""
import torch
import torchaudio
from pathlib import Path

from .sam_loader import get_model, get_sample_rate, get_device


def separate_span(
    audio_path: str | Path,
    instrument: str,
    start_sec: float,
    end_sec: float,
    output_dir: str | Path | None = None,
) -> dict:
    """
    Use SAM Audio to isolate `instrument` between start_sec and end_sec.

    This first slices the audio to the span, then runs text-prompted separation
    on just that segment. Useful for extracting specific rhythmic phrases,
    breaks, or fills from Caribbean tracks.

    Args:
        audio_path: Input audio file.
        instrument: Lowercase noun phrase (e.g. "conga drum", "piano", "clave").
        start_sec: Start of the time window in seconds.
        end_sec: End of the time window in seconds.
        output_dir: If set, save extracted WAV here.

    Returns:
        dict with target_path, target_tensor, sample_rate, start_sec, end_sec
    """
    model, processor = get_model()
    device = get_device()
    model_sr = get_sample_rate()

    # Load and resample
    waveform, file_sr = torchaudio.load(str(audio_path))
    if file_sr != model_sr:
        resampler = torchaudio.transforms.Resample(file_sr, model_sr)
        waveform = resampler(waveform)

    # Slice to time span
    start_frame = int(start_sec * model_sr)
    end_frame = int(end_sec * model_sr)
    end_frame = min(end_frame, waveform.shape[1])  # clamp to audio length
    span_waveform = waveform[:, start_frame:end_frame]

    # Run separation on the span
    batch = processor(
        audios=[span_waveform],
        descriptions=[instrument],
    ).to(device)

    with torch.inference_mode():
        result = model.separate(batch, predict_spans=True, reranking_candidates=8)

    target = result.target.cpu()

    target_path = None
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(audio_path).stem
        instr_slug = instrument.replace(" ", "_")
        target_path = out / f"{stem}_{instr_slug}_{start_sec}s-{end_sec}s.wav"
        torchaudio.save(str(target_path), target, model_sr)

    return {
        "target_path": target_path,
        "target_tensor": target,
        "sample_rate": model_sr,
        "start_sec": start_sec,
        "end_sec": end_sec,
        "duration_sec": end_sec - start_sec,
    }
