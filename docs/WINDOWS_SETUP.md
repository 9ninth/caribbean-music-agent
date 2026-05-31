# Windows Setup Guide — Caribbean Music Instructor Agent

> For Juan's home workstation (Windows + RTX 4070 Ti)

---

## Prerequisites

### 1. Python 3.11+
Download and install from https://www.python.org/downloads/
- **Check "Add Python to PATH"** during install
- Verify: `python --version`

### 2. NVIDIA CUDA Toolkit
Required for SAM Audio GPU inference.
- Download CUDA 12.x: https://developer.nvidia.com/cuda-downloads
- Choose "Windows" → "x86_64" → "11" → "exe (local)"
- Verify: `nvidia-smi` (should show your RTX 4070 Ti)

### 3. PyTorch with CUDA
Install the CUDA-enabled PyTorch BEFORE everything else:
```powershell
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 4. FFmpeg
Required for audio format conversion.
- Download: https://www.gyan.dev/ffmpeg/builds/ (get "ffmpeg-release-essentials.zip")
- Extract to `C:\ffmpeg`
- Add `C:\ffmpeg\bin` to your system PATH
- Verify: `ffmpeg -version`

### 5. Git
- Download: https://git-scm.com/download/win
- Verify: `git --version`

---

## Setup

```powershell
# Clone the repo
git clone https://github.com/9ninth/caribbean-music-agent.git
cd caribbean-music-agent

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
copy .env.example .env
# Edit .env and add your OPENAI_API_KEY

# Authenticate with HuggingFace (required for SAM Audio model)
pip install huggingface_hub
huggingface-cli login
# Request model access at: https://huggingface.co/facebook/sam-audio-small

# Run the server
python -m uvicorn src.tutor.api:app --host 127.0.0.1 --port 8000
```

---

## Verify Installation

```powershell
# Check server is running
curl http://127.0.0.1:8000/

# Expected response:
# {"agent":"Caribbean Music Instructor","version":"0.1.0","model":"SAM Audio Small","gpu_required":"12 GB VRAM"}

# Run tests
pytest tests/ -v
```

---

## Test the Separation

```powershell
# Place a Caribbean music WAV file in the project root
# Then isolate the conga:

python -c "from src.audio.separate import separate_instrument; result = separate_instrument('your_track.wav', 'conga drum', output_dir='output/audio'); print(result['target_path'])"
```

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `CUDA out of memory` | Set `reranking_candidates=1` in your API call, or use clip lengths < 10s |
| `ModuleNotFoundError: sam_audio` | Run `pip install sam_audio` (note: underscore, not hyphen) |
| FFmpeg not found | Make sure `C:\ffmpeg\bin` is in your system PATH, restart terminal |
| HuggingFace auth error | Run `huggingface-cli login` and ensure access was granted for `facebook/sam-audio-small` |
| `torchaudio` CUDA error | Reinstall: `pip install torchaudio --index-url https://download.pytorch.org/whl/cu121` |
