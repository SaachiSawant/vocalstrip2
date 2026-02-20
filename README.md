# VocalStrip — AI Karaoke Converter

A fully self-hosted web app that strips vocals from any song using Meta's Demucs v4 neural network. Upload a track, pick your settings, and download clean instrumental + stem files.

---

## What it does

- **Vocal removal** → clean karaoke instrumental (2-stem mode)
- **Full stem separation** → vocals, drums, bass, other, guitar, piano (up to 6 stems)
- **Multiple models**: Demucs HT v4 (best), Demucs fine-tuned, MDX-Net Extra (fast)
- **Output formats**: WAV (lossless), MP3 320kbps, FLAC
- **In-browser audio preview** with seek, volume control per stem
- **Download individual stems** or all at once

All processing happens locally on your machine — audio never leaves your server.

---

## Requirements

- Python 3.10+
- pip
- ~4 GB disk space (for PyTorch + Demucs models, downloaded on first run)
- **GPU recommended** (NVIDIA with CUDA, or Apple Silicon MPS) — CPU works but is slow (~5–20 min per track)

---

## Installation

```bash
# 1. Clone or unzip this folder, then enter it
cd vocalstrip

# 2. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the server
python app.py
```

Then open **http://localhost:5000** in your browser.

The first time you convert a song, Demucs will automatically download the model weights (~320 MB for htdemucs). Subsequent runs use the cached model.

---

## Usage

1. **Drop or browse** for an audio file (MP3, WAV, FLAC, AAC, OGG, M4A)
2. **Choose a model**:
   - *Demucs v4 HT* — best quality, ~2–8 min per track on GPU
   - *Demucs v4 Fine-tuned* — slightly better vocal isolation
   - *MDX-Net Extra* — faster, still high quality
3. **Choose output format** (WAV, MP3, FLAC)
4. **Choose stem count**:
   - 2 stems: Vocals + Instrumental (karaoke track)
   - 4 stems: Vocals, Drums, Bass, Other
   - 6 stems: + Guitar, Piano (uses `htdemucs_6s` model automatically)
5. **Click Convert** and wait
6. **Preview** each stem in-browser or **Download**

---

## GPU Acceleration

Demucs auto-detects your GPU. To check:

```bash
python -c "import torch; print(torch.cuda.is_available())"   # NVIDIA
python -c "import torch; print(torch.backends.mps.is_available())"  # Apple
```

To force CPU (slower):
```bash
# Edit app.py, add to the demucs command:
cmd += ["--device", "cpu"]
```

---

## Project Structure

```
vocalstrip/
├── app.py              ← Flask backend + Demucs integration
├── requirements.txt    ← Python dependencies
├── templates/
│   └── index.html      ← Full frontend (drop zone, settings, player)
├── uploads/            ← Temp upload storage (auto-cleaned)
└── outputs/            ← Separated stem files (per job ID)
```

---

## Deployment (Production)

For a public server, use gunicorn + nginx:

```bash
pip install gunicorn
gunicorn -w 2 -b 0.0.0.0:8000 --timeout 600 app:app
```

Note: Set `--timeout 600` because Demucs can take several minutes per track.

Add nginx as a reverse proxy with a generous `proxy_read_timeout 600;`.

---

## Model Notes

| Model | Stems | Quality | Speed |
|-------|-------|---------|-------|
| htdemucs | 2 or 4 | ★★★★★ | ~3 min GPU |
| htdemucs_ft | 2 or 4 | ★★★★★ | ~3 min GPU |
| htdemucs_6s | 6 | ★★★★☆ | ~5 min GPU |
| mdx_extra | 2 or 4 | ★★★★☆ | ~1.5 min GPU |

---

## License

Uses [Demucs](https://github.com/facebookresearch/demucs) by Meta AI (MIT License).
Flask is BSD-licensed.
