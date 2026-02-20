import uuid
import threading
from pathlib import Path
from flask import Flask, request, jsonify, send_file, render_template

app = Flask(__name__)

UPLOAD_FOLDER = Path("uploads")
OUTPUT_FOLDER = Path("outputs")
UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"mp3", "wav", "flac", "aac", "ogg", "m4a", "opus"}
jobs = {}
jobs_lock = threading.Lock()
MODEL_MAP = {"htdemucs": "htdemucs", "mdx_extra": "mdx_extra", "htdemucs_ft": "htdemucs_ft"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def set_job(job_id, **kwargs):
    with jobs_lock:
        if job_id not in jobs:
            jobs[job_id] = {}
        jobs[job_id].update(kwargs)

def run_separation(job_id, input_path, model, stems, output_fmt):
    job_out_dir = OUTPUT_FOLDER / job_id
    job_out_dir.mkdir(parents=True, exist_ok=True)
    try:
        set_job(job_id, status="running", progress=10, message="Importing libraries...")
        import torch
        import soundfile as sf
        import numpy as np
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        set_job(job_id, progress=20, message="Loading model weights...")
        model_name = "htdemucs_6s" if stems == "6" else model
        separator = get_model(model_name)
        separator.eval()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        separator.to(device)

        set_job(job_id, progress=35, message="Loading audio file...")

        # Load audio using soundfile (avoids torchaudio/torchcodec entirely)
        wav_np, sr = sf.read(str(input_path), always_2d=True)  # (samples, channels)
        wav_np = wav_np.T.astype(np.float32)  # -> (channels, samples)
        wav = torch.from_numpy(wav_np)

        # Resample if needed
        if sr != separator.samplerate:
            import julius
            wav = julius.resample_frac(wav, sr, separator.samplerate)

        # Convert to correct number of channels
        if wav.shape[0] == 1 and separator.audio_channels == 2:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] == 2 and separator.audio_channels == 1:
            wav = wav.mean(0, keepdim=True)

        wav = wav.unsqueeze(0).to(device)  # add batch dim

        set_job(job_id, progress=45, message="Running neural separation (this takes a few minutes)...")
        with torch.no_grad():
            sources = apply_model(separator, wav, device=device, progress=False)

        set_job(job_id, progress=85, message="Saving stems...")
        sources = sources[0]  # remove batch dim
        source_names = separator.sources

        if stems == "2":
            vocal_idx = source_names.index("vocals")
            vocal = sources[vocal_idx]
            instrumental = sources.sum(0) - vocal
            stems_to_save = {"vocals": vocal, "no_vocals": instrumental}
        else:
            stems_to_save = {name: sources[i] for i, name in enumerate(source_names)}

        # Clean track name
        track_name = input_path.stem
        parts = track_name.split("_", 1)
        if len(parts) == 2:
            track_name = parts[1]

        result_stems = []
        for stem_name, stem_wav in stems_to_save.items():
            filename = f"{track_name}_{stem_name}.wav"
            out_path = job_out_dir / filename
            wav_np = stem_wav.cpu().numpy()
            if wav_np.ndim == 2:
                wav_np = wav_np.T  # soundfile wants (samples, channels)
            sf.write(str(out_path), wav_np, separator.samplerate)
            size_mb = round(out_path.stat().st_size / 1024 / 1024, 2)
            result_stems.append({
                "stem": stem_name,
                "filename": filename,
                "size_mb": size_mb,
                "url": f"/download/{job_id}/{filename}",
            })

        set_job(job_id, status="done", progress=100, message="Complete!", stems=result_stems)

    except Exception as e:
        import traceback
        traceback.print_exc()
        set_job(job_id, status="error", progress=0, message=str(e), error=str(e))
    finally:
        try:
            input_path.unlink()
        except Exception:
            pass

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if not file or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400
    model = request.form.get("model", "htdemucs")
    stems = request.form.get("stems", "2")
    output_fmt = request.form.get("format", "wav")
    if model not in MODEL_MAP:
        model = "htdemucs"
    job_id = str(uuid.uuid4())
    input_path = UPLOAD_FOLDER / f"{job_id}_{file.filename}"
    file.save(input_path)
    set_job(job_id, status="queued", progress=0, message="Queued...", stems=[])
    threading.Thread(target=run_separation, args=(job_id, input_path, MODEL_MAP[model], stems, output_fmt), daemon=True).start()
    return jsonify({"job_id": job_id})

@app.route("/status/<job_id>")
def status(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)

@app.route("/download/<job_id>/<filename>")
def download(job_id, filename):
    file_path = OUTPUT_FOLDER / job_id / Path(filename).name
    if not file_path.exists():
        return jsonify({"error": "File not found"}), 404
    return send_file(file_path, as_attachment=True, download_name=Path(filename).name)

if __name__ == "__main__":
    app.run(debug=True, port=5000, threaded=True)
