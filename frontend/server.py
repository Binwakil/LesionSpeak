"""LesionSpeak research frontend: local web app around the published Aux-LA-VT checkpoints.

Run from the repository root after building the web UI (see README):

    python frontend/server.py --seed 42              # CUDA GPU, study protocol (bfloat16)
    python frontend/server.py --seed 42 --device cpu # slow float32 CPU fallback

Open http://127.0.0.1:7861. The app binds to localhost only. Uploaded volumes and their
montages live in a temporary directory and are deleted after one hour, when the user deletes
them, or when the app stops. Folders left by a killed server are removed at the next start.
"""
from __future__ import annotations

import argparse
import json
import queue
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from findings import extract_findings  # noqa: E402
from lesionspeak.inference import SEQUENCES, Predictor, prepare_mri, registry  # noqa: E402

CITATION = {
    "text": "Wakili et al., LesionSpeak: Segmentation-Guided LoRA Adaptation of a Vision-Language Model for "
            "Grounded Brain MRI Report Generation. Smart Health 42 (2026) 100734.",
    "doi": "https://doi.org/10.1016/j.smhl.2026.100734",
}
TURN_LABELS = ["Hemisphere", "Compartments", "Finding"]
MAX_BYTES = 512 * 1024 * 1024
RETENTION_S = 3600
_ID = re.compile(r"^[a-f0-9]{16}$")

STATE: dict = {"predictor": None, "seed": None, "args": None, "workdir": None}
MODEL_LOCK = threading.Lock()


def remove_workdir() -> None:
    if STATE["workdir"] is not None:
        shutil.rmtree(STATE["workdir"], ignore_errors=True)
        STATE["workdir"] = None


@asynccontextmanager
async def lifespan(_app):
    # Runs on Ctrl+C and SIGTERM; uvicorn re-raises the signal afterwards, which skips atexit.
    yield
    remove_workdir()


app = FastAPI(title="LesionSpeak frontend", docs_url=None, redoc_url=None, lifespan=lifespan)


def workdir() -> Path:
    if STATE["workdir"] is None:
        STATE["workdir"] = Path(tempfile.mkdtemp(prefix="lesionspeak-frontend-"))
    return STATE["workdir"]


def purge_stale_workdirs() -> None:
    """Remove upload folders left by a server that was killed before it could clean up."""
    cutoff = time.time() - RETENTION_S
    for folder in Path(tempfile.gettempdir()).glob("lesionspeak-frontend-*"):
        if folder.is_dir() and folder.stat().st_mtime < cutoff and all(f.stat().st_mtime < cutoff for f in folder.iterdir()):
            shutil.rmtree(folder, ignore_errors=True)


def purge_expired() -> None:
    cutoff = time.time() - RETENTION_S
    for folder in workdir().iterdir():
        if folder.is_dir() and folder.stat().st_mtime < cutoff:
            shutil.rmtree(folder, ignore_errors=True)


def study_dir(study_id: str) -> Path:
    if not _ID.match(study_id):
        raise HTTPException(400, "invalid study id")
    folder = workdir() / study_id
    if not folder.is_dir():
        raise HTTPException(404, "unknown or expired study")
    return folder


def predictor_for(seed: int) -> Predictor:
    """Keep one checkpoint in memory; switching seeds replaces it."""
    args = STATE["args"]
    if STATE["predictor"] is None or STATE["seed"] != seed:
        STATE["predictor"] = None
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        adapter = args.adapter if seed == args.seed else None
        STATE["predictor"] = Predictor(seed, adapter, args.base, args.device)
        STATE["seed"] = seed
    return STATE["predictor"]


@app.get("/api/info")
def info():
    spec = registry()
    return {
        "device": STATE["args"].device,
        "default_seed": STATE["args"].seed,
        "seeds": [{"seed": int(seed), "repo_id": entry["repo_id"], "url": f"https://huggingface.co/{entry['repo_id']}" if entry["repo_id"] else None}
                  for seed, entry in spec["models"].items()],
        "sequences": [{"key": key, "label": label} for key, label in SEQUENCES.items()],
        "citation": CITATION,
        "retention_minutes": RETENTION_S // 60,
    }


@app.post("/api/studies")
async def upload(file: UploadFile = File(...)):
    purge_expired()
    name = (file.filename or "").lower()
    if not name.endswith((".nii", ".nii.gz")):
        raise HTTPException(422, "Choose one 3D NIfTI MRI (.nii or .nii.gz)")
    content = await file.read()
    if len(content) > MAX_BYTES:
        raise HTTPException(422, f"File is larger than {MAX_BYTES // 2**20} MB")
    study_id = secrets.token_hex(8)
    folder = workdir() / study_id
    folder.mkdir()
    volume = folder / ("volume.nii.gz" if name.endswith(".gz") else "volume.nii")
    volume.write_bytes(content)
    try:
        montage, metadata = prepare_mri(volume)
    except Exception as exc:  # unreadable or non-3D volume
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(422, f"Could not read this MRI: {exc}")
    montage.save(folder / "montage.png")
    meta = {
        "id": study_id, "filename": file.filename, "volume": volume.name,
        "shape": metadata["source_shape"], "orientation": metadata["source_orientation"],
        "planes": [int(z) for z in metadata["selected_planes"]], "extent": [int(v) for v in metadata["extent"]],
        "canonical_shape": [int(v) for v in metadata["canonical_shape"]],
        "spacing_mm": _spacing(volume),
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    return meta


def _spacing(path: Path) -> list[float]:
    import nibabel as nib
    return [round(float(z), 3) for z in nib.load(str(path)).header.get_zooms()[:3]]


@app.get("/api/studies/{study_id}/volume.nii.gz")
def volume_file(study_id: str):
    folder = study_dir(study_id)
    meta = json.loads((folder / "meta.json").read_text())
    return FileResponse(folder / meta["volume"], media_type="application/gzip")


@app.get("/api/studies/{study_id}/montage.png")
def montage_file(study_id: str):
    return FileResponse(study_dir(study_id) / "montage.png", media_type="image/png")


@app.delete("/api/studies/{study_id}")
def delete_study(study_id: str):
    shutil.rmtree(study_dir(study_id), ignore_errors=True)
    return {"deleted": study_id}


class PredictRequest(BaseModel):
    sequence: str
    seed: int = 42


@app.post("/api/studies/{study_id}/predict")
def predict(study_id: str, body: PredictRequest):
    folder = study_dir(study_id)
    if body.sequence not in SEQUENCES:
        raise HTTPException(422, "unknown MRI sequence")
    if str(body.seed) not in registry()["models"]:
        raise HTTPException(422, "choose seed 42, 43 or 44")
    meta = json.loads((folder / "meta.json").read_text())
    events: queue.Queue = queue.Queue()

    def work():
        started = time.time()
        try:
            with MODEL_LOCK:
                events.put({"type": "status", "message": "Loading the checkpoint (the first run downloads and loads the weights)"})
                model = predictor_for(body.seed)
                model._load()  # load now so the status below is accurate; a no-op once loaded
                events.put({"type": "status", "message": "Generating: hemisphere, then compartments, then finding"})
                _, result = model.predict(
                    folder / meta["volume"], body.sequence,
                    on_answer=lambda i, text: events.put({"type": "turn", "index": i, "label": TURN_LABELS[i], "text": text}),
                )
            result.pop("preprocessing", None)
            events.put({"type": "done", **result, "seconds": round(time.time() - started, 1),
                        "findings": extract_findings(result["finding"])})
        except Exception as exc:  # report failures to the page instead of dropping the stream
            events.put({"type": "error", "error": str(exc)})
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def stream():
        while (event := events.get()) is not None:
            yield json.dumps(event) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


def mount_frontend() -> None:
    dist = Path(__file__).resolve().parent / "web" / "dist"
    if not dist.is_dir():
        @app.get("/")
        def missing():
            return JSONResponse({"detail": "Build the web UI first: cd frontend/web && npm ci && npm run build"})
        return
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(dist / "index.html")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44], default=42, help="checkpoint loaded first (others load on demand)")
    parser.add_argument("--adapter", help="optional local adapter directory for --seed (checksum-verified)")
    parser.add_argument("--base", help="optional local LLaVA-v1.5-7B directory")
    parser.add_argument("--device", default="cuda:0", help="cuda:N (study protocol) or cpu (slow float32 fallback)")
    parser.add_argument("--port", type=int, default=7861)
    STATE["args"] = parser.parse_args()
    purge_stale_workdirs()
    mount_frontend()
    import uvicorn
    try:
        uvicorn.run(app, host="127.0.0.1", port=STATE["args"].port, log_level="info")
    finally:
        remove_workdir()


if __name__ == "__main__":
    main()
