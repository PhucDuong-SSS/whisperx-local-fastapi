"""Local WhisperX API. Run with one Uvicorn worker; single persistent FIFO job queue."""
from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import subprocess
import threading
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

logger = logging.getLogger("whisperx_api")
logging.basicConfig(level=logging.INFO)

BASE = Path(os.getenv("DATA_DIR", "./data")).resolve()
JOBS = BASE / "jobs"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
MODEL = os.getenv("WHISPER_MODEL", "small")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8" if DEVICE == "cpu" else "float16")
BATCH_SIZE = int(os.getenv("WHISPER_BATCH_SIZE", "4"))
TIMEOUT_SECONDS = int(os.getenv("JOB_TIMEOUT_SECONDS", "3600"))
API_KEY = os.getenv("SERVICE_API_KEY", "")
SUPPORTED_SUFFIXES = {".mp3", ".mp4", ".mov", ".m4a", ".wav", ".flac", ".ogg", ".webm", ".mkv", ".aac"}
LANGUAGES = {"auto", "en", "fr", "de", "it", "pt", "es", "nl", "vi"}
OUTPUTS = {"srt", "vtt", "json", "txt", "tsv"}
_jobs_queue: queue.Queue[str] = queue.Queue()
_worker_thread: threading.Thread | None = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def job_path(job_id: str) -> Path:
    try:
        value = uuid.UUID(job_id)
        if str(value) != job_id:
            raise ValueError("noncanonical uuid")
    except ValueError as exc:
        raise HTTPException(404, "Job not found") from exc
    path = JOBS / job_id
    if not (path / "job.json").is_file():
        raise HTTPException(404, "Job not found")
    return path


def read_job(path: Path) -> dict:
    return json.loads((path / "job.json").read_text(encoding="utf-8"))


def save_job(path: Path, info: dict) -> None:
    info["updatedAt"] = now()
    temp = path / "job.tmp"
    temp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path / "job.json")


def process_job(job_id: str) -> None:
    path = JOBS / job_id
    job = read_job(path)
    job["status"] = "processing"
    job["startedAt"] = now()
    save_job(path, job)
    out = path / "output"
    out.mkdir(exist_ok=True)
    cmd = [
        "whisperx", str(path / job["storedFile"]),
        "--model", MODEL,
        "--device", DEVICE,
        "--compute_type", COMPUTE_TYPE,
        "--batch_size", str(BATCH_SIZE),
        "--output_format", "all",
        "--output_dir", str(out),
        "--verbose", "False",
    ]
    if job["language"] != "auto":
        cmd += ["--language", job["language"]]
    if not job["align"]:
        cmd += ["--no_align"]
    try:
        # shell=False, no API keys in command line; logs only on disk.
        with (path / "worker.log").open("w", encoding="utf-8") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=TIMEOUT_SECONDS)
        result_files = {fmt: str(out / (Path(job["storedFile"]).stem + "." + fmt)) for fmt in OUTPUTS}
        result_files = {fmt: value for fmt, value in result_files.items() if Path(value).is_file()}
        if "json" not in result_files or "srt" not in result_files or "vtt" not in result_files:
            raise RuntimeError("output_missing")
        # Normalized, mobile-friendly result. Keep raw output files unchanged.
        raw = json.loads(Path(result_files["json"]).read_text(encoding="utf-8"))
        segments = []
        for seg in raw.get("segments", []):
            segments.append({
                "start": seg.get("start"), "end": seg.get("end"),
                "text": seg.get("text", "").strip(),
                "words": [{"word": w.get("word", "").strip(), "start": w.get("start"), "end": w.get("end")}
                          for w in seg.get("words", [])],
            })
        normalized = {"language": raw.get("language", job["language"]), "segments": segments}
        (out / "captions.json").write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")
        job["status"] = "completed"
        job["languageDetected"] = normalized["language"]
        job["segmentsCount"] = len(segments)
        job["errorCode"] = None
    except subprocess.TimeoutExpired:
        logger.exception("Job %s exceeded timeout", job_id)
        job["status"] = "failed"
        job["errorCode"] = "job_timeout"
    except subprocess.CalledProcessError as exc:
        logger.error("WhisperX job %s failed with exit code %s; see worker.log", job_id, exc.returncode)
        job["status"] = "failed"
        job["errorCode"] = "whisperx_failed"
    except Exception:
        logger.exception("WhisperX job %s failed", job_id)
        job["status"] = "failed"
        job["errorCode"] = "processing_failed"
    job["finishedAt"] = now()
    save_job(path, job)


def worker_loop() -> None:
    while True:
        job_id = _jobs_queue.get()
        try:
            process_job(job_id)
        except Exception:
            logger.exception("Unexpected queue error for job %s", job_id)
        finally:
            _jobs_queue.task_done()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _worker_thread
    JOBS.mkdir(parents=True, exist_ok=True)
    # Resume queued jobs; processing jobs were interrupted by a service restart.
    for folder in sorted(JOBS.iterdir()):
        if not folder.is_dir() or not (folder / "job.json").exists():
            continue
        try:
            job = read_job(folder)
            if job["status"] == "processing":
                job["status"] = "queued"
                job["startedAt"] = None
                save_job(folder, job)
            if job["status"] == "queued":
                _jobs_queue.put(folder.name)
        except Exception:
            logger.exception("Could not load job %s", folder.name)
    _worker_thread = threading.Thread(target=worker_loop, daemon=True)
    _worker_thread.start()
    yield


app = FastAPI(title="WhisperX Local Caption API", version="1.0.0", lifespan=lifespan)


def authenticate(x_api_key: Annotated[str | None, Header()] = None) -> None:
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "Unauthorized")


@app.get("/health")
def health():
    return {"status": True, "statusCode": 200, "data": {"service": "whisperx", "device": DEVICE, "model": MODEL}}


@app.post("/api/v1/captions/jobs", status_code=202)
async def create_job(
    file: Annotated[UploadFile, File()],
    language: Annotated[str, Form()] = "auto",
    align: Annotated[bool, Form()] = True,
    x_api_key: Annotated[str | None, Header()] = None,
):
    authenticate(x_api_key)
    if language not in LANGUAGES:
        raise HTTPException(422, detail=f"Unsupported language. Choose: {', '.join(sorted(LANGUAGES))}")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(415, "Unsupported file extension")
    job_id = str(uuid.uuid4())
    folder = JOBS / job_id
    folder.mkdir(parents=True)
    stored = "input" + suffix
    size = 0
    try:
        with (folder / stored).open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB")
                output.write(chunk)
        if size == 0:
            raise HTTPException(400, "Empty file")
        info = {"id": job_id, "status": "queued", "language": language, "align": align,
                "storedFile": stored, "sizeBytes": size, "createdAt": now(),
                "updatedAt": now(), "startedAt": None, "finishedAt": None, "errorCode": None}
        save_job(folder, info)
        _jobs_queue.put(job_id)
        return {"status": True, "statusCode": 202, "data": {"jobId": job_id, "state": "queued"}}
    except Exception:
        if not (folder / "job.json").exists():
            shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        await file.close()


@app.get("/api/v1/captions/jobs/{job_id}")
def get_job(job_id: str, x_api_key: Annotated[str | None, Header()] = None):
    authenticate(x_api_key)
    job = read_job(job_path(job_id))
    return {"status": True, "statusCode": 200, "data": {
        "jobId": job["id"], "state": job["status"], "errorCode": job.get("errorCode"),
        "language": job.get("languageDetected", job["language"]),
        "segmentsCount": job.get("segmentsCount"),
        "createdAt": job["createdAt"], "startedAt": job["startedAt"], "finishedAt": job["finishedAt"],
        "files": ({fmt: f"/api/v1/captions/jobs/{job_id}/files/{fmt}" for fmt in ["srt", "vtt", "json", "captions"]}
                  if job["status"] == "completed" else None),
    }}


@app.get("/api/v1/captions/jobs/{job_id}/result")
def get_result(job_id: str, x_api_key: Annotated[str | None, Header()] = None):
    authenticate(x_api_key)
    path = job_path(job_id)
    if read_job(path)["status"] != "completed":
        raise HTTPException(409, "Job not completed")
    result = json.loads((path / "output" / "captions.json").read_text(encoding="utf-8"))
    return {"status": True, "statusCode": 200, "data": result}


@app.get("/api/v1/captions/jobs/{job_id}/files/{file_format}")
def download(job_id: str, file_format: Literal["srt", "vtt", "json", "captions", "txt", "tsv"],
             x_api_key: Annotated[str | None, Header()] = None):
    authenticate(x_api_key)
    folder = job_path(job_id)
    job = read_job(folder)
    if job["status"] != "completed":
        raise HTTPException(409, "Job not completed")
    name = "captions.json" if file_format == "captions" else Path(job["storedFile"]).stem + "." + file_format
    path = folder / "output" / name
    if not path.is_file():
        raise HTTPException(404, "Output not found")
    return FileResponse(path, filename=name, media_type="application/json" if name.endswith(".json") else "text/plain; charset=utf-8")
