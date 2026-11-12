# WhisperX Local FastAPI – Caption / Subtitle Jobs

Standalone local API for WhisperX transcription + optional forced alignment. Output: SRT, VTT, TXT, TSV, WhisperX raw JSON, and normalized captions JSON. No Gemini API. No MongoDB or Redis required for this local demo.

## Requirements

- Ubuntu/Linux recommended; Python 3.10–3.12 recommended (use an interpreter compatible with latest WhisperX and PyTorch).
- `ffmpeg` on PATH.
- Internet for the **first download of speech and alignment models**. Once all models are cached, inference can be offline.
- Enough RAM/disk to load models. CPU works but can be slow; NVIDIA/CUDA requires correctly installed CUDA/PyTorch.

## Install on Ubuntu

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
./run.sh
```

Swagger: http://127.0.0.1:8000/docs

**Important:** only use one Uvicorn worker. This demo uses a thread + disk queue inside a single process. Bind to 127.0.0.1; do not expose directly to the Internet. Before production replace the embedded queue with Redis/BullMQ or a dedicated durable queue, use TLS/proxy auth, ownership checks, metrics, and cleanup/retention.

## Test API

Health:
```bash
curl http://127.0.0.1:8000/health
```

Submit audio/video (7 app languages: en, fr, de, it, pt, es, nl; `auto` and `vi` supported too):
```bash
curl -X POST 'http://127.0.0.1:8000/api/v1/captions/jobs' \
  -H 'X-API-Key: local-demo-key-change-me' \
  -F 'file=@./sample.mp4' \
  -F 'language=en' \
  -F 'align=true'
```

Response (202):
```json
{"status":true,"statusCode":202,"data":{"jobId":"<uuid>","state":"queued"}}
```

Then replace `<uuid>` with jobId:
```bash
curl -H 'X-API-Key: local-demo-key-change-me' \
  'http://127.0.0.1:8000/api/v1/captions/jobs/<uuid>'

curl -H 'X-API-Key: local-demo-key-change-me' \
  'http://127.0.0.1:8000/api/v1/captions/jobs/<uuid>/result'

curl -H 'X-API-Key: local-demo-key-change-me' \
  'http://127.0.0.1:8000/api/v1/captions/jobs/<uuid>/files/srt' -o subtitles.srt

curl -H 'X-API-Key: local-demo-key-change-me' \
  'http://127.0.0.1:8000/api/v1/captions/jobs/<uuid>/files/vtt' -o subtitles.vtt
```

The first run often takes longer because WhisperX downloads models from Hugging Face/model sources.

## Configuration

| Key | Default | Description |
| --- | --- | --- |
| `SERVICE_API_KEY` | empty | Set in `.env`, passed via `X-API-Key` |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_MODEL` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3` etc. |
| `WHISPER_COMPUTE_TYPE` | `int8` on CPU | `int8` CPU, `float16` GPU |
| `WHISPER_BATCH_SIZE` | `4` | Lower if memory is limited |
| `MAX_UPLOAD_MB` | `200` | Max uploaded bytes |
| `JOB_TIMEOUT_SECONDS` | `3600` | Hard timeout per job |
| `DATA_DIR` | `./data` | Input/output/job metadata location |

GPU example: `WHISPER_DEVICE=cuda`, `WHISPER_COMPUTE_TYPE=float16`, and compatible CUDA/PyTorch installation. Check `nvidia-smi` and `python -c 'import torch; print(torch.cuda.is_available())'`.

## Files & job state

`data/jobs/<uuid>/input.mp4`, `job.json`, `worker.log`, and output files. Job states: `queued`, `processing`, `completed`, `failed`. Interrupted processing jobs are re-queued on restart. Only 1 job runs at a time; no cancel endpoint, retries, TTL cleanup, or multi-process coordination in this local demo.

WhisperX `words` may omit timestamps for unalignable words. JSON leaves such fields as `null`. Never assume every word has numeric start/end. For unsupported language-specific alignment models, submit `align=false` as a fallback (no word timestamps).

### Troubleshooting

- `whisperx: command not found`: activate `.venv` and verify `which whisperx`.
- Failed job: check `data/jobs/<uuid>/worker.log`, and server console logs. API exposes safe `errorCode` only.
- CPU is slow: test `WHISPER_MODEL=base` / `tiny` and `WHISPER_BATCH_SIZE=1`.
- CUDA error: test `WHISPER_DEVICE=cpu` first and verify CUDA/PyTorch runtime.
- Some speech languages require alignment models that are not preconfigured; retry with `align=false`.

  [whisperx-local-fastapi-parallel.zip](https://github.com/user-attachments/files/34732906/whisperx-local-fastapi-parallel.zip)
WHISPER_DEVICE=cpu
WHISPER_MODEL=small
WHISPER_COMPUTE_TYPE=int8
WHISPER_BATCH_SIZE=2

MAX_CONCURRENT_JOBS=2
MAX_PENDING_JOBS=20
WHISPER_THREADS_PER_JOB=2

JOB_TIMEOUT_SECONDS=3600

systemd-run --user --scope \
  -p CPUQuota=200% \
  -p MemoryMax=4G \
  -p MemorySwapMax=0 \
  -- ./run.sh

## NestJS integration later

NestJS can post multipart video or extracted audio to `POST /api/v1/captions/jobs`, store `jobId`, and poll `GET /api/v1/captions/jobs/{jobId}`. Don't expose FastAPI service directly to mobile in production.
