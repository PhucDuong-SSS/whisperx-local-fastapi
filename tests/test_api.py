import importlib
import json

from fastapi.testclient import TestClient


def test_health_and_job_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SERVICE_API_KEY", "test-key")
    import app.main as main
    main = importlib.reload(main)

    class MockRun:
        @staticmethod
        def run(cmd, stdout, stderr, check, timeout):
            out = tmp_path / "jobs" / cmd[1].split("/")[-2] / "output"
            out.mkdir(exist_ok=True)
            (out / "input.json").write_text(json.dumps({"language": "en", "segments": [
                {"start": 0.2, "end": 1.2, "text": "Hello world", "words": [
                    {"word": "Hello", "start": 0.2, "end": 0.5}, {"word": "world", "start": 0.6, "end": 1.2}
                ]}]}))
            (out / "input.srt").write_text("1\n00:00:00,200 --> 00:00:01,200\nHello world\n")
            (out / "input.vtt").write_text("WEBVTT\n")

    monkeypatch.setattr(main.subprocess, "run", MockRun.run)
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        denied = client.post("/api/v1/captions/jobs", files={"file": ("hi.mp3", b"x")})
        assert denied.status_code == 401
        created = client.post("/api/v1/captions/jobs", headers={"X-API-Key": "test-key"},
                              files={"file": ("hi.mp3", b"fake")}, data={"language": "en"})
        assert created.status_code == 202
        job_id = created.json()["data"]["jobId"]
        main._jobs_queue.join()
        status = client.get(f"/api/v1/captions/jobs/{job_id}", headers={"X-API-Key": "test-key"})
        assert status.json()["data"]["state"] == "completed"
        result = client.get(f"/api/v1/captions/jobs/{job_id}/result", headers={"X-API-Key": "test-key"})
        assert result.json()["data"]["segments"][0]["words"][0]["start"] == 0.2
        srt = client.get(f"/api/v1/captions/jobs/{job_id}/files/srt", headers={"X-API-Key": "test-key"})
        assert srt.status_code == 200
