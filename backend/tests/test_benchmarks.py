"""Tests for the benchmark matrix API, generation metrics, and dataset export."""

import io
import json
import zipfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.database import session as db_session
from backend.main import app


@pytest.fixture()
def isolated_app(tmp_path, monkeypatch):
    """Point Voicebox data dir at a temp folder and initialize a fresh DB."""
    monkeypatch.setattr(config, "get_data_dir", lambda: tmp_path)
    monkeypatch.setattr(config, "get_db_path", lambda: tmp_path / "voicebox.db")
    db_session.init_db()
    with TestClient(app, base_url="http://localhost") as client:
        yield client, tmp_path


def _make_fake_backend():
    backend = MagicMock()
    backend.device = "cpu"
    backend.is_loaded.return_value = False
    backend.load_model = AsyncMock(return_value=None)
    backend.unload_model = MagicMock(return_value=None)
    backend.create_voice_prompt = AsyncMock(return_value=({"voice_type": "preset"}, False))
    audio = np.zeros(24000, dtype=np.float32)  # 1.0s at 24kHz
    backend.generate = AsyncMock(return_value=(audio, 24000))
    return backend


def test_benchmark_matrix_and_exports(isolated_app):
    client, _tmp_path = isolated_app

    # Create a preset profile so no audio sample upload is needed
    resp = client.post(
        "/profiles",
        json={
            "name": "bench-kokoro",
            "voice_type": "preset",
            "language": "en",
            "preset_engine": "kokoro",
            "preset_voice_id": "af_heart",
        },
    )
    assert resp.status_code == 200, resp.text
    profile_id = resp.json()["id"]

    fake_backend = _make_fake_backend()

    with (
        patch("backend.backends.get_tts_backend_for_engine", return_value=fake_backend),
        patch("backend.backends.load_engine_model", new=AsyncMock(return_value=None)),
        patch("backend.backends.unload_all_loaded_models", return_value=[]),
    ):
        create_resp = client.post(
            "/benchmarks",
            json={
                "name": "cpu-smoke",
                "profile_id": profile_id,
                "text": "Benchmarking voice synthesis.",
                "language": "en",
                "seed": 42,
                "warmup": True,
                "unload_between_models": True,
                "models": [{"engine": "kokoro"}],
            },
        )
        assert create_resp.status_code == 200, create_resp.text
        run = create_resp.json()
        run_id = run["id"]
        assert len(run["generations"]) == 2  # 1 warmup + 1 timed

        # TestClient drains the background queue synchronously on lifespan/poll
        import time

        for _ in range(30):
            detail = client.get(f"/benchmarks/{run_id}").json()
            if detail["status"] in ("completed", "failed", "partial"):
                break
            time.sleep(0.05)

    assert detail["status"] == "completed"
    warmups = [g for g in detail["generations"] if g["is_warmup"]]
    measured = [g for g in detail["generations"] if not g["is_warmup"]]
    assert len(warmups) == 1
    assert len(measured) == 1
    gen = measured[0]
    assert gen["source"] == "benchmark"
    assert gen["sample_rate"] == 24000
    assert gen["device"] == "cpu"
    assert gen["model_load_seconds"] is not None
    assert gen["synthesis_seconds"] is not None
    assert gen["rtf"] is not None

    # List endpoint
    listed = client.get("/benchmarks").json()
    assert any(item["id"] == run_id for item in listed)

    # Export JSONL (excludes warmup)
    jsonl_resp = client.get(f"/benchmarks/{run_id}/export?format=jsonl")
    assert jsonl_resp.status_code == 200
    lines = [json.loads(line) for line in jsonl_resp.text.strip().splitlines()]
    assert len(lines) == 1
    assert lines[0]["engine"] == "kokoro"
    assert lines[0]["sample_rate"] == 24000

    # Export CSV & Markdown
    csv_resp = client.get(f"/benchmarks/{run_id}/export?format=csv")
    assert csv_resp.status_code == 200
    assert "synthesis_seconds" in csv_resp.text

    md_resp = client.get(f"/benchmarks/{run_id}/export?format=markdown")
    assert md_resp.status_code == 200
    assert "| kokoro |" in md_resp.text

    # Export ZIP dataset bundle
    zip_resp = client.get(f"/benchmarks/{run_id}/export?format=zip")
    assert zip_resp.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
        names = zf.namelist()
        assert "metadata.jsonl" in names
        assert "summary.csv" in names
        assert "summary.md" in names
        assert any(name.startswith("audio/kokoro_") and name.endswith(".wav") for name in names)

    # Delete run
    del_resp = client.delete(f"/benchmarks/{run_id}")
    assert del_resp.status_code == 200
    assert client.get(f"/benchmarks/{run_id}").status_code == 404
