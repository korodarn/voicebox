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


def test_benchmark_mixed_profiles_and_auto_resolution(isolated_app):
    client, _tmp_path = isolated_app

    # Create a kokoro preset profile and a breeze designed profile
    kokoro_resp = client.post(
        "/profiles",
        json={
            "name": "mixed-kokoro",
            "voice_type": "preset",
            "language": "en",
            "preset_engine": "kokoro",
            "preset_voice_id": "af_heart",
        },
    )
    assert kokoro_resp.status_code == 200
    kokoro_id = kokoro_resp.json()["id"]

    breeze_resp = client.post(
        "/profiles",
        json={
            "name": "mixed-breeze",
            "voice_type": "designed",
            "language": "en",
            "design_prompt": "Warm studio voice",
            "default_engine": "breeze",
        },
    )
    assert breeze_resp.status_code == 200
    breeze_id = breeze_resp.json()["id"]

    # Missing compatible profile for qwen (no cloned profile created) returns clear 400
    err_resp = client.post(
        "/benchmarks",
        json={
            "text": "Test missing profile.",
            "language": "en",
            "models": [{"engine": "qwen", "model_size": "0.6B"}],
        },
    )
    assert err_resp.status_code == 400
    assert "requires a cloned voice profile" in err_resp.json()["detail"]

    fake_backend = _make_fake_backend()
    with (
        patch("backend.backends.get_tts_backend_for_engine", return_value=fake_backend),
        patch("backend.backends.load_engine_model", new=AsyncMock(return_value=None)),
        patch("backend.backends.unload_all_loaded_models", return_value=[]),
    ):
        # Omit top-level profile_id and let kokoro + breeze auto-resolve
        create_resp = client.post(
            "/benchmarks",
            json={
                "name": "mixed-auto",
                "text": "Mixing preset and designed profiles.",
                "language": "en",
                "models": [
                    {"engine": "kokoro"},
                    {"engine": "breeze", "model_size": "eager"},
                ],
            },
        )
        assert create_resp.status_code == 200, create_resp.text
        run = create_resp.json()
        gen_profiles = {g["engine"]: g["profile_id"] for g in run["generations"]}
        assert gen_profiles["kokoro"] == kokoro_id
        assert gen_profiles["breeze"] == breeze_id


def test_benchmark_whisper_roundtrip_and_wer_cer(isolated_app):
    from backend.services.benchmark_eval import compute_wer_cer

    wer, cer = compute_wer_cer("Hello, World!", "hello world")
    assert wer == 0.0
    assert cer == 0.0

    wer2, cer2 = compute_wer_cer("The quick brown fox", "The fast brown fox")
    assert wer2 == 0.25
    assert 0.0 < cer2 < 0.5

    client, _tmp_path = isolated_app
    kokoro_resp = client.post(
        "/profiles",
        json={
            "name": "eval-kokoro",
            "voice_type": "preset",
            "language": "en",
            "preset_engine": "kokoro",
            "preset_voice_id": "af_heart",
        },
    )
    profile_id = kokoro_resp.json()["id"]

    fake_tts = _make_fake_backend()
    fake_whisper = MagicMock()
    fake_whisper.model_size = "turbo"
    fake_whisper.is_loaded.return_value = True
    fake_whisper.load_model = AsyncMock(return_value=None)
    fake_whisper.unload_model = MagicMock(return_value=None)
    fake_whisper.transcribe = AsyncMock(return_value="Benchmarking voice synthesis.")

    with (
        patch("backend.backends.get_tts_backend_for_engine", return_value=fake_tts),
        patch("backend.backends.load_engine_model", new=AsyncMock(return_value=None)),
        patch("backend.backends.unload_all_loaded_models", return_value=[]),
        patch("backend.services.transcribe.get_whisper_model", return_value=fake_whisper),
        patch("backend.services.benchmark_eval.load_stt_model", new=AsyncMock(return_value=None)),
    ):
        create_resp = client.post(
            "/benchmarks",
            json={
                "name": "whisper-eval",
                "profile_id": profile_id,
                "text": "Benchmarking voice synthesis.",
                "language": "en",
                "warmup": False,
                "unload_between_models": True,
                "verify_with_whisper": True,
                "whisper_model": "turbo",
                "models": [{"engine": "kokoro"}],
            },
        )
        assert create_resp.status_code == 200, create_resp.text
        run_id = create_resp.json()["id"]

        import time

        detail = None
        for _ in range(40):
            detail = client.get(f"/benchmarks/{run_id}").json()
            gens = detail["generations"]
            if detail["status"] == "completed" and gens and gens[0].get("roundtrip_transcript") is not None:
                break
            time.sleep(0.05)

    assert detail is not None
    gen = detail["generations"][0]
    assert gen["roundtrip_transcript"] == "Benchmarking voice synthesis."
    assert gen["wer"] == 0.0
    assert gen["cer"] == 0.0
    assert gen["whisper_model"] == "turbo"
    fake_whisper.unload_model.assert_called_once()

    jsonl_resp = client.get(f"/benchmarks/{run_id}/export?format=jsonl")
    row = json.loads(jsonl_resp.text.strip())
    assert row["wer"] == 0.0
    assert row["roundtrip_transcript"] == "Benchmarking voice synthesis."


def test_ttfa_callback_in_breeze_and_velvet(monkeypatch):
    from types import SimpleNamespace
    from backend.backends.breeze_backend import BreezeTTSBackend
    from backend.backends.velvet_backend import VelvetTTSBackend
    from backend.vendor.breeze_tts.breeze_infer import templates

    monkeypatch.setattr(templates, "prepare_inputs", lambda *a, **kw: {"mock": True})

    breeze = BreezeTTSBackend()
    breeze.tokenizer = object()
    breeze.audio_tokenizer = object()
    breeze.model = object()
    breeze.runtime = MagicMock()
    breeze.runtime.sample_rate = 24000
    breeze.runtime.iter_audio_chunks.return_value = [
        SimpleNamespace(audio=np.zeros(120, dtype=np.float32)),
        SimpleNamespace(audio=np.zeros(120, dtype=np.float32)),
    ]

    breeze_calls = []
    audio, sr = breeze._generate_sync(
        text="Hi",
        voice_prompt={},
        seed=42,
        instruct=None,
        on_first_audio_chunk=lambda: breeze_calls.append(1),
    )
    assert len(breeze_calls) == 1
    assert len(audio) == 240 and sr == 24000

    import torch

    velvet = VelvetTTSBackend()
    velvet.model = MagicMock()
    velvet.model.stream_sample_rate = 24000
    velvet.model.stream.return_value = iter([torch.zeros(100), torch.zeros(100)])

    velvet_calls = []
    audio_v, sr_v = velvet._generate_sync(
        text="Hi",
        voice_prompt={"preset_voice_id": "alba"},
        seed=42,
        on_first_audio_chunk=lambda: velvet_calls.append(1),
    )
    assert len(velvet_calls) == 1
    assert len(audio_v) == 200 and sr_v == 24000
