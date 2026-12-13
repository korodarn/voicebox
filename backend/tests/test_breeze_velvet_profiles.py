"""Tests for Breeze TTS 2 and VelvetVoice profile creation, validation, and presets."""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend import config
from backend.backends.breeze_backend import BreezeTTSBackend
from backend.database import Base
from backend.models import VoiceProfileCreate
from backend.routes import profiles as profile_routes
from backend.services.profiles import (
    create_profile,
    create_voice_prompt_for_profile,
    validate_profile_engine,
)


@pytest.fixture
def test_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "get_profiles_dir", lambda: tmp_path / "profiles")
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


def test_cloned_profile_allows_breeze_and_velvet(test_db):
    profile = asyncio.run(
        create_profile(
            VoiceProfileCreate(name="Cloned", language="en", voice_type="cloned"),
            test_db,
        )
    )
    validate_profile_engine(profile, "breeze")
    validate_profile_engine(profile, "velvet")


def test_designed_profile_allows_breeze(test_db):
    profile = asyncio.run(
        create_profile(
            VoiceProfileCreate(
                name="Breeze Designed",
                language="en",
                voice_type="designed",
                design_prompt="Warm, calm narrator",
                default_engine="breeze",
            ),
            test_db,
        )
    )
    assert profile.default_engine == "breeze"
    validate_profile_engine(profile, "breeze")

    voice_prompt = asyncio.run(create_voice_prompt_for_profile(profile.id, test_db, engine="breeze"))
    assert voice_prompt == {"voice_type": "designed", "design_prompt": "Warm, calm narrator"}


def test_velvet_preset_profile_creation_and_validation(test_db):
    profile = asyncio.run(
        create_profile(
            VoiceProfileCreate(
                name="Velvet Alba",
                language="en",
                voice_type="preset",
                preset_engine="velvet",
                preset_voice_id="alba",
            ),
            test_db,
        )
    )
    assert profile.default_engine == "velvet"
    validate_profile_engine(profile, "velvet")

    with pytest.raises(ValueError, match="only supports engine 'velvet'"):
        validate_profile_engine(profile, "kokoro")

    with pytest.raises(ValueError, match="not valid for engine 'velvet'"):
        asyncio.run(
            create_profile(
                VoiceProfileCreate(
                    name="Velvet Invalid",
                    language="en",
                    voice_type="preset",
                    preset_engine="velvet",
                    preset_voice_id="nonexistent_character",
                ),
                test_db,
            )
        )


def test_list_velvet_preset_voices_endpoint():
    app = FastAPI()
    app.include_router(profile_routes.router)
    client = TestClient(app)

    resp = client.get("/profiles/presets/velvet")
    assert resp.status_code == 200
    data = resp.json()
    assert data["engine"] == "velvet"
    voice_ids = {v["voice_id"] for v in data["voices"]}
    assert {"alba", "anna", "azelma"}.issubset(voice_ids)


def test_breeze_backend_uses_design_prompt_and_instruct(monkeypatch):
    from backend.backends.breeze_backend import DESIGN_CFG_SCALE
    from backend.vendor.breeze_tts.breeze_infer import templates

    captured_requests = []
    captured_cfg = []

    def fake_prepare_inputs(tokenizer, audio_tokenizer, model, requests, template, **kwargs):
        captured_requests.extend(requests)
        captured_cfg.append(kwargs.get("guidance_scale"))
        return {"mock": True}

    monkeypatch.setattr(templates, "prepare_inputs", fake_prepare_inputs)

    backend = BreezeTTSBackend()
    backend.tokenizer = object()
    backend.audio_tokenizer = object()
    backend.model = object()
    backend.runtime = MagicMock()
    backend.runtime.sample_rate = 24000
    backend.runtime.iter_audio_chunks.return_value = [
        SimpleNamespace(audio=np.zeros(240, dtype=np.float32))
    ]

    audio, sr = backend._generate_sync(
        text="Hello world",
        voice_prompt={"voice_type": "designed", "design_prompt": "Crisp studio voice"},
        seed=42,
        instruct="speak slowly",
    )
    assert sr == 24000
    assert len(audio) == 240
    assert captured_requests[0]["instruction"] == (
        "close-mic studio recording, dry acoustics, Crisp studio voice, speak slowly"
    )
    assert captured_cfg[0] == DESIGN_CFG_SCALE


def test_breeze_cfg_scale_for_cloning_and_direction(monkeypatch, tmp_path):
    import soundfile as sf
    from backend.backends.breeze_backend import (
        CLONE_CFG_SCALE,
        DIRECTION_CFG_SCALE,
        preprocess_reference_audio,
    )
    from backend.vendor.breeze_tts.breeze_infer import templates

    monkeypatch.setattr(config, "get_cache_dir", lambda: tmp_path / "cache")

    # Create a synthetic reference WAV with speech burst + low-level room floor
    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(0)
    speech = 0.25 * np.sin(2 * np.pi * 220 * t) * ((t > 0.2) & (t < 0.7)).astype(np.float32)
    room_floor = 0.005 * rng.standard_normal(sr).astype(np.float32)
    raw = speech + room_floor
    ref_path = tmp_path / "ref.wav"
    sf.write(str(ref_path), raw, sr)

    cleaned_path = preprocess_reference_audio(str(ref_path))
    assert cleaned_path != str(ref_path)
    cleaned, cleaned_sr = sf.read(cleaned_path, dtype="float32")
    assert cleaned_sr == sr
    # Noise floor in quiet regions should be noticeably reduced relative to peak
    raw_peak = float(np.max(np.abs(raw)))
    raw_quiet_rms = float(np.sqrt(np.mean((raw[:2000] / raw_peak) ** 2)))
    cleaned_peak = float(np.max(np.abs(cleaned)))
    cleaned_quiet_rms = float(np.sqrt(np.mean((cleaned[:800] / cleaned_peak) ** 2)))
    assert cleaned_quiet_rms < raw_quiet_rms * 0.5

    captured_cfg = []
    captured_reqs = []

    def fake_prepare_inputs(tokenizer, audio_tokenizer, model, requests, template, **kwargs):
        captured_reqs.extend(requests)
        captured_cfg.append(kwargs.get("guidance_scale"))
        return {"mock": True}

    monkeypatch.setattr(templates, "prepare_inputs", fake_prepare_inputs)

    backend = BreezeTTSBackend()
    backend.tokenizer = object()
    backend.audio_tokenizer = object()
    backend.model = object()
    backend.runtime = MagicMock()
    backend.runtime.sample_rate = 24000
    backend.runtime.iter_audio_chunks.return_value = [
        SimpleNamespace(audio=np.zeros(240, dtype=np.float32))
    ]

    # Pure cloning -> cfg_scale=1.0 and cleaned reference audio path
    backend._generate_sync(
        text="Hello",
        voice_prompt={"ref_audio": str(ref_path), "ref_text": "Reference text"},
        seed=42,
        instruct=None,
    )
    assert captured_cfg[-1] == CLONE_CFG_SCALE
    assert captured_reqs[-1]["ref_audio_path"] == cleaned_path

    # Voice direction (cloning + instruct) -> cfg_scale=2.0 (not 4.0)
    backend._generate_sync(
        text="Hello",
        voice_prompt={"ref_audio": str(ref_path), "ref_text": "Reference text"},
        seed=42,
        instruct="warm and calm",
    )
    assert captured_cfg[-1] == DIRECTION_CFG_SCALE
