"""
GPT-SoVITS backend implementation (HTTP adapter for api_v2.py).

Talks to a local GPT-SoVITS `api_v2.py` server (default: http://127.0.0.1:9880,
override with GPT_SOVITS_URL env var). Keeping GPT-SoVITS out-of-process avoids
its heavy dependency conflicts (numpy, transformers, numba, gradio, etc.) and
works seamlessly with v2, v2Pro, v3, v4, and custom LoRA checkpoints.

Emotion / style switching:
  Pass a WAV file path in `instruct` (or a mood name matching a clip in
  samples/Francis_emotions/francis_<mood>.wav) to swap the reference clip for
  that utterance while keeping the same target text.
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
from pathlib import Path
from typing import Callable, Optional, Tuple

import httpx
import numpy as np
import soundfile as sf

from .base import combine_voice_prompts as _combine_voice_prompts

logger = logging.getLogger(__name__)

DEFAULT_GPT_SOVITS_URL = "http://127.0.0.1:9880"
GPT_SOVITS_TIMEOUT_SECONDS = 120.0

# Voicebox ISO 639-1 -> GPT-SoVITS api_v2 language codes
_LANG_MAP = {
    "en": "en",
    "zh": "zh",
    "ja": "ja",
    "ko": "ko",
}

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_EMOTION_DIR = _REPO_ROOT / "samples" / "Francis_emotions"


def get_gpt_sovits_url() -> str:
    return os.environ.get("GPT_SOVITS_URL", DEFAULT_GPT_SOVITS_URL).rstrip("/")


def resolve_emotion_ref(
    instruct: Optional[str],
    default_ref_audio: str,
    default_ref_text: str,
) -> tuple[str, str]:
    """Resolve optional `instruct` into a (ref_audio_path, prompt_text) pair.

    Accepts:
      - An explicit path to an existing audio file (swaps ref clip; omits prompt_text
        since the emotion clip's transcript is unknown)
      - A short mood keyword matching samples/Francis_emotions/francis_<mood>.wav
      - Empty/None -> returns the profile's default reference clip & transcript
    """
    if not instruct or not instruct.strip():
        return default_ref_audio, default_ref_text

    raw = instruct.strip()
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return str(candidate.resolve()), ""

    slug = raw.lower().replace(" ", "_")
    mood_path = _DEFAULT_EMOTION_DIR / f"francis_{slug}.wav"
    if mood_path.is_file():
        return str(mood_path.resolve()), ""

    return default_ref_audio, default_ref_text


class GPTSoVITSBackend:
    """TTSBackend adapter for an external GPT-SoVITS api_v2.py server."""

    def __init__(self):
        self._url: str = get_gpt_sovits_url()
        self._connected: bool = False
        self.model_size: str = "api"
        self._current_model_size: Optional[str] = None
        self.device: str = "remote"

    def is_loaded(self) -> bool:
        return self._connected

    def _get_model_path(self, model_size: str = "api") -> str:
        return self._url

    def _is_model_cached(self, model_size: str = "api") -> bool:
        # External server — always treated as "ready" in Voicebox's HF cache checks.
        return True

    async def load_model(self, model_size: str = "api") -> None:
        self._url = get_gpt_sovits_url()
        # Probe reachability without crashing if the user hasn't started api_v2.py yet.
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                await client.get(f"{self._url}/")
            self._connected = True
            self._current_model_size = model_size
            logger.info("Connected to GPT-SoVITS server at %s", self._url)
        except Exception as exc:
            self._connected = False
            logger.warning("GPT-SoVITS server not reachable at %s (%s)", self._url, exc)
            raise RuntimeError(
                f"GPT-SoVITS server is not reachable at {self._url}. "
                "Start it with: python api_v2.py -a 127.0.0.1 -p 9880 "
                "-c GPT_SoVITS/configs/tts_infer.yaml (or set GPT_SOVITS_URL)."
            ) from exc

    def unload_model(self) -> None:
        self._connected = False
        self._current_model_size = None

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> Tuple[dict, bool]:
        return {"ref_audio": str(Path(audio_path).resolve()), "ref_text": reference_text}, False

    async def combine_voice_prompts(
        self,
        audio_paths: list[str],
        ref_texts: list[str],
    ) -> Tuple[np.ndarray, str]:
        return await _combine_voice_prompts(audio_paths, ref_texts, sample_rate=32000)

    def build_payload(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: Optional[int] = None,
        instruct: Optional[str] = None,
    ) -> dict:
        default_ref = voice_prompt.get("ref_audio") or ""
        default_text = voice_prompt.get("ref_text") or ""
        ref_audio, prompt_text = resolve_emotion_ref(instruct, default_ref, default_text)
        lang = _LANG_MAP.get(language, "en")

        payload: dict = {
            "text": text,
            "text_lang": lang,
            "ref_audio_path": ref_audio,
            "prompt_text": prompt_text,
            "prompt_lang": lang,
            "text_split_method": "cut5",
            "batch_size": 1,
            "speed_factor": 1.0,
            "media_type": "wav",
            "streaming_mode": False,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        return payload

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: Optional[int] = None,
        instruct: Optional[str] = None,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> Tuple[np.ndarray, int]:
        self._url = get_gpt_sovits_url()
        ref_audio = voice_prompt.get("ref_audio")
        if not ref_audio or not Path(ref_audio).is_file():
            raise ValueError(f"GPT-SoVITS requires a valid reference audio file (got {ref_audio!r}).")

        payload = self.build_payload(text, voice_prompt, language=language, seed=seed, instruct=instruct)

        try:
            async with httpx.AsyncClient(timeout=GPT_SOVITS_TIMEOUT_SECONDS) as client:
                resp = await client.post(f"{self._url}/tts", json=payload)
        except httpx.ConnectError as exc:
            self._connected = False
            raise RuntimeError(
                f"Cannot connect to GPT-SoVITS server at {self._url}. "
                "Start it with: python api_v2.py -a 127.0.0.1 -p 9880 "
                "-c GPT_SoVITS/configs/tts_infer.yaml (or set GPT_SOVITS_URL)."
            ) from exc

        if resp.status_code != 200:
            raise RuntimeError(
                f"GPT-SoVITS /tts failed ({resp.status_code}): {resp.text[:400]}"
            )

        self._connected = True
        audio, sr = await asyncio.to_thread(
            lambda: sf.read(io.BytesIO(resp.content), dtype="float32", always_2d=False)
        )
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio.squeeze(), int(sr)
