"""
Kyutai Pocket TTS backend implementation.

Wraps the ~100M-parameter Continuous Audio LM (kyutai/pocket-tts) for
ultra-fast CPU-native real-time speech synthesis at 24 kHz with optional
zero-shot voice cloning (~5s reference audio).

Note: `kyutai/pocket-tts` (voice-cloning weights) is gated on Hugging Face
(accept license + HF_TOKEN). When no token is present, Pocket TTS cleanly
loads the public `kyutai/pocket-tts-without-voice-cloning` weights with
built-in voices (e.g. "alba").
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np

from .. import config
from .base import (
    combine_voice_prompts as _combine_voice_prompts,
    empty_device_cache,
    is_model_cached,
    model_load_progress,
)

logger = logging.getLogger(__name__)

POCKET_HF_REPO = "kyutai/pocket-tts-without-voice-cloning"
POCKET_CLONE_HF_REPO = "kyutai/pocket-tts"
POCKET_SAMPLE_RATE = 24000
POCKET_DEFAULT_VOICE = "alba"


POCKET_DECODE_PRESETS: dict[int, dict] = {
    1: {"temp": 0.3, "sampler_decode_steps": 1, "noise_clamp": None, "label": "1 step (Fastest · RTF ~0.23)"},
    4: {"temp": 0.2, "sampler_decode_steps": 4, "noise_clamp": 3.0, "label": "4 steps (Balanced · RTF ~0.33, sim 0.70)"},
    8: {"temp": 0.15, "sampler_decode_steps": 8, "noise_clamp": 2.5, "label": "8 steps (Cleanest · RTF ~0.48)"},
}


class PocketTTSBackend:
    """TTSBackend wrapper around Kyutai Pocket TTS (~100M, CPU-realtime)."""

    def __init__(self):
        self._model = None
        self._voice_state_cache: dict[str, object] = {}
        self._device: str = "cpu"
        self.model_size: str = "cpu"
        self._current_model_size: Optional[str] = None
        self._has_voice_cloning: bool = False
        self.decode_steps: int = 4

    def get_decode_settings(self) -> dict:
        preset = POCKET_DECODE_PRESETS.get(self.decode_steps, POCKET_DECODE_PRESETS[4])
        return {
            "decode_steps": self.decode_steps,
            "temp": preset["temp"],
            "noise_clamp": preset["noise_clamp"],
        }

    def set_decode_steps(self, steps: int) -> dict:
        if steps not in POCKET_DECODE_PRESETS:
            raise ValueError(f"Unsupported decode_steps {steps!r}; choose one of {sorted(POCKET_DECODE_PRESETS)}")
        if steps != self.decode_steps:
            self.decode_steps = steps
            if self._model is not None:
                # Reload lightweight 100M CPU model with the new decode preset.
                # Keep voice_state_cache valid? Safer to clear so states match the model instance.
                self.unload_model()
        return self.get_decode_settings()

    @property
    def device(self) -> str:
        return self._device

    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_model_path(self, model_size: str = "cpu") -> str:
        return POCKET_HF_REPO

    def _is_model_cached(self, model_size: str = "cpu") -> bool:
        return is_model_cached(POCKET_CLONE_HF_REPO) or is_model_cached(POCKET_HF_REPO)

    async def load_model(self, model_size: str = "cpu") -> None:
        if self.is_loaded() and self._current_model_size == model_size:
            return
        await asyncio.to_thread(self._load_model_sync, model_size)

    def _load_model_sync(self, model_size: str = "cpu") -> None:
        from pocket_tts import TTSModel

        if self.is_loaded():
            self.unload_model()

        self._device = "cpu"
        model_name = "pocket-tts"
        cached = self._is_model_cached(model_size)

        with model_load_progress(model_name, cached):
            preset = POCKET_DECODE_PRESETS.get(self.decode_steps, POCKET_DECODE_PRESETS[4])
            logger.info(
                "Loading Kyutai Pocket TTS (~100M) on CPU (steps=%d, temp=%s, clamp=%s)...",
                preset["sampler_decode_steps"],
                preset["temp"],
                preset["noise_clamp"],
            )
            model = TTSModel.load_model(
                temp=preset["temp"],
                sampler_decode_steps=preset["sampler_decode_steps"],
                noise_clamp=preset["noise_clamp"],
            )
            self._has_voice_cloning = bool(getattr(model, "has_voice_cloning", False))
            if not self._has_voice_cloning:
                logger.info(
                    "Pocket TTS loaded without voice-cloning weights (public repo). "
                    "To enable zero-shot cloning, accept terms at https://huggingface.co/%s "
                    "and set HF_TOKEN (or run `hf auth login`).",
                    POCKET_CLONE_HF_REPO,
                )
            self._model = model

        self.model_size = model_size
        self._current_model_size = model_size
        logger.info(
            "Pocket TTS loaded on CPU (voice_cloning=%s, sample_rate=%d)",
            self._has_voice_cloning,
            getattr(self._model, "sample_rate", POCKET_SAMPLE_RATE),
        )

    def unload_model(self) -> None:
        self._model = None
        self._voice_state_cache.clear()
        self._current_model_size = None
        empty_device_cache(self._device)

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> Tuple[dict, bool]:
        return {"ref_audio": audio_path, "ref_text": reference_text}, False

    async def combine_voice_prompts(
        self,
        audio_paths: list[str],
        ref_texts: list[str],
    ) -> Tuple[np.ndarray, str]:
        return await _combine_voice_prompts(audio_paths, ref_texts, sample_rate=POCKET_SAMPLE_RATE)

    def _get_voice_state(self, ref_audio: Optional[str]):
        from pocket_tts import export_model_state

        if self._has_voice_cloning and ref_audio and Path(ref_audio).is_file():
            src = Path(ref_audio)
            stat = src.stat()
            cache_key = hashlib.sha256(
                f"{src.resolve()}:{stat.st_mtime_ns}:{stat.st_size}".encode("utf-8")
            ).hexdigest()[:16]
            if cache_key in self._voice_state_cache:
                return self._voice_state_cache[cache_key]

            cache_dir = config.get_cache_dir() / "pocket_tts_voices"
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached_st = cache_dir / f"{cache_key}.safetensors"
            if cached_st.is_file():
                state = self._model.get_state_for_audio_prompt(str(cached_st))
            else:
                state = self._model.get_state_for_audio_prompt(str(src), truncate=True)
                try:
                    export_model_state(state, str(cached_st))
                except Exception as exc:
                    logger.debug("Could not cache Pocket TTS voice state: %s", exc)
            self._voice_state_cache[cache_key] = state
            return state

        # Public fallback (or no ref audio): built-in voice "alba"
        if POCKET_DEFAULT_VOICE not in self._voice_state_cache:
            self._voice_state_cache[POCKET_DEFAULT_VOICE] = self._model.get_state_for_audio_prompt(
                POCKET_DEFAULT_VOICE
            )
        return self._voice_state_cache[POCKET_DEFAULT_VOICE]

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: Optional[int] = None,
        instruct: Optional[str] = None,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> Tuple[np.ndarray, int]:
        if not self.is_loaded():
            await self.load_model(self.model_size)
        return await asyncio.to_thread(self._generate_sync, text, voice_prompt, seed)

    def _generate_sync(
        self,
        text: str,
        voice_prompt: dict,
        seed: Optional[int],
    ) -> Tuple[np.ndarray, int]:
        import torch

        if seed is not None:
            torch.manual_seed(int(seed))

        ref_audio = voice_prompt.get("ref_audio")
        voice_state = self._get_voice_state(ref_audio)
        audio = self._model.generate_audio(voice_state, text)
        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().float().numpy()
        audio = np.asarray(audio, dtype=np.float32).squeeze()
        sr = int(getattr(self._model, "sample_rate", POCKET_SAMPLE_RATE))
        return audio, sr
