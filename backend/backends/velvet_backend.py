"""
VelvetVoice backend implementation.

Wraps YatharthS/VelvetVoice (VelvetTTS) for fast CPU/CUDA zero-shot voice
cloning and preset character synthesis at 24 kHz.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import types
from typing import Callable, Optional, Tuple

import numpy as np

from .base import (
    combine_voice_prompts as _combine_voice_prompts,
    empty_device_cache,
    get_torch_device,
    is_model_cached,
    model_load_progress,
)

logger = logging.getLogger(__name__)

VELVET_HF_REPO = "YatharthS/VelvetVoice"
_BUNDLE_FILES = {
    "small": "tts_backbone/velvet_small.pt",
    "mini": "tts_backbone/velvet_mini.pt",
}

# Bundled character voices in VelvetVoice (voice_id, display_name, gender, lang_code)
VELVET_VOICES = [
    ("alba", "Alba", "female", "en"),
    ("anna", "Anna", "female", "en"),
    ("azelma", "Azelma", "female", "en"),
    ("bill_boerst", "Bill Boerst", "male", "en"),
    ("caro_davy", "Caro Davy", "female", "en"),
    ("charles", "Charles", "male", "en"),
    ("cosette", "Cosette", "female", "en"),
    ("daan", "Daan", "male", "en"),
    ("eponine", "Eponine", "female", "en"),
    ("estelle", "Estelle", "female", "en"),
    ("eve", "Eve", "female", "en"),
    ("fantine", "Fantine", "female", "en"),
    ("george", "George", "male", "en"),
    ("giovanni", "Giovanni", "male", "en"),
    ("jane", "Jane", "female", "en"),
    ("javert", "Javert", "male", "en"),
    ("jean", "Jean", "male", "en"),
    ("juergen", "Juergen", "male", "en"),
    ("lola", "Lola", "female", "en"),
    ("marius", "Marius", "male", "en"),
    ("mary", "Mary", "female", "en"),
    ("michael", "Michael", "male", "en"),
    ("paul", "Paul", "male", "en"),
    ("peter_yearsley", "Peter Yearsley", "male", "en"),
    ("rafael", "Rafael", "male", "en"),
    ("stuart_bell", "Stuart Bell", "male", "en"),
    ("vera", "Vera", "female", "en"),
]


def _ensure_llama_cpp_stub() -> None:
    """Provide a minimal llama_cpp stub when llama-cpp-python is absent.

    velvet_tts.__init__ eagerly imports velvet_tts.pipeline -> model_cpp,
    which calls llama_cpp.llama_log_callback at module import time even when
    only VelvetTTS (load_mode="tts") is used.
    """
    if "llama_cpp" in sys.modules:
        return
    try:
        import llama_cpp  # noqa: F401
    except ImportError:
        stub = types.ModuleType("llama_cpp")
        stub.llama_log_callback = lambda fn: fn  # type: ignore[attr-defined]
        sys.modules["llama_cpp"] = stub


class VelvetTTSBackend:
    """VelvetVoice backend supporting 'small' and 'mini' bundles on CPU/CUDA."""

    def __init__(self) -> None:
        self.model = None
        self.model_size = "small"
        self._device: Optional[str] = None
        self._active_voice: Optional[str] = None

    def _get_device(self) -> str:
        return get_torch_device(allow_mps=False, allow_xpu=False)

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = self._get_device()
        return self._device

    def is_loaded(self) -> bool:
        return self.model is not None

    def _get_model_path(self, model_size: str) -> str:
        return VELVET_HF_REPO

    def _is_model_cached(self, model_size: str = "small") -> bool:
        return is_model_cached(
            VELVET_HF_REPO,
            weight_extensions=(".pt", ".safetensors", ".bin"),
        )

    async def load_model(self, model_size: str = "small") -> None:
        """Load the VelvetVoice 'small' or 'mini' bundle."""
        target_size = model_size if model_size in _BUNDLE_FILES else "small"
        if self.model is not None and self.model_size == target_size:
            return
        if self.model is not None and self.model_size != target_size:
            self.unload_model()

        await asyncio.to_thread(self._load_model_sync, target_size)

    def _load_model_sync(self, model_size: str) -> None:
        from huggingface_hub import hf_hub_download

        _ensure_llama_cpp_stub()
        from velvet_tts import VelvetTTS

        self._device = None
        device = self.device
        is_cached = self._is_model_cached(model_size)
        progress_name = f"velvet-{model_size}"

        with model_load_progress(progress_name, is_cached):
            bundle_path = hf_hub_download(
                repo_id=VELVET_HF_REPO,
                filename=_BUNDLE_FILES[model_size],
            )
            logger.info("Loading VelvetVoice (%s) on %s...", model_size, device)
            cpu_threads = min(os.cpu_count() or 4, 8)
            self.model = VelvetTTS(
                bundle=bundle_path,
                device=device,
                codec="24k",
                flow_gain=1.1,
                cpu_threads=cpu_threads,
            )
            self.model_size = model_size
            self._active_voice = None

    def unload_model(self) -> None:
        """Unload model and free GPU/CPU memory."""
        device = self._device or "cpu"
        self.model = None
        self._active_voice = None
        empty_device_cache(device)

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> Tuple[dict, bool]:
        """Defer voice encoding to generate() via VelvetTTS.use_voice()."""
        return {"ref_audio": audio_path, "ref_text": reference_text}, False

    async def combine_voice_prompts(
        self,
        audio_paths: list[str],
        reference_texts: list[str],
    ) -> Tuple[np.ndarray, str]:
        """Concatenate multiple reference samples into a single audio array."""
        return _combine_voice_prompts(audio_paths, reference_texts)

    async def generate(
        self,
        text: str,
        voice_prompt: dict,
        language: str = "en",
        seed: Optional[int] = None,
        instruct: Optional[str] = None,
        on_first_audio_chunk: Optional[Callable[[], None]] = None,
    ) -> Tuple[np.ndarray, int]:
        """Generate speech at 24 kHz using VelvetVoice."""
        if self.model is None:
            await self.load_model(self.model_size)

        return await asyncio.to_thread(
            self._generate_sync,
            text,
            voice_prompt,
            seed,
            on_first_audio_chunk,
        )

    def _generate_sync(
        self,
        text: str,
        voice_prompt: dict,
        seed: Optional[int],
        on_first_audio_chunk: Optional[Callable[[], None]] = None,
    ) -> Tuple[np.ndarray, int]:
        voice_source = (voice_prompt or {}).get("ref_audio") or (voice_prompt or {}).get(
            "preset_voice_id"
        )
        if voice_source and voice_source != self._active_voice:
            self.model.use_voice(str(voice_source), truncate=True)
            self._active_voice = str(voice_source)

        effective_seed = seed if seed is not None else 101
        if on_first_audio_chunk is not None and hasattr(self.model, "stream"):
            chunks: list[np.ndarray] = []
            fired = False
            for chunk in self.model.stream(text, seed=effective_seed):
                if not fired:
                    fired = True
                    on_first_audio_chunk()
                chunks.append(
                    chunk.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
                )
            sr = int(getattr(self.model, "stream_sample_rate", 24000))
            if not chunks:
                return np.zeros(0, dtype=np.float32), sr
            return np.concatenate(chunks, axis=0).astype(np.float32, copy=False), sr

        result = self.model.generate([text], seed=effective_seed)
        audio = result.waveforms[0].detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
        return audio, int(result.sample_rate)
