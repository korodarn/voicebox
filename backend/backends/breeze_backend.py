"""
Breeze TTS 2 backend implementation.

Wraps the vendored Breeze TTS 2 runtime (BreezeBlue/breeze-tts-2) for
bilingual (en/zh) voice cloning, voice design, and voice direction.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .base import (
    combine_voice_prompts as _combine_voice_prompts,
    empty_device_cache,
    get_torch_device,
    is_model_cached,
    model_load_progress,
)

logger = logging.getLogger(__name__)

BREEZE_HF_REPO = "BreezeBlue/breeze-tts-2"
_FAST_CONFIG_PATH = (
    Path(__file__).resolve().parent.parent / "vendor" / "breeze_tts" / "configs" / "fast.json"
)


class BreezeTTSBackend:
    """Breeze TTS 2 backend supporting eager and CUDA-graph fast paths."""

    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.audio_tokenizer = None
        self.runtime = None
        self.model_size = "eager"
        self._device: Optional[str] = None

    def _get_device(self) -> str:
        return get_torch_device(allow_mps=False, allow_xpu=False)

    @property
    def device(self) -> str:
        if self._device is None:
            self._device = self._get_device()
        return self._device

    def is_loaded(self) -> bool:
        return self.model is not None and self.runtime is not None

    def _get_model_path(self, model_size: str) -> str:
        return BREEZE_HF_REPO

    def _is_model_cached(self, model_size: str = "eager") -> bool:
        return is_model_cached(
            BREEZE_HF_REPO,
            weight_extensions=(".safetensors", ".bin", ".pt"),
        )

    async def load_model(self, model_size: str = "eager") -> None:
        """Load Breeze TTS 2 in either 'eager' or 'fast' (CUDA graphs) mode."""
        target_size = model_size if model_size in ("eager", "fast") else "eager"
        if self.is_loaded() and self.model_size == target_size:
            return
        if self.is_loaded() and self.model_size != target_size:
            self.unload_model()

        await asyncio.to_thread(self._load_model_sync, target_size)

    def _load_model_sync(self, model_size: str) -> None:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        from ..utils.hf_progress import is_offline_mode
        from ..vendor.breeze_tts.breeze_infer.runtime import (
            load_runtime,
            update_generation_config_for_breeze,
        )
        from ..vendor.breeze_tts.models.breeze import BreezeForConditionalGeneration
        from ..vendor.breeze_tts.models.fast_streaming import (
            FastBreezeStreamingRuntime,
            FastStreamingConfig,
        )
        from ..vendor.breeze_tts.models.warmup_profile import load_warmup_profile

        self._device = None
        device = self.device
        is_cached = self._is_model_cached(model_size)
        progress_name = f"breeze-tts-2-{model_size}"

        with model_load_progress(progress_name, is_cached):
            ckpt_dir = Path(
                snapshot_download(
                    repo_id=BREEZE_HF_REPO,
                    local_files_only=is_offline_mode(),
                )
            )
            logger.info("Loading Breeze TTS 2 (%s) on %s from %s", model_size, device, ckpt_dir)

            if device.startswith("cuda"):
                tokenizer, model, audio_tokenizer = load_runtime(
                    ckpt_dir,
                    device=device,
                    attn_implementation="eager",
                )
            else:
                import torch
                from qwen_tts import Qwen3TTSTokenizer

                tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, fix_mistral_regex=False)
                model = BreezeForConditionalGeneration.from_pretrained(
                    ckpt_dir,
                    dtype=torch.float32,
                    attn_implementation="eager",
                )
                model.to(device).eval()
                audio_tokenizer = Qwen3TTSTokenizer.from_pretrained(
                    str(ckpt_dir / "audio_tokenizer"),
                    device_map=device,
                )

            update_generation_config_for_breeze(model)

            use_fast = model_size == "fast" and device.startswith("cuda")
            if model_size == "fast" and not device.startswith("cuda"):
                logger.warning("Breeze 'fast' CUDA-graph mode requested on %s; falling back to eager.", device)

            config = FastStreamingConfig(
                max_new_tokens=1500,
                max_seq_len=2048,
                fast_all=True if use_fast else None,
                repetition_penalty=1.1,
            )
            runtime = FastBreezeStreamingRuntime(
                model,
                audio_tokenizer,
                config,
                tokenizer=tokenizer,
            )

            if runtime.fast_enabled and _FAST_CONFIG_PATH.is_file():
                profile = load_warmup_profile(_FAST_CONFIG_PATH)
                profile = replace(profile, codec_chunk_frames=runtime.codec_chunk_frames)
                manifest = runtime.warmup_from_profile(profile)
                logger.info("Breeze fast warmup finished in %.2f ms", manifest["total_elapsed_ms"])

            self.tokenizer = tokenizer
            self.model = model
            self.audio_tokenizer = audio_tokenizer
            self.runtime = runtime
            self.model_size = model_size

    def unload_model(self) -> None:
        """Unload model and free GPU/CPU memory."""
        device = self._device or "cpu"
        self.runtime = None
        self.audio_tokenizer = None
        self.model = None
        self.tokenizer = None
        empty_device_cache(device)

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> Tuple[dict, bool]:
        """Defer encoding to generate() where prepare_inputs handles audio_tokenizer."""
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
    ) -> Tuple[np.ndarray, int]:
        """Generate speech using Breeze TTS 2 (Voice Clone / Design / Direction)."""
        if not self.is_loaded():
            await self.load_model(self.model_size)

        return await asyncio.to_thread(
            self._generate_sync,
            text,
            voice_prompt,
            seed,
            instruct,
        )

    def _generate_sync(
        self,
        text: str,
        voice_prompt: dict,
        seed: Optional[int],
        instruct: Optional[str],
    ) -> Tuple[np.ndarray, int]:
        from ..vendor.breeze_tts.breeze_infer.runtime import set_all_seeds
        from ..vendor.breeze_tts.breeze_infer.templates import (
            get_template,
            prepare_inputs,
            select_template_name,
        )

        request: dict = {
            "id": "voicebox",
            "text": text,
            "speaker": "S0",
        }
        instruction = instruct.strip() if instruct and instruct.strip() else None
        if instruction:
            request["instruction"] = instruction

        ref_audio = (voice_prompt or {}).get("ref_audio")
        ref_text = (voice_prompt or {}).get("ref_text")
        if ref_audio and ref_text:
            request["ref_audio_path"] = str(ref_audio)
            request["ref_text"] = str(ref_text).strip()

        template_name = select_template_name(request)
        cfg_scale = 4.0 if instruction else 1.0
        effective_seed = seed if seed is not None else 42
        set_all_seeds(effective_seed)

        inputs = prepare_inputs(
            self.tokenizer,
            self.audio_tokenizer,
            self.model,
            [request],
            get_template(template_name),
            guidance_scale=cfg_scale,
            guidance_scale_ref=None,
            guidance_scale_ins=None,
        )

        chunks = [
            np.asarray(chunk.audio, dtype=np.float32).reshape(-1)
            for chunk in self.runtime.iter_audio_chunks(
                inputs,
                request_id="voicebox",
                seed=effective_seed,
            )
        ]
        if not chunks:
            return np.zeros(0, dtype=np.float32), int(self.runtime.sample_rate)
        audio = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        return audio, int(self.runtime.sample_rate)
