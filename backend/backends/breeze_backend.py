"""
Breeze TTS 2 backend implementation.

Wraps the vendored Breeze TTS 2 runtime (BreezeBlue/breeze-tts-2) for
bilingual (en/zh) voice cloning, voice design, and voice direction.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy import signal

from .. import config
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

# Guidance defaults tuned for dry acoustics:
# - Pure cloning uses 1.0 (no CFG amplification of reference acoustic floor).
# - Voice direction (ref_edit_tata) uses 2.0 instead of 4.0 to avoid amplifying room reverb.
# - Voice design (tts_instruction) uses 3.0 with a dry-acoustics hint unless overridden.
CLONE_CFG_SCALE = 1.0
DIRECTION_CFG_SCALE = 2.0
DESIGN_CFG_SCALE = 3.0
_DRY_ACOUSTICS_HINT = "close-mic studio recording, dry acoustics"
_ACOUSTIC_KEYWORDS = (
    "reverb",
    "echo",
    "hall",
    "auditorium",
    "cavern",
    "church",
    "cathedral",
    "room",
    "telephone",
    "radio",
    "megaphone",
    "intercom",
    "underwater",
    "stadium",
    "dry acoustics",
    "close-mic",
    "studio recording",
)
_REF_PREPROCESS_VERSION = "v1"


def _clean_reference_waveform(wav: np.ndarray, sr: int) -> np.ndarray:
    """Lightly dereverb/denoise a reference clip so Breeze doesn't copy room acoustics.

    Preserves speech timbre and consonants while removing low-frequency rumble
    and attenuating room/reverb tails in inter-word pauses down to ~-74 dB.
    """
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if len(x) < 256 or sr <= 0:
        return x

    # 1. Remove DC offset and sub-80 Hz rumble/HVAC with zero-phase Butterworth HPF
    x = x - float(np.mean(x))
    nyquist = 0.5 * sr
    if 80.0 < nyquist:
        sos = signal.butter(4, 80.0 / nyquist, btype="highpass", output="sos")
        x = signal.sosfiltfilt(sos, x).astype(np.float32)

    # 2. Gentle Wiener spectral-floor reduction for stationary room tail / noise floor
    nperseg = min(512, len(x))
    noverlap = (nperseg * 3) // 4
    _, _, stft_mat = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap)
    power = np.abs(stft_mat) ** 2
    noise_pow = np.percentile(power, 15, axis=1, keepdims=True)
    gain = np.maximum(1.0 - 1.5 * noise_pow / (power + 1e-12), 0.12)
    smooth_kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)[None, :]
    gain = signal.convolve2d(gain, smooth_kernel, mode="same", boundary="symm")
    _, x_clean = signal.istft(stft_mat * gain, fs=sr, nperseg=nperseg, noverlap=noverlap)
    x = x_clean[: len(x)].astype(np.float32)

    # 3. Smooth downward expander (attenuate reverb tails in pauses, capped at -24 dB)
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-7:
        return x
    x_norm = x / peak
    win = max(1, int(sr * 0.015))
    env = np.sqrt(np.convolve(x_norm**2, np.ones(win, dtype=np.float32) / win, mode="same") + 1e-12)
    env_db = 20.0 * np.log10(env + 1e-9)
    thresh_db = -36.0
    ratio = 2.5
    over = np.minimum(0.0, env_db - thresh_db)
    atten_db = np.maximum(over * (ratio - 1.0), -24.0)
    env_gain = np.power(10.0, atten_db / 20.0).astype(np.float32)
    sm_win = max(1, int(sr * 0.020))
    env_gain = np.convolve(env_gain, np.ones(sm_win, dtype=np.float32) / sm_win, mode="same").astype(
        np.float32
    )
    x = x_norm * env_gain

    # 4. Trim leading/trailing silence (keep 50 ms pad)
    active = np.where(env_db > -45.0)[0]
    if len(active) > 0:
        pad = int(sr * 0.05)
        start = max(0, int(active[0]) - pad)
        end = min(len(x), int(active[-1]) + pad)
        if end - start >= int(sr * 0.25):
            x = x[start:end]

    # 5. Peak-normalize to -1 dB so the audio tokenizer receives full dynamic range
    final_peak = float(np.max(np.abs(x)))
    if final_peak > 1e-7:
        x = (x / final_peak * 0.89).astype(np.float32)
    return x


def preprocess_reference_audio(audio_path: str) -> str:
    """Return path to a cached, lightly cleaned copy of *audio_path* for Breeze cloning."""
    src = Path(audio_path)
    if not src.is_file():
        return audio_path
    try:
        stat = src.stat()
        key = f"{_REF_PREPROCESS_VERSION}:{src.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        cache_dir = config.get_cache_dir() / "breeze_ref_clean"
        cache_dir.mkdir(parents=True, exist_ok=True)
        out_path = cache_dir / f"{digest}.wav"
        if out_path.is_file():
            return str(out_path)
        wav, sr = sf.read(str(src), always_2d=True, dtype="float32")
        cleaned = _clean_reference_waveform(wav, int(sr))
        sf.write(str(out_path), cleaned, int(sr), subtype="PCM_16")
        return str(out_path)
    except Exception:
        logger.debug("Breeze reference audio preprocessing skipped for %s", audio_path, exc_info=True)
        return audio_path


def _with_dry_acoustics_hint(instruction: str) -> str:
    """Prepend dry studio acoustics guidance unless the user asked for an acoustic space."""
    lowered = instruction.lower()
    if any(kw in lowered for kw in _ACOUSTIC_KEYWORDS):
        return instruction
    return f"{_DRY_ACOUSTICS_HINT}, {instruction}"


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
            ckpt_dir = Path(snapshot_download(repo_id=BREEZE_HF_REPO))
            logger.info("Loading Breeze TTS 2 (%s) on %s from %s", model_size, device, ckpt_dir)

            if device.startswith("cuda"):
                cuda_device = "cuda:0" if device == "cuda" else device
                tokenizer, model, audio_tokenizer = load_runtime(
                    ckpt_dir,
                    device=cuda_device,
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
        on_first_audio_chunk: Optional[Callable[[], None]] = None,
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
            on_first_audio_chunk,
        )

    def _generate_sync(
        self,
        text: str,
        voice_prompt: dict,
        seed: Optional[int],
        instruct: Optional[str],
        on_first_audio_chunk: Optional[Callable[[], None]] = None,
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
        design_prompt = (voice_prompt or {}).get("design_prompt")
        design_part = design_prompt.strip() if isinstance(design_prompt, str) and design_prompt.strip() else None
        instruct_part = instruct.strip() if instruct and instruct.strip() else None
        if design_part and instruct_part:
            instruction = f"{design_part}, {instruct_part}"
        else:
            instruction = design_part or instruct_part
        ref_audio = (voice_prompt or {}).get("ref_audio")
        ref_text = (voice_prompt or {}).get("ref_text")
        has_reference = bool(ref_audio and ref_text)
        if has_reference:
            request["ref_audio_path"] = preprocess_reference_audio(str(ref_audio))
            request["ref_text"] = str(ref_text).strip()

        if instruction:
            if not has_reference:
                instruction = _with_dry_acoustics_hint(instruction)
            request["instruction"] = instruction

        template_name = select_template_name(request)
        if not instruction:
            cfg_scale = CLONE_CFG_SCALE
        elif has_reference:
            cfg_scale = DIRECTION_CFG_SCALE
        else:
            cfg_scale = DESIGN_CFG_SCALE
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

        chunks: list[np.ndarray] = []
        fired = False
        for chunk in self.runtime.iter_audio_chunks(
            inputs,
            request_id="voicebox",
            seed=effective_seed,
        ):
            if not fired:
                fired = True
                if on_first_audio_chunk is not None:
                    on_first_audio_chunk()
            chunks.append(np.asarray(chunk.audio, dtype=np.float32).reshape(-1))
        if not chunks:
            return np.zeros(0, dtype=np.float32), int(self.runtime.sample_rate)
        audio = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        return audio, int(self.runtime.sample_rate)
