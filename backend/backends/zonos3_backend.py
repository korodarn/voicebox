"""
ZONOS3-Mini backend implementation.

Wraps the vendored plain-PyTorch ZONOS3-Mini reference runtime
(Zyphra/ZONOS3-Mini, Apache 2.0) for fast, low-VRAM zero-shot voice cloning
with mechanistic activation steering (65 emotion, mood, delivery, texture,
and accent controls) at 44.1 kHz.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import sys
from pathlib import Path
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

ZONOS3_HF_REPO = "Zyphra/ZONOS3-Mini"
ZONOS3_LM_URI = f"hf://{ZONOS3_HF_REPO}/lm/zonos3_mini"
ZONOS3_SAMPLE_RATE = 44100

_VENDOR_DIR = Path(__file__).resolve().parent.parent / "vendor"
_STEER_BUNDLE_PATH = _VENDOR_DIR / "zonos3_assets" / "steering" / "studio_bundle_mect60k_x10.json"

# Voicebox ISO 639-1 codes -> ZONOS3 server language codes
_LANG_MAP = {
    "en": "en_us",
    "fr": "fr_fr",
    "de": "de",
    "es": "es",
    "it": "it",
    "pt": "pt_br",
    "ja": "ja",
    "zh": "cmn",
    "ko": "ko",
    "ar": "ar",
    "da": "da",
    "nl": "nl",
    "fi": "fi",
    "el": "el",
    "he": "he",
    "hi": "hi",
    "ms": "ms",
    "no": "no",
    "pl": "pl",
    "ru": "ru",
    "sv": "sv",
    "tr": "tr",
}

# Friendly keyword -> (control_id, default_dose) mapping for the `instruct` field.
# Explicit "set.name=value" pairs (e.g. "emotions.angry=1.2, delivery.whisper=0.8")
# are also supported and take precedence.
_KEYWORD_CONTROLS: dict[str, tuple[str, float]] = {
    "angry": ("emotions.angry", 1.2),
    "angrily": ("emotions.angry", 1.2),
    "anger": ("emotions.angry", 1.2),
    "furious": ("emotions.angry", 1.6),
    "sad": ("emotions.sad", 1.2),
    "sadly": ("emotions.sad", 1.2),
    "sorrow": ("emotions.sad", 1.2),
    "happy": ("emotions.happy", 1.2),
    "happily": ("emotions.happy", 1.2),
    "cheerful": ("emotions.happy", 1.2),
    "joyful": ("emotions.happy", 1.3),
    "ecstatic": ("emotions.ecstatic", 1.3),
    "excited": ("emotions.ecstatic", 1.1),
    "excitedly": ("emotions.ecstatic", 1.1),
    "fearful": ("emotions.fearful", 1.2),
    "afraid": ("emotions.fearful", 1.2),
    "scared": ("emotions.scared", 1.2),
    "nervously": ("emotions.fearful", 1.1),
    "disgusted": ("emotions.disgusted", 1.2),
    "surprised": ("emotions.surprised", 1.2),
    "shocked": ("emotions.surprised", 1.4),
    "adoring": ("emotions.adoring", 1.2),
    "loving": ("emotions.adoring", 1.2),
    "confused": ("emotions.confused", 1.2),
    "content": ("emotions.content", 1.2),
    "calm": ("emotions.serene", 1.2),
    "calmly": ("emotions.serene", 1.2),
    "serene": ("emotions.serene", 1.2),
    "cute": ("emotions.cute", 1.2),
    "desirous": ("emotions.desirous", 1.2),
    "disappointed": ("emotions.disappointed", 1.2),
    "distressed": ("emotions.distressed", 1.2),
    "embarrassed": ("emotions.embarrassed", 1.2),
    "guilty": ("emotions.guilty", 1.2),
    "interested": ("emotions.interested", 1.2),
    "curious": ("emotions.interested", 1.2),
    "pained": ("emotions.pained", 1.2),
    "proud": ("emotions.proud", 1.2),
    "proudly": ("emotions.proud", 1.2),
    "realizing": ("emotions.realizing", 1.2),
    "relieved": ("emotions.relieved", 1.2),
    "whisper": ("delivery.whisper", 1.5),
    "whispering": ("delivery.whisper", 1.5),
    "whispers": ("delivery.whisper", 1.5),
    "loud": ("delivery.loud", 1.2),
    "loudly": ("delivery.loud", 1.2),
    "shouting": ("delivery.loud", 1.6),
    "fast": ("delivery.tempo", 1.2),
    "quickly": ("delivery.tempo", 1.2),
    "slow": ("delivery.tempo", -1.2),
    "slowly": ("delivery.tempo", -1.2),
    "conversational": ("delivery.conversational", 1.2),
    "expressive": ("expressive.expressive", 1.2),
    "deep": ("texture.deep", 1.2),
    "shrill": ("texture.shrill", 1.2),
    "husky": ("texture.husky", 1.2),
    "raspy": ("texture.raspy", 1.2),
    "soft": ("texture.soft", 1.2),
    "softly": ("texture.soft", 1.2),
    "authoritative": ("texture.authoritative", 1.2),
    "british": ("accents_en.british", 1.2),
    "american": ("accents_en.american", 1.2),
    "scottish": ("accents_en.scottish", 1.2),
    "irish": ("accents_en.irish", 1.2),
    "australian": ("accents_en.australian", 1.2),
    "indian": ("accents_en.indian", 1.2),
    "welsh": ("accents_en.welsh", 1.2),
}

_EXPLICIT_CONTROL_RE = re.compile(r"([a-z0-9_]+\.[a-z0-9_]+)\s*=\s*(-?\d+(?:\.\d+)?)")


def _ensure_vendor_and_dac_shim() -> None:
    """Make vendored zonos3 importable and register the lightweight DAC shim."""
    vendor_str = str(_VENDOR_DIR)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)
    from ..utils.dac_shim import install_dac_shim

    install_dac_shim()


def parse_instruct_to_controls(
    instruct: Optional[str],
    valid_controls: set[str],
) -> dict[str, float]:
    """Translate a natural-language `instruct` string into ZONOS3 steering controls.

    Supports both explicit ``set.name=dose`` pairs (e.g. ``emotions.angry=1.5``)
    and keyword matching (e.g. ``"speak angrily, whisper"``).
    """
    if not instruct or not instruct.strip():
        return {}

    controls: dict[str, float] = {}
    for match in _EXPLICIT_CONTROL_RE.finditer(instruct):
        cid, raw_val = match.group(1), match.group(2)
        if cid in valid_controls:
            try:
                controls[cid] = float(raw_val)
            except ValueError:
                pass

    lowered = instruct.lower()
    for word in re.findall(r"[a-z]+", lowered):
        mapping = _KEYWORD_CONTROLS.get(word)
        if mapping:
            cid, dose = mapping
            if cid in valid_controls and cid not in controls:
                controls[cid] = dose

    return controls


class Zonos3TTSBackend:
    """TTSBackend wrapper around Zyphra/ZONOS3-Mini (plain-PyTorch reference)."""

    def __init__(self):
        self._lm = None
        self._assets = None
        self._valid_controls: set[str] = set()
        self.device: Optional[str] = None
        self.model_size: str = "mini"
        self._current_model_size: Optional[str] = None

    def is_loaded(self) -> bool:
        return self._lm is not None and self._assets is not None

    def _get_model_path(self, model_size: str = "mini") -> str:
        return ZONOS3_HF_REPO

    def _is_model_cached(self, model_size: str = "mini") -> bool:
        if not is_model_cached(ZONOS3_HF_REPO):
            return False
        # Require the LM weights file itself (not just params.json) to consider it cached
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(
                repo_id=ZONOS3_HF_REPO,
                filename="lm/zonos3_mini/model.pth",
                repo_type="model",
            )
            return isinstance(cached, str)
        except Exception:
            return False

    async def load_model(self, model_size: str = "mini") -> None:
        if self.is_loaded() and self._current_model_size == model_size:
            return
        await asyncio.to_thread(self._load_model_sync, model_size)

    def _load_model_sync(self, model_size: str) -> None:
        import torch

        _ensure_vendor_and_dac_shim()
        from zonos3.reference.lm import Zonos3LM
        from zonos3.reference.synth import ReferenceAssets
        from zonos3.utils import release

        if self.is_loaded():
            self.unload_model()

        device_str = "cpu" if model_size == "mini-cpu" else get_torch_device()
        device = torch.device(device_str)
        # Use bfloat16 on CUDA for speed & low VRAM (~1.7-2 GB); float32 on CPU/MPS
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        self.device = device_str
        model_name = f"zonos3-{model_size}"
        cached = self._is_model_cached(model_size)

        with model_load_progress(model_name, cached):
            logger.info("Loading ZONOS3-Mini LM on %s (%s)...", device_str, dtype)
            lm = Zonos3LM.load(ZONOS3_LM_URI, device=device, dtype=dtype)

            steer_path = str(_STEER_BUNDLE_PATH) if _STEER_BUNDLE_PATH.is_file() else None
            assets = ReferenceAssets.load(steer_bundle=steer_path)
            assets.grow(lm)

            # Load release text rows (start/pause/phoneme tokens) if available
            try:
                from zonos3.models.text_extra import TextExtraRows

                lm.append_text_rows(TextExtraRows.load(release.RELEASE_TEXT_ROWS))
            except Exception as exc:
                logger.warning("ZONOS3-Mini text extra rows skipped: %s", exc)

        self._lm = lm
        self._assets = assets
        self._valid_controls = (
            set(assets.steer_bundle.directions.keys()) if assets.steer_bundle is not None else set()
        )
        self.model_size = model_size
        self._current_model_size = model_size
        logger.info(
            "ZONOS3-Mini loaded on %s with %d steering controls",
            device_str,
            len(self._valid_controls),
        )

    def unload_model(self) -> None:
        dev = self.device or "cpu"
        self._lm = None
        self._assets = None
        self._valid_controls = set()
        self._current_model_size = None
        empty_device_cache(dev)

    async def create_voice_prompt(
        self,
        audio_path: str,
        reference_text: str,
        use_cache: bool = True,
    ) -> Tuple[dict, bool]:
        # Deferred file path pattern: ZONOS3 encodes the reference clip during synthesis
        return {"ref_audio": audio_path, "ref_text": reference_text}, False

    async def combine_voice_prompts(
        self,
        audio_paths: list[str],
        ref_texts: list[str],
    ) -> Tuple[np.ndarray, str]:
        return await _combine_voice_prompts(audio_paths, ref_texts)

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
        return await asyncio.to_thread(
            self._generate_sync,
            text,
            voice_prompt,
            language,
            seed,
            instruct,
        )

    def _generate_sync(
        self,
        text: str,
        voice_prompt: dict,
        language: str,
        seed: Optional[int],
        instruct: Optional[str],
    ) -> Tuple[np.ndarray, int]:
        import torch

        _ensure_vendor_and_dac_shim()
        from zonos3.reference.synth import synthesize

        ref_audio = voice_prompt.get("ref_audio")
        if not ref_audio or not Path(ref_audio).is_file():
            raise ValueError(f"ZONOS3-Mini requires a valid reference audio file (got {ref_audio!r}).")

        audio_b64 = base64.b64encode(Path(ref_audio).read_bytes()).decode("ascii")
        zonos_lang = _LANG_MAP.get(language, "en_us")
        controls = parse_instruct_to_controls(instruct, self._valid_controls)

        request: dict = {
            "text": text,
            "language": zonos_lang,
            "stream": False,
            "speaker_audio_base64": audio_b64,
            "speaker_audio_name": Path(ref_audio).name,
        }
        if controls:
            request["controls"] = controls
            # Embedding mode supports hidden-space emotion/style steering cleanly
            request["speaker_mode"] = "embedding"
        if seed is not None:
            request["seed"] = int(seed)

        default_device = "cpu" if self.model_size == "mini-cpu" else get_torch_device()
        device = torch.device(self.device or default_device)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        if device.type == "cpu":
            # Force embedding mode on CPU so we use the 50 MB CPU MECT-B2 speaker
            # embedder instead of the CUDA-only dual-codec reference encoder (~7 GiB VRAM).
            request["speaker_mode"] = "embedding"

        result = synthesize(
            self._lm,
            request,
            assets=self._assets,
            device=device,
            dtype=dtype,
        )
        pcm = np.asarray(result.pcm, dtype=np.float32).squeeze()
        return pcm, ZONOS3_SAMPLE_RATE
