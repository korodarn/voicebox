"""
Unified TTS generation orchestration.

Replaces the three near-identical closures (_run_generation, _run_retry,
_run_regenerate) that lived in main.py with a single ``run_generation()``
function parameterized by *mode*.

Mode differences:
  - "generate"   : full pipeline -- save clean version, optionally apply
                    effects and create a processed version.
  - "retry"      : re-runs a failed generation with the same seed.
                    No effects, no version creation.
  - "regenerate" : re-runs with seed=None for variation.  Creates a new
                    version with an auto-incremented "take-N" label.
"""

from __future__ import annotations

import asyncio
import logging
import time
import traceback
from typing import Literal, Optional

from .. import config
from . import history, profiles
from ..database import get_db
from ..utils.tasks import get_task_manager


def release_generation_memory(tts_model) -> None:
    """Best-effort post-generation memory cleanup.

    Collects garbage and flushes the device allocator cache so the process heap
    does not grow across consecutive generations (#923). Never raises: a
    cleanup failure (e.g. a poisoned CUDA context) must not replace the
    generation's own result or error.
    """
    from ..backends.base import empty_device_cache

    try:
        empty_device_cache(getattr(tts_model, "device", "cpu"))
    except Exception as e:
        logging.getLogger(__name__).debug("post-generation cache cleanup failed: %s", e)


def _reset_peak_vram() -> None:
    """Reset CUDA peak memory stats if CUDA is available."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _get_peak_vram_mb() -> float | None:
    """Return peak CUDA memory allocated in MiB, or None if unavailable."""
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        pass
    return None


def is_gpu_out_of_memory(exc: BaseException) -> bool:
    """True for CUDA/XPU/MPS out-of-memory errors, without importing torch."""
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    message = str(exc).lower()
    return "out of memory" in message and ("cuda" in message or "gpu" in message or "mps" in message)


def describe_generation_error(exc: BaseException, engine: str, model_size: Optional[str]) -> str:
    """Error text stored on a failed generation; GPU OOM gets an actionable hint."""
    if not is_gpu_out_of_memory(exc):
        return str(exc)
    hint = "Your GPU ran out of memory while loading or running this model."
    if engine in ("qwen", "qwen_custom_voice") and model_size == "1.7B":
        hint += " Switch to the 0.6B model, which needs far less memory, or close other apps that use the GPU."
    else:
        hint += " Pick a smaller model, close other apps that use the GPU, or switch to CPU in Settings → GPU."
    return f"{hint} ({str(exc).splitlines()[0] if str(exc).strip() else type(exc).__name__})"


async def run_generation(
    *,
    generation_id: str,
    profile_id: str,
    text: str,
    language: str,
    engine: str,
    model_size: str,
    seed: Optional[int],
    normalize: bool = False,
    effects_chain: Optional[list] = None,
    instruct: Optional[str] = None,
    mode: Literal["generate", "retry", "regenerate"],
    max_chunk_chars: Optional[int] = None,
    crossfade_ms: Optional[int] = None,
    version_id: Optional[str] = None,
    unload_before: bool = False,
    unload_after: bool = False,
) -> None:
    """Execute TTS inference and persist the result.

    This is the single entry point for all background generation work.
    It is designed to be enqueued via ``services.task_queue.enqueue_generation``.
    """
    from ..backends import (
        engine_needs_trim,
        engine_retries_runaway,
        get_tts_backend_for_engine,
        load_engine_model,
    )
    from ..utils.audio import has_tts_runaway, normalize_audio, save_audio, trim_tts_output
    from ..utils.chunked_tts import generate_chunked_for_engine

    task_manager = get_task_manager()
    bg_db = next(get_db())
    tts_model = None
    started = time.monotonic()

    try:
        if unload_before:
            from ..backends import unload_all_loaded_models

            await asyncio.to_thread(unload_all_loaded_models)

        tts_model = get_tts_backend_for_engine(engine)
        _reset_peak_vram()

        if not tts_model.is_loaded():
            await history.update_generation_status(generation_id, "loading_model", bg_db)

        load_started = time.monotonic()
        await load_engine_model(engine, model_size)
        model_load_seconds = round(time.monotonic() - load_started, 4)

        voice_prompt = await profiles.create_voice_prompt_for_profile(
            profile_id,
            bg_db,
            use_cache=True,
            engine=engine,
        )

        await history.update_generation_status(generation_id, "generating", bg_db)
        trim_fn = trim_tts_output if engine_needs_trim(engine) else None
        runaway_detector = has_tts_runaway if engine_retries_runaway(engine) else None

        gen_kwargs: dict = dict(
            language=language,
            seed=seed if mode != "regenerate" else None,
            instruct=instruct,
            trim_fn=trim_fn,
            runaway_detector=runaway_detector,
        )
        if max_chunk_chars is not None:
            gen_kwargs["max_chunk_chars"] = max_chunk_chars
        if crossfade_ms is not None:
            gen_kwargs["crossfade_ms"] = crossfade_ms

        synth_started = time.monotonic()
        first_chunk_time: float | None = None

        def _on_first_audio_chunk() -> None:
            nonlocal first_chunk_time
            if first_chunk_time is None:
                first_chunk_time = time.monotonic()

        audio, sample_rate = await generate_chunked_for_engine(
            tts_model,
            text,
            voice_prompt,
            engine=engine,
            on_first_audio_chunk=_on_first_audio_chunk,
            **gen_kwargs,
        )
        synthesis_seconds = round(time.monotonic() - synth_started, 4)
        ttfa_seconds = (
            round(first_chunk_time - synth_started, 4)
            if first_chunk_time is not None
            else None
        )
        peak_vram_mb = _get_peak_vram_mb()
        device_str = str(getattr(tts_model, "device", "cpu"))

        # --- Normalize (generate and regenerate always; retry skips) -----
        if normalize or mode == "regenerate":
            audio = normalize_audio(audio)

        duration = len(audio) / sample_rate

        # --- Persist audio and update status -----------------------------
        if mode == "generate":
            final_path = _save_generate(
                generation_id=generation_id,
                audio=audio,
                sample_rate=sample_rate,
                effects_chain=effects_chain,
                save_audio=save_audio,
                db=bg_db,
            )
        elif mode == "retry":
            final_path = _save_retry(
                generation_id=generation_id,
                audio=audio,
                sample_rate=sample_rate,
                save_audio=save_audio,
            )
        elif mode == "regenerate":
            final_path = _save_regenerate(
                generation_id=generation_id,
                version_id=version_id,
                audio=audio,
                sample_rate=sample_rate,
                save_audio=save_audio,
                db=bg_db,
            )

        rtf = round(synthesis_seconds / duration, 4) if duration > 0 else None
        _record_generation_metrics(
            generation_id=generation_id,
            total_seconds=time.monotonic() - started,
            model_load_seconds=model_load_seconds,
            synthesis_seconds=synthesis_seconds,
            ttfa_seconds=ttfa_seconds,
            rtf=rtf,
            peak_vram_mb=peak_vram_mb,
            sample_rate=int(sample_rate),
            device=device_str,
            db=bg_db,
        )
        await history.update_generation_status(
            generation_id=generation_id,
            status="completed",
            db=bg_db,
            audio_path=final_path,
            duration=duration,
        )

    except asyncio.CancelledError:
        await history.update_generation_status(
            generation_id=generation_id,
            status="failed",
            db=bg_db,
            error="Generation cancelled",
        )
        _notify_speak_end(generation_id, status="cancelled")
    except Exception as e:
        traceback.print_exc()
        await history.update_generation_status(
            generation_id=generation_id,
            status="failed",
            db=bg_db,
            error=describe_generation_error(e, engine, model_size),
        )
        _notify_speak_end(generation_id, status="failed")
    else:
        _notify_speak_end(generation_id, status="completed")
    finally:
        task_manager.complete_generation(generation_id)
        bg_db.close()
        if unload_after and tts_model is not None:
            try:
                tts_model.unload_model()
            except Exception as e:
                logging.getLogger(__name__).debug("post-generation unload failed: %s", e)
        release_generation_memory(tts_model)


def _record_generation_metrics(
    *,
    generation_id: str,
    total_seconds: float,
    model_load_seconds: float | None,
    synthesis_seconds: float | None,
    ttfa_seconds: float | None = None,
    rtf: float | None,
    peak_vram_mb: float | None,
    sample_rate: int | None,
    device: str | None,
    db,
) -> None:
    """Store timing, RTF, and VRAM metrics. Failures are only logged."""
    from ..database import Generation as DBGeneration

    try:
        gen = db.query(DBGeneration).filter_by(id=generation_id).first()
        if gen is not None:
            gen.generation_seconds = round(total_seconds, 1)
            gen.model_load_seconds = model_load_seconds
            gen.synthesis_seconds = synthesis_seconds
            gen.ttfa_seconds = ttfa_seconds
            gen.rtf = rtf
            gen.peak_vram_mb = peak_vram_mb
            gen.sample_rate = sample_rate
            gen.device = device
            db.commit()
    except Exception:
        db.rollback()
        logging.getLogger(__name__).warning("Could not record generation metrics", exc_info=True)


def _notify_speak_end(generation_id: str, *, status: str) -> None:
    """Publish a speak-end event; the frontend ignores unknown ids."""
    try:
        from ..mcp_server import events as mcp_events

        mcp_events.publish(
            "speak-end",
            {"generation_id": generation_id, "status": status},
        )
    except Exception:
        # Never let event pub/sub break generation completion.
        pass


def _save_generate(
    *,
    generation_id: str,
    audio,
    sample_rate: int,
    effects_chain: Optional[list],
    save_audio,
    db,
) -> str:
    """Save clean version and optionally an effects-processed version.

    Returns the final audio path (processed if effects were applied,
    otherwise clean).
    """
    from . import versions as versions_mod

    clean_audio_path = config.get_generations_dir() / f"{generation_id}.wav"
    save_audio(audio, str(clean_audio_path), sample_rate)

    has_effects = effects_chain and any(e.get("enabled", True) for e in effects_chain)

    versions_mod.create_version(
        generation_id=generation_id,
        label="original",
        audio_path=config.to_storage_path(clean_audio_path),
        db=db,
        effects_chain=None,
        is_default=not has_effects,
    )

    final_audio_path = str(clean_audio_path)

    if has_effects:
        from ..utils.effects import apply_effects, validate_effects_chain

        assert effects_chain is not None

        error_msg = validate_effects_chain(effects_chain)
        if error_msg:
            import logging
            logging.getLogger(__name__).warning("invalid effects chain, skipping: %s", error_msg)
            versions_mod.set_default_version(
                versions_mod.list_versions(generation_id, db)[0].id, db
            )
        else:
            processed_audio = apply_effects(audio, sample_rate, effects_chain)
            processed_path = config.get_generations_dir() / f"{generation_id}_processed.wav"
            save_audio(processed_audio, str(processed_path), sample_rate)
            final_audio_path = str(processed_path)
            versions_mod.create_version(
                generation_id=generation_id,
                label="version-2",
                audio_path=config.to_storage_path(processed_path),
                db=db,
                effects_chain=effects_chain,
                is_default=True,
            )

    return config.to_storage_path(final_audio_path)


def _save_retry(
    *,
    generation_id: str,
    audio,
    sample_rate: int,
    save_audio,
) -> str:
    """Save retry output -- single file, no versions.

    Returns the audio path.
    """
    audio_path = config.get_generations_dir() / f"{generation_id}.wav"
    save_audio(audio, str(audio_path), sample_rate)
    return config.to_storage_path(audio_path)


async def generate_audio_sync(
    *,
    profile_id: str,
    text: str,
    language: str,
    engine: str,
    model_size: str,
    seed: Optional[int] = None,
    instruct: Optional[str] = None,
    normalize: bool = True,
    max_chunk_chars: Optional[int] = None,
    crossfade_ms: Optional[int] = None,
) -> bytes:
    """Run a TTS generation synchronously and return the resulting wav bytes.

    Unlike :func:`run_generation`, this path does not touch the
    ``generations`` table, enqueue work, or write anything to the
    generations directory. It's used by ``POST /profiles/{id}/speak``
    when the caller passes ``persist=false`` — they just want the audio
    back in the HTTP response without polluting their history.

    Loads the engine model on demand, runs ``generate_chunked``, optional
    normalize, then encodes in-memory via :func:`tts.audio_to_wav_bytes`
    (same helper ``/generate/stream`` uses).
    """
    from ..backends import (
        engine_needs_trim,
        engine_retries_runaway,
        get_tts_backend_for_engine,
        load_engine_model,
    )
    from ..utils.audio import has_tts_runaway, normalize_audio, trim_tts_output
    from ..utils.chunked_tts import generate_chunked_for_engine
    from . import tts

    bg_db = next(get_db())
    tts_model = None
    try:
        tts_model = get_tts_backend_for_engine(engine)
        await load_engine_model(engine, model_size)

        voice_prompt = await profiles.create_voice_prompt_for_profile(
            profile_id,
            bg_db,
            use_cache=True,
            engine=engine,
        )
    finally:
        bg_db.close()

    trim_fn = trim_tts_output if engine_needs_trim(engine) else None
    runaway_detector = has_tts_runaway if engine_retries_runaway(engine) else None

    gen_kwargs: dict = dict(
        language=language,
        seed=seed,
        instruct=instruct,
        trim_fn=trim_fn,
        runaway_detector=runaway_detector,
    )
    if max_chunk_chars is not None:
        gen_kwargs["max_chunk_chars"] = max_chunk_chars
    if crossfade_ms is not None:
        gen_kwargs["crossfade_ms"] = crossfade_ms

    try:
        audio, sample_rate = await generate_chunked_for_engine(
            tts_model,
            text,
            voice_prompt,
            engine=engine,
            **gen_kwargs,
        )

        if normalize:
            audio = normalize_audio(audio)

        return tts.audio_to_wav_bytes(audio, sample_rate)
    finally:
        release_generation_memory(tts_model)


def _save_regenerate(
    *,
    generation_id: str,
    version_id: Optional[str],
    audio,
    sample_rate: int,
    save_audio,
    db,
) -> str:
    """Save regeneration output as a new version with auto-label.

    Returns the audio path.
    """
    from . import versions as versions_mod

    import uuid as _uuid

    suffix = _uuid.uuid4().hex[:8]
    audio_path = config.get_generations_dir() / f"{generation_id}_{suffix}.wav"
    save_audio(audio, str(audio_path), sample_rate)

    # Count via DB query rather than list length to avoid TOCTOU race
    from ..database import GenerationVersion as DBGenerationVersion

    count = db.query(DBGenerationVersion).filter_by(generation_id=generation_id).count()
    label = f"take-{count + 1}"

    versions_mod.create_version(
        generation_id=generation_id,
        label=label,
        audio_path=config.to_storage_path(audio_path),
        db=db,
        effects_chain=None,
        is_default=True,
    )

    return config.to_storage_path(audio_path)
