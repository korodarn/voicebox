"""Post-matrix Whisper round-trip intelligibility evaluation for benchmarks."""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Sequence

from .. import config
from ..backends import load_stt_model
from ..database import BenchmarkRun as DBBenchmarkRun, Generation as DBGeneration, get_db
from . import transcribe

logger = logging.getLogger(__name__)

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def _normalize_for_eval(text: str) -> str:
    """Normalize text for WER/CER comparison (NFKC, lowercase, strip punctuation)."""
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    normalized = _PUNCT_RE.sub(" ", normalized)
    return _SPACE_RE.sub(" ", normalized).strip()


def _levenshtein(a: Sequence, b: Sequence) -> int:
    """Compute Levenshtein edit distance between two sequences in O(min(m, n)) space."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for item_a in a:
        curr = [prev[0] + 1]
        for j, item_b in enumerate(b):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def compute_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Compute normalized Word Error Rate (WER) and Character Error Rate (CER)."""
    ref_norm = _normalize_for_eval(reference)
    hyp_norm = _normalize_for_eval(hypothesis)

    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    if not ref_words:
        wer = 0.0 if not hyp_words else 1.0
    else:
        wer = round(_levenshtein(ref_words, hyp_words) / len(ref_words), 4)

    ref_chars = list(ref_norm.replace(" ", ""))
    hyp_chars = list(hyp_norm.replace(" ", ""))
    if not ref_chars:
        cer = 0.0 if not hyp_chars else 1.0
    else:
        cer = round(_levenshtein(ref_chars, hyp_chars) / len(ref_chars), 4)

    return wer, cer


async def evaluate_benchmark_run(run_id: str) -> None:
    """Run Whisper STT on all completed non-warmup outputs of a BenchmarkRun."""
    bg_db = next(get_db())
    whisper_model = None
    should_unload = False
    try:
        run = bg_db.query(DBBenchmarkRun).filter(DBBenchmarkRun.id == run_id).first()
        if not run:
            return
        should_unload = bool(run.unload_between_models)
        model_size = run.whisper_model or "turbo"

        gens = (
            bg_db.query(DBGeneration)
            .filter(
                DBGeneration.benchmark_run_id == run_id,
                DBGeneration.is_warmup == False,  # noqa: E712
                DBGeneration.status == "completed",
            )
            .order_by(DBGeneration.created_at.asc())
            .all()
        )
        if not gens:
            return

        whisper_model = transcribe.get_whisper_model()
        await load_stt_model(whisper_model, model_size)

        for gen in gens:
            if not gen.audio_path:
                continue
            resolved = config.resolve_storage_path(Path(gen.audio_path))
            if not resolved or not resolved.is_file():
                continue
            try:
                transcript = await whisper_model.transcribe(
                    str(resolved),
                    run.language,
                    model_size,
                )
                wer, cer = compute_wer_cer(run.text, transcript)
                gen.roundtrip_transcript = transcript
                gen.wer = wer
                gen.cer = cer
                gen.whisper_model = model_size
                bg_db.commit()
            except Exception:
                bg_db.rollback()
                logger.warning(
                    "Whisper round-trip evaluation failed for generation %s",
                    gen.id,
                    exc_info=True,
                )
    except Exception:
        logger.warning("Benchmark Whisper evaluation failed for run %s", run_id, exc_info=True)
    finally:
        if should_unload and whisper_model is not None:
            try:
                whisper_model.unload_model()
            except Exception as e:
                logger.debug("Post-benchmark Whisper unload failed: %s", e)
        bg_db.close()
