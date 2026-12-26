"""Multi-engine benchmark matrix and dataset export endpoints."""

from __future__ import annotations

import csv
import io
import json
import uuid
import zipfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response, StreamingResponse
from sqlalchemy.orm import Session

from .. import config, models
from ..backends import engine_has_model_sizes, get_tts_model_configs
from ..database import (
    BenchmarkRun as DBBenchmarkRun,
    Generation as DBGeneration,
    VoiceProfile as DBVoiceProfile,
    get_db,
)
from ..services import history, profiles
from ..services.benchmark_eval import evaluate_benchmark_run
from ..services.generation import run_generation
from ..services.task_queue import enqueue_generation
from ..utils.tasks import get_task_manager

router = APIRouter()


def _compute_run_status(generations: list[DBGeneration]) -> str:
    """Derive aggregate benchmark status from its child generations."""
    if not generations:
        return "queued"
    statuses = [g.status or "completed" for g in generations]
    if any(s in ("loading_model", "generating", "queued") for s in statuses):
        return "running"
    if all(s == "completed" for s in statuses):
        return "completed"
    if all(s == "failed" for s in statuses):
        return "failed"
    if any(s == "completed" for s in statuses):
        return "partial"
    return "queued"


def _serialize_run(run: DBBenchmarkRun, db: Session) -> models.BenchmarkRunResponse:
    """Build BenchmarkRunResponse with ordered child generations."""
    gens = (
        db.query(DBGeneration)
        .filter(DBGeneration.benchmark_run_id == run.id)
        .order_by(DBGeneration.created_at.asc())
        .all()
    )
    target_models = [models.BenchmarkModelTarget(**item) for item in json.loads(run.models_json)]
    return models.BenchmarkRunResponse(
        id=run.id,
        name=run.name,
        profile_id=run.profile_id,
        text=run.text,
        language=run.language,
        seed=run.seed,
        instruct=run.instruct,
        normalize=bool(run.normalize),
        warmup=bool(run.warmup),
        unload_between_models=bool(run.unload_between_models),
        verify_with_whisper=bool(getattr(run, "verify_with_whisper", False)),
        whisper_model=getattr(run, "whisper_model", None) or "turbo",
        status=_compute_run_status(gens),
        models=target_models,
        generations=[models.GenerationResponse.model_validate(g) for g in gens],
        created_at=run.created_at,
    )


def _is_profile_compatible(profile, engine: str) -> bool:
    """Return True if *profile* can be used with *engine*."""
    try:
        profiles.validate_profile_engine(profile, engine)
        return True
    except ValueError:
        return False


def _missing_profile_detail(engine: str) -> str:
    """Return a clear, actionable error when no compatible profile exists for *engine*."""
    if engine in ("kokoro", "qwen_custom_voice"):
        return (
            f"Engine '{engine}' requires a '{engine}' preset voice profile, "
            "but none was found. Create one in Voice Profiles first."
        )
    if engine == "qwen_voice_design":
        return (
            "Engine 'qwen_voice_design' requires a designed voice profile, "
            "but none was found. Create one in Voice Profiles first."
        )
    if engine == "breeze":
        return (
            "Engine 'breeze' requires a cloned or designed voice profile, "
            "but none was found. Create one in Voice Profiles first."
        )
    if engine == "velvet":
        return (
            "Engine 'velvet' requires a cloned or 'velvet' preset voice profile, "
            "but none was found. Create one in Voice Profiles first."
        )
    return (
        f"Engine '{engine}' requires a cloned voice profile, "
        "but none was found. Create one in Voice Profiles first."
    )


async def _resolve_profile_for_target(
    target: models.BenchmarkModelTarget,
    default_profile,
    all_profiles: list[DBVoiceProfile],
    db: Session,
):
    """Resolve the voice profile to use for a single benchmark target."""
    if target.profile_id:
        explicit = await profiles.get_profile(target.profile_id, db)
        if not explicit:
            raise HTTPException(
                status_code=404,
                detail=f"Profile '{target.profile_id}' for engine '{target.engine}' not found",
            )
        try:
            profiles.validate_profile_engine(explicit, target.engine)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return explicit

    if default_profile is not None and _is_profile_compatible(default_profile, target.engine):
        return default_profile

    for candidate in all_profiles:
        if _is_profile_compatible(candidate, target.engine):
            return candidate

    raise HTTPException(status_code=400, detail=_missing_profile_detail(target.engine))


@router.post(
    "/benchmarks",
    response_model=models.BenchmarkRunResponse,
    operation_id="create_benchmark_benchmarks_post",
)
async def create_benchmark(
    data: models.BenchmarkCreateRequest,
    db: Session = Depends(get_db),
):
    """Create a benchmark run and enqueue sequential generations for each model."""
    default_profile = None
    if data.profile_id:
        default_profile = await profiles.get_profile(data.profile_id, db)
        if not default_profile:
            raise HTTPException(status_code=404, detail="Profile not found")

    all_profiles = db.query(DBVoiceProfile).order_by(DBVoiceProfile.created_at.asc()).all()

    normalized_targets: list[dict[str, str | None]] = []
    for target in data.models:
        resolved_profile = await _resolve_profile_for_target(
            target, default_profile, all_profiles, db
        )
        if engine_has_model_sizes(target.engine):
            valid_sizes = [c.model_size for c in get_tts_model_configs() if c.engine == target.engine]
            model_size = target.model_size if target.model_size in valid_sizes else valid_sizes[0]
        else:
            model_size = None
        normalized_targets.append(
            {
                "engine": target.engine,
                "model_size": model_size,
                "profile_id": resolved_profile.id,
                "instruct": target.instruct if target.instruct is not None else data.instruct,
            }
        )

    run_id = str(uuid.uuid4())
    run_profile_id = data.profile_id or (normalized_targets[0]["profile_id"] if normalized_targets else None)
    db_run = DBBenchmarkRun(
        id=run_id,
        name=data.name,
        profile_id=run_profile_id,
        text=data.text,
        language=data.language,
        seed=data.seed,
        instruct=data.instruct,
        normalize=data.normalize,
        warmup=data.warmup,
        unload_between_models=data.unload_between_models,
        verify_with_whisper=data.verify_with_whisper,
        whisper_model=data.whisper_model,
        status="queued",
        models_json=json.dumps(normalized_targets),
    )
    db.add(db_run)
    db.commit()
    db.refresh(db_run)

    task_manager = get_task_manager()
    for idx, target in enumerate(normalized_targets):
        engine = target["engine"] or "qwen"
        model_size = target["model_size"]
        target_profile_id = target["profile_id"] or run_profile_id
        target_instruct = target.get("instruct")
        if target_instruct == "":
            target_instruct = None
        next_target = normalized_targets[idx + 1] if idx + 1 < len(normalized_targets) else None
        same_as_next = (
            next_target is not None
            and next_target.get("engine") == engine
            and next_target.get("model_size") == model_size
        )
        passes = [True, False] if data.warmup else [False]
        for pass_idx, is_warmup in enumerate(passes):
            gen_id = str(uuid.uuid4())
            await history.create_generation(
                profile_id=target_profile_id,
                text=data.text,
                language=data.language,
                audio_path=None,
                duration=0.0,
                seed=data.seed,
                db=db,
                instruct=target_instruct,
                generation_id=gen_id,
                status="queued",
                engine=engine,
                model_size=model_size,
                source="benchmark",
                benchmark_run_id=run_id,
                is_warmup=is_warmup,
            )
            task_manager.start_generation(gen_id, target_profile_id, data.text)

            is_first_overall = idx == 0 and pass_idx == 0
            is_last_pass_for_model = pass_idx == len(passes) - 1
            enqueue_generation(
                gen_id,
                run_generation(
                    generation_id=gen_id,
                    profile_id=target_profile_id,
                    text=data.text,
                    language=data.language,
                    engine=engine,
                    model_size=model_size,
                    seed=data.seed,
                    normalize=data.normalize,
                    effects_chain=None,
                    instruct=target_instruct,
                    mode="generate",
                    unload_before=is_first_overall and data.unload_between_models,
                    unload_after=is_last_pass_for_model
                    and data.unload_between_models
                    and not same_as_next,
                ),
            )

    if data.verify_with_whisper:
        enqueue_generation(
            f"benchmark-eval:{run_id}",
            evaluate_benchmark_run(run_id),
        )

    return _serialize_run(db_run, db)


@router.get(
    "/benchmarks",
    response_model=list[models.BenchmarkRunResponse],
    operation_id="list_benchmarks_benchmarks_get",
)
async def list_benchmarks(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """List recent benchmark runs."""
    runs = (
        db.query(DBBenchmarkRun)
        .order_by(DBBenchmarkRun.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [_serialize_run(run, db) for run in runs]


@router.get(
    "/benchmarks/{benchmark_id}",
    response_model=models.BenchmarkRunResponse,
    operation_id="get_benchmark_benchmarks__benchmark_id__get",
)
async def get_benchmark(benchmark_id: str, db: Session = Depends(get_db)):
    """Get a single benchmark run with its child generations and metrics."""
    run = db.query(DBBenchmarkRun).filter(DBBenchmarkRun.id == benchmark_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Benchmark run not found")
    return _serialize_run(run, db)


@router.delete(
    "/benchmarks/{benchmark_id}",
    operation_id="delete_benchmark_benchmarks__benchmark_id__delete",
)
async def delete_benchmark(benchmark_id: str, db: Session = Depends(get_db)):
    """Delete a benchmark run record (unlinks child generations)."""
    run = db.query(DBBenchmarkRun).filter(DBBenchmarkRun.id == benchmark_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Benchmark run not found")
    db.query(DBGeneration).filter(DBGeneration.benchmark_run_id == benchmark_id).update(
        {DBGeneration.benchmark_run_id: None}
    )
    db.delete(run)
    db.commit()
    return {"message": "Benchmark run deleted"}


def _build_export_rows(gens: list[DBGeneration]) -> list[dict]:
    """Convert non-warmup generations into flat export dicts."""
    rows: list[dict] = []
    for g in gens:
        if g.is_warmup:
            continue
        rows.append(
            {
                "id": g.id,
                "engine": g.engine,
                "model_size": g.model_size,
                "status": g.status,
                "text": g.text,
                "language": g.language,
                "instruct": g.instruct,
                "seed": g.seed,
                "duration": g.duration,
                "sample_rate": g.sample_rate,
                "model_load_seconds": g.model_load_seconds,
                "synthesis_seconds": g.synthesis_seconds,
                "ttfa_seconds": g.ttfa_seconds,
                "generation_seconds": g.generation_seconds,
                "rtf": g.rtf,
                "peak_vram_mb": g.peak_vram_mb,
                "sample_rate": g.sample_rate,
                "device": g.device,
                "wer": g.wer,
                "cer": g.cer,
                "roundtrip_transcript": g.roundtrip_transcript,
                "whisper_model": g.whisper_model,
                "audio_file": f"audio/{g.engine}_{g.model_size or 'default'}_{g.id}.wav"
                if g.audio_path
                else None,
                "error": g.error,
            }
        )
    return rows


def _rows_to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    if not rows:
        return ""
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def _rows_to_markdown(run: DBBenchmarkRun, rows: list[dict]) -> str:
    lines = [
        f"# Benchmark: {run.name or run.id}",
        "",
        f"- **Text:** {run.text}",
        f"- **Language:** {run.language} | **Warmup:** {bool(run.warmup)} | **Unload between:** {bool(run.unload_between_models)}",
        "",
        "| Engine | Size | Status | Duration (s) | Load (s) | Synth (s) | TTFA (s) | RTF | WER | CER | Peak VRAM (MB) | Sample Rate | Device |",
        "|--------|------|--------|--------------|----------|-----------|----------|-----|-----|-----|----------------|-------------|--------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['engine']} | {r['model_size'] or '-'} | {r['status']} | "
            f"{r['duration'] if r['duration'] is not None else '-'} | "
            f"{r['model_load_seconds'] if r['model_load_seconds'] is not None else '-'} | "
            f"{r['synthesis_seconds'] if r['synthesis_seconds'] is not None else '-'} | "
            f"{r['ttfa_seconds'] if r['ttfa_seconds'] is not None else '-'} | "
            f"{r['rtf'] if r['rtf'] is not None else '-'} | "
            f"{r['wer'] if r['wer'] is not None else '-'} | "
            f"{r['cer'] if r['cer'] is not None else '-'} | "
            f"{r['peak_vram_mb'] if r['peak_vram_mb'] is not None else '-'} | "
            f"{r['sample_rate'] if r['sample_rate'] is not None else '-'} | "
            f"{r['device'] or '-'} |"
        )
    return "\n".join(lines) + "\n"


@router.get(
    "/benchmarks/{benchmark_id}/export",
    operation_id="export_benchmark_benchmarks__benchmark_id__export_get",
)
async def export_benchmark(
    benchmark_id: str,
    format: Literal["zip", "jsonl", "csv", "markdown"] = Query(default="zip"),
    db: Session = Depends(get_db),
):
    """Export benchmark results as a dataset bundle (zip) or metadata table."""
    run = db.query(DBBenchmarkRun).filter(DBBenchmarkRun.id == benchmark_id).first()
    if not run:
        raise HTTPException(status_code=404, detail="Benchmark run not found")

    gens = (
        db.query(DBGeneration)
        .filter(DBGeneration.benchmark_run_id == benchmark_id)
        .order_by(DBGeneration.created_at.asc())
        .all()
    )
    rows = _build_export_rows(gens)
    jsonl_body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")

    if format == "jsonl":
        return Response(
            content=jsonl_body,
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="benchmark-{benchmark_id}.jsonl"'},
        )
    if format == "csv":
        return Response(
            content=_rows_to_csv(rows),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="benchmark-{benchmark_id}.csv"'},
        )
    if format == "markdown":
        return Response(
            content=_rows_to_markdown(run, rows),
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="benchmark-{benchmark_id}.md"'},
        )

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("metadata.jsonl", jsonl_body)
        zf.writestr("summary.csv", _rows_to_csv(rows))
        zf.writestr("summary.md", _rows_to_markdown(run, rows))
        for g, row in zip([x for x in gens if not x.is_warmup], rows):
            if not g.audio_path or not row["audio_file"]:
                continue
            resolved = config.resolve_storage_path(Path(g.audio_path))
            if resolved and resolved.is_file():
                zf.write(resolved, arcname=row["audio_file"])
    zip_buf.seek(0)

    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="benchmark-{benchmark_id}.zip"'},
    )
