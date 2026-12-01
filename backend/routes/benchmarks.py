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
from ..database import BenchmarkRun as DBBenchmarkRun, Generation as DBGeneration, get_db
from ..services import history, profiles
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
        status=_compute_run_status(gens),
        models=target_models,
        generations=[models.GenerationResponse.model_validate(g) for g in gens],
        created_at=run.created_at,
    )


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
    profile = await profiles.get_profile(data.profile_id, db)
    if not profile:
        raise HTTPException(status_code=404, detail="Profile not found")

    normalized_targets: list[dict[str, str | None]] = []
    for target in data.models:
        try:
            profiles.validate_profile_engine(profile, target.engine)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if engine_has_model_sizes(target.engine):
            valid_sizes = [c.model_size for c in get_tts_model_configs() if c.engine == target.engine]
            model_size = target.model_size if target.model_size in valid_sizes else valid_sizes[0]
        else:
            model_size = None
        normalized_targets.append({"engine": target.engine, "model_size": model_size})

    run_id = str(uuid.uuid4())
    db_run = DBBenchmarkRun(
        id=run_id,
        name=data.name,
        profile_id=data.profile_id,
        text=data.text,
        language=data.language,
        seed=data.seed,
        instruct=data.instruct,
        normalize=data.normalize,
        warmup=data.warmup,
        unload_between_models=data.unload_between_models,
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
        passes = [True, False] if data.warmup else [False]
        for pass_idx, is_warmup in enumerate(passes):
            gen_id = str(uuid.uuid4())
            await history.create_generation(
                profile_id=data.profile_id,
                text=data.text,
                language=data.language,
                audio_path=None,
                duration=0.0,
                seed=data.seed,
                db=db,
                instruct=data.instruct,
                generation_id=gen_id,
                status="queued",
                engine=engine,
                model_size=model_size,
                source="benchmark",
                benchmark_run_id=run_id,
                is_warmup=is_warmup,
            )
            task_manager.start_generation(gen_id, data.profile_id, data.text)

            is_first_overall = idx == 0 and pass_idx == 0
            is_last_pass_for_model = pass_idx == len(passes) - 1
            enqueue_generation(
                gen_id,
                run_generation(
                    generation_id=gen_id,
                    profile_id=data.profile_id,
                    text=data.text,
                    language=data.language,
                    engine=engine,
                    model_size=model_size,
                    seed=data.seed,
                    normalize=data.normalize,
                    effects_chain=None,
                    instruct=data.instruct,
                    mode="generate",
                    unload_before=is_first_overall and data.unload_between_models,
                    unload_after=is_last_pass_for_model and data.unload_between_models,
                ),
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
                "generation_seconds": g.generation_seconds,
                "rtf": g.rtf,
                "peak_vram_mb": g.peak_vram_mb,
                "device": g.device,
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
        "| Engine | Size | Status | Duration (s) | Load (s) | Synth (s) | RTF | Peak VRAM (MB) | Sample Rate | Device |",
        "|--------|------|--------|--------------|----------|-----------|-----|----------------|-------------|--------|",
    ]
    for r in rows:
        lines.append(
            f"| {r['engine']} | {r['model_size'] or '-'} | {r['status']} | "
            f"{r['duration'] if r['duration'] is not None else '-'} | "
            f"{r['model_load_seconds'] if r['model_load_seconds'] is not None else '-'} | "
            f"{r['synthesis_seconds'] if r['synthesis_seconds'] is not None else '-'} | "
            f"{r['rtf'] if r['rtf'] is not None else '-'} | "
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
