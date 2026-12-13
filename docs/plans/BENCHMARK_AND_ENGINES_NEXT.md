# Voicebox Fork — Next Steps & Fix Plan (Engines, Voices, Benchmarking)

> **Branch:** `main` (pushed to `origin`: `https://github.com/korodarn/voicebox.git`; `upstream`: `https://github.com/jamiepine/voicebox.git`)
> **Hardware:** NVIDIA RTX 4090 (24 GB VRAM) + AMD Ryzen 7 5800X (Zen 3, no AVX-512)
> **Dev Mode:** Web dev mode (`backend/venv/bin/uvicorn backend.main:app --reload --port 17493` + `cd web && bun run dev`)

---

## Diagnosis of Current Issues

1. **Voice creation & engine selection broken for Breeze TTS 2 and VelvetVoice in the main Voicebox UI:**
   - `backend/services/profiles.py:35` — `CLONING_ENGINES` is missing `"breeze"` and `"velvet"`, causing `400: Engine '...' does not support cloned voice profiles` when creating profiles or generating.
   - `backend/services/profiles.py:40` & `app/src/components/Generation/EngineModelSelector.tsx:117` — `DESIGN_ENGINES` only contains `"qwen_voice_design"`, missing `"breeze"` (Breeze TTS 2 natively supports text-described Voice Design).
   - `app/src/components/Generation/EngineModelSelector.tsx:133-181` — `applyEngineSelection()` does not handle `breeze:*` or `velvet:*` prefixes, so selecting them writes `"breeze:eager"` into `engine` instead of splitting into `engine="breeze"` + `modelSize="eager"`.
   - `backend/backends/breeze_backend.py` — needs to read `voice_prompt.get("design_prompt")` for `voice_type="designed"` profiles (combining with optional per-generation `instruct`).
   - VelvetVoice built-in character voices (e.g., `alba`, `azelma`, `anna` — see `VelvetVoice` `information/characters.txt`) are not yet registered as preset voices in `backend/services/profiles.py` / `ProfileForm.tsx`.

2. **Benchmarking cannot mix engines with different voice types (e.g. Kokoro preset + Qwen/Breeze/Velvet cloned + Voice Design):**
   - `backend/routes/benchmarks.py` currently takes a single `profile_id` and validates it against every engine in `models`, rejecting any engine incompatible with that one profile's `voice_type` (`preset` vs `cloned` vs `designed`).
   - Users don't need the exact same voice profile across every engine to compare quality, VRAM, duration, latency, TTFA, and round-trip intelligibility.

3. **Missing benchmark metrics:**
   - **Time to First Audio / Token (`ttfa_seconds`):** Not yet measured (streaming engines like Breeze `iter_audio_chunks` and VelvetVoice `stream` can report true TTFA; non-streaming engines should report `null` or clearly mark `is_streaming=False`).
   - **Whisper Round-Trip Verification (`roundtrip_transcript`, `wer`, `cer`, `whisper_model`):** Not yet wired. Voicebox already ships Whisper STT (`backend/services/transcribe.py`); running a post-matrix Whisper pass (after unloading TTS models so VRAM stays clean) gives an objective text-in vs. text-out accuracy metric.
   - **Optional CPU RAM / process memory** (`peak_ram_mb`) for evaluating CPU-only assistant candidates.

---

## Ordered Task List

### Task 1 — Fix Voice Creation & Main UI Engine Wiring (Breeze + VelvetVoice)
- [ ] **`backend/services/profiles.py`:**
  - Add `"breeze"` and `"velvet"` to `CLONING_ENGINES`.
  - Add `"breeze"` to `DESIGN_ENGINES`.
  - Add VelvetVoice built-in preset voices (`VOICES` list in `velvet_backend.py` + wire `_get_preset_voice_ids` / preset discovery in `profiles.py` & `ProfileForm.tsx`) so users can create VelvetVoice profiles without uploading a sample.
- [ ] **`backend/backends/breeze_backend.py`:**
  - Support `voice_prompt` from `voice_type="designed"` profiles (`design_prompt` → `request["instruction"]`, merged with `instruct` if both are present).
- [ ] **`app/src/components/Generation/EngineModelSelector.tsx`:**
  - Add `"breeze"` to `DESIGN_ENGINES`.
  - Update `applyEngineSelection()` to handle `breeze:` (`eager` | `fast`) and `velvet:` (`small` | `mini`) properly, including language enforcement (`breeze` → `en`/`zh`, `velvet` → `en`).
- [ ] **`app/src/components/VoiceProfiles/ProfileForm.tsx`:**
  - Ensure Design profiles allow choosing `qwen_voice_design` or `breeze` as default engine, Cloned profiles allow `breeze` and `velvet`, and Built-in profiles expose VelvetVoice's preset voices alongside Kokoro and Qwen CustomVoice.
- [ ] Add unit tests verifying profile creation (`cloned`, `designed`, `preset`) and `validate_profile_engine()` for `breeze` and `velvet`.

### Task 2 — Per-Engine Profile Resolution in Benchmarks
- [ ] **Schema & API (`backend/models.py`, `backend/routes/benchmarks.py`):**
  - Make top-level `BenchmarkCreateRequest.profile_id` optional (default/fallback for cloning engines).
  - Add `profile_id: Optional[str] = None` to `BenchmarkModelTarget`.
  - Add auto-matching helper when a target's `profile_id` is omitted:
    1. If top-level `profile_id` is compatible with `target.engine`, use it.
    2. Otherwise, auto-select a compatible existing profile from DB (e.g., matching `preset_engine == target.engine` for Kokoro/Qwen CustomVoice/Velvet presets, first `cloned` profile for cloning engines, first `designed` profile for design engines).
    3. Return a clear per-engine validation error listing which profile type is needed if none exists.
- [ ] **UI (`app/src/components/BenchmarkTab/BenchmarkTab.tsx`):**
  - Replace the single mandatory profile dropdown with:
    - A default **Cloned Profile** picker (used by cloning engines), plus
    - Per-selected-model profile selector (auto-populated with a compatible profile or showing a quick badge/warning if a compatible profile hasn't been created yet).

### Task 3 — Time to First Audio (TTFA) & Whisper Round-Trip Intelligibility
- [ ] **DB & Migrations (`backend/database/models.py`, `backend/database/migrations.py`, `backend/models.py`):**
  - Add columns to `generations`:
    - `ttfa_seconds` (`FLOAT`, nullable) — time to first audio chunk (streaming engines)
    - `roundtrip_transcript` (`TEXT`, nullable)
    - `wer` (`FLOAT`, nullable) — Word Error Rate (0.0 = perfect)
    - `cer` (`FLOAT`, nullable) — Character Error Rate (0.0 = perfect, works for CJK/zh)
    - `whisper_model` (`VARCHAR`, nullable)
  - Add `verify_with_whisper: bool = False` and `whisper_model: str = "turbo"` to `BenchmarkRun` & `BenchmarkCreateRequest`.
- [ ] **TTFA Measurement (`backend/services/generation.py`, `breeze_backend.py`, `velvet_backend.py`):**
  - Add an optional `on_first_audio_chunk` callback (or streaming hook) so Breeze (`runtime.iter_audio_chunks`) and VelvetVoice (`self.model.stream` / first chunk) record exact `ttfa_seconds` from synthesis start to first audio chunk.
- [ ] **Whisper Round-Trip Verification (`backend/services/benchmark_eval.py` + `backend/routes/benchmarks.py`):**
  - After all TTS jobs in a `BenchmarkRun` finish (and TTS models are unloaded), run a single queued evaluation pass using `backend/services/transcribe.py` (`get_whisper_model()`) on each completed non-warmup WAV.
  - Compute normalized `wer` and `cer` against `run.text` (standard Levenshtein on normalized words/chars; no heavy extra deps needed) and persist `roundtrip_transcript`, `wer`, `cer`, `whisper_model` on each `Generation` row.
  - Unload Whisper after the eval pass if `unload_between_models=True`.
- [ ] **Exports & UI (`backend/routes/benchmarks.py`, `app/src/components/BenchmarkTab/BenchmarkTab.tsx`):**
  - Include `ttfa_seconds`, `wer`, `cer`, `roundtrip_transcript`, and `whisper_model` in `jsonl`, `csv`, `markdown`, and `.zip` dataset exports.
  - Add **Verify with Whisper** toggle + model selector (`base`, `small`, `medium`, `large`, `turbo`) in `BenchmarkTab`, and show **TTFA (s)** and **WER / Match %** (with expandable/tooltip transcript diff) in the comparison table.

### Task 4 — Verify End-to-End
- [ ] Run backend tests:
  ```bash
  backend/venv/bin/python -m pytest backend/tests/test_benchmarks.py backend/tests/test_models_load_by_name.py backend/tests/test_model_licences.py -v
  ```
- [ ] Run frontend build:
  ```bash
  cd web && bun run build
  ```
- [ ] Smoke-test in web dev mode: create a cloned voice + Breeze designed voice + Kokoro preset voice, run a multi-engine benchmark with Whisper round-trip enabled, and verify the `.zip` export.

---

## Guardrails to Keep in Mind
- **CPU safety (Ryzen 7 5800X):** Keep `pedalboard>=0.9.0,<0.9.21` pinned (`>=0.9.21` causes AVX-512 `SIGILL` on Zen 3).
- **NumPy pin:** Keep `numpy>=1.24.0,<2.0`; `pocket-tts` and `velvet_tts` live in `backend/requirements-nodeps.txt`.
- **Breeze CUDA device:** Keep passing `"cuda:0"` (not `"cuda"`) to `breeze_infer.runtime.load_runtime()`, while keeping `self._device = "cuda"` for `empty_device_cache()`.
- **VelvetVoice codec:** Use `codec="24k"` (`48k` requires `vocos@matcha`, which conflicts with LuxTTS's `vocos==0.1.0`).
- **Licence test:** `backend/tests/test_model_licences.py` enforces that `README.md`'s licence table matches `get_all_model_configs()`.
