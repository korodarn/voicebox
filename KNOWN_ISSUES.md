# Known Issues & Integration Notes

Discovered while auditing Voicebox providers for the `assistant` project (2026-12-29):

1. **Parakeet `ImportError` (`quiet_cut_bounds` missing):**
   - `backend/backends/parakeet_backend.py` imports `from ..utils.audio import quiet_cut_bounds`, which does not exist in `backend/utils/audio.py`. Parakeet transcription will raise `ImportError` until that helper is implemented.
2. **Stale Parakeet Hugging Face revision pin (HTTP 404):**
   - `PARAKEET_ONNX_REVISION` (`8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce`) in `backend/backends/__init__.py` returns `404 RevisionNotFoundError` on `istupakov/parakeet-tdt-0.6b-v3-onnx`. Dropping the pinned revision (`revision=None`, the `onnx_asr` default) resolves and downloads cleanly.
3. **PocketTTS buffering & PyTorch thread side effect:**
   - `PocketTTSBackend._generate_sync()` calls `model.generate_audio()` (buffering the full utterance) rather than `model.generate_audio_stream(..., stop=threading.Event())`, so `/generate/stream` and `/v1/audio/speech` do not emit true frame-level streaming chunks yet.
   - Importing `pocket_tts` executes `torch.set_num_threads(1)` globally, which can throttle CPU-based engines (e.g., Kokoro) running in the same process unless thread counts are saved/restored.
