#!/usr/bin/env python3
"""Create a custom Kokoro-82M voicepack (.pt) from a folder of speaker samples.

Uses a KVoiceWalk-style random-walk optimization in Kokoro's latent style
tensor space ([510, 1, 256]), scored with the already-cached MECT-B2 speaker
embedder from backend/vendor/zonos3 (zero extra dependencies).

Example:
    backend/venv/bin/python scripts/kokoro_voicewalk.py \
        --samples-dir samples/Francis \
        --voice-id af_francis \
        --steps 400
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
VENDOR_DIR = REPO_ROOT / "backend" / "vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from backend.backends.kokoro_backend import KOKORO_HF_REPO, KOKORO_SAMPLE_RATE

DEFAULT_TEXT = (
    "That was fun! Rematch? I love a good challenge, and honestly I think "
    "we are just getting started."
)

# English built-in Kokoro voices to score when auto-picking the starting pack.
EN_PRESET_VOICES = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]


def load_audio_mono(path: Path, target_sr: int = 24000) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    return wav


def embed_waveform(embedder, wav: np.ndarray, sr: int) -> np.ndarray:
    wav_t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
    with torch.inference_mode():
        emb = embedder(wav_t, sr)
    emb_np = emb.detach().cpu().float().numpy().reshape(-1)
    norm = np.linalg.norm(emb_np) + 1e-8
    return emb_np / norm


def synth_kokoro(pipeline, voice_tensor: torch.Tensor, text: str) -> np.ndarray:
    chunks = []
    with torch.inference_mode():
        for result in pipeline(text, voice=voice_tensor, speed=1.0):
            if result.audio is not None:
                a = result.audio
                if isinstance(a, torch.Tensor):
                    a = a.detach().cpu().numpy()
                chunks.append(a.squeeze().astype(np.float32))
    if not chunks:
        return np.zeros(KOKORO_SAMPLE_RATE, dtype=np.float32)
    return np.concatenate(chunks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Optimize a custom Kokoro-82M voicepack .pt")
    parser.add_argument("--samples-dir", required=True, help="Folder of reference WAV/audio files")
    parser.add_argument("--voice-id", required=True, help="Output voice id (e.g. af_francis or am_francis)")
    parser.add_argument("--base-voice", default=None, help="Starting Kokoro preset voice (auto-picked if omitted)")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Probe text synthesized during optimization")
    parser.add_argument("--steps", type=int, default=400, help="Number of random-walk iterations")
    parser.add_argument("--init-scale", type=float, default=0.06, help="Initial perturbation scale")
    parser.add_argument("--min-scale", type=float, default=0.01, help="Final perturbation scale")
    parser.add_argument("--norm-penalty", type=float, default=0.04, help="Penalty weight for drifting from base norm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "data" / "kokoro_voices"),
        help="Output directory for <voice_id>.pt",
    )
    parser.add_argument("--preview-out", default=None, help="Optional preview WAV path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    samples_dir = Path(args.samples_dir)
    audio_files = sorted(
        p for p in samples_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg", ".m4a")
        and not p.name.startswith("preview_")
    )
    if not audio_files:
        raise SystemExit(f"No audio files found in {samples_dir}")

    print(f"Loading MECT-B2 speaker embedder on {args.device}...")
    from zonos3.models.speaker_cloning import create_speaker_embedder
    from kokoro import KModel, KPipeline

    embedder = create_speaker_embedder("ownmect_s2", 192, device=args.device)

    print(f"Computing target embedding from {len(audio_files)} sample(s) in {samples_dir}:")
    embs = []
    for p in audio_files:
        wav = load_audio_mono(p, target_sr=KOKORO_SAMPLE_RATE)
        print(f"  - {p.name} ({len(wav) / KOKORO_SAMPLE_RATE:.2f}s)")
        embs.append(embed_waveform(embedder, wav, KOKORO_SAMPLE_RATE))
    target_emb = np.mean(embs, axis=0)
    target_emb = target_emb / (np.linalg.norm(target_emb) + 1e-8)

    print(f"Loading Kokoro-82M on {args.device}...")
    model = KModel(repo_id=KOKORO_HF_REPO).to(args.device).eval()
    pipeline = KPipeline(lang_code="a", repo_id=KOKORO_HF_REPO, model=model)

    def score_tensor(tensor: torch.Tensor, base_norm: float) -> tuple[float, float]:
        audio = synth_kokoro(pipeline, tensor, args.text)
        emb = embed_waveform(embedder, audio, KOKORO_SAMPLE_RATE)
        sim = float(np.dot(emb, target_emb))
        norm_ratio = float(tensor.float().norm().item()) / (base_norm + 1e-8)
        penalty = args.norm_penalty * abs(norm_ratio - 1.0)
        return sim - penalty, sim

    if args.base_voice:
        best_base_id = args.base_voice
        best_base_tensor = pipeline.load_voice(best_base_id).detach().cpu().float()
        base_norm = float(best_base_tensor.norm().item())
        best_score, best_sim = score_tensor(best_base_tensor, base_norm)
        print(f"Using base voice {best_base_id}: sim={best_sim:.4f}")
    else:
        print(f"Scanning {len(EN_PRESET_VOICES)} English preset voices to pick best starting point...")
        best_base_id = None
        best_base_tensor = None
        best_sim = -1.0
        for vid in EN_PRESET_VOICES:
            try:
                vt = pipeline.load_voice(vid).detach().cpu().float()
                audio = synth_kokoro(pipeline, vt, args.text)
                emb = embed_waveform(embedder, audio, KOKORO_SAMPLE_RATE)
                sim = float(np.dot(emb, target_emb))
                print(f"  {vid:14s} sim={sim:.4f}")
                if sim > best_sim:
                    best_sim = sim
                    best_base_id = vid
                    best_base_tensor = vt.clone()
            except Exception as exc:
                print(f"  {vid:14s} skipped ({exc})")
        assert best_base_tensor is not None
        base_norm = float(best_base_tensor.norm().item())
        best_score = best_sim
        print(f"Selected base voice: {best_base_id} (sim={best_sim:.4f})")

    best_tensor = best_base_tensor.clone()
    per_dim_std = best_base_tensor.std(dim=0, keepdim=True).clamp(min=1e-4)

    # Also test a quick top-2 blend if helpful; start random walk from best_tensor.
    start_t = time.time()
    accepted = 0
    print(f"Running {args.steps} random-walk steps...")
    for step in range(1, args.steps + 1):
        frac = (step - 1) / max(1, args.steps - 1)
        scale = args.init_scale * (1.0 - frac) + args.min_scale * frac
        # Mix global direction (uniform across length bins) and local variation.
        global_noise = torch.from_numpy(rng.standard_normal((1, 1, best_tensor.shape[-1])).astype(np.float32))
        local_noise = torch.from_numpy(rng.standard_normal(best_tensor.shape).astype(np.float32))
        delta = (0.75 * global_noise + 0.25 * local_noise) * per_dim_std * scale * 4.0
        candidate = best_tensor + delta

        cand_score, cand_sim = score_tensor(candidate, base_norm)
        if cand_score > best_score:
            best_score = cand_score
            best_sim = cand_sim
            best_tensor = candidate
            accepted += 1

        if step == 1 or step % 25 == 0 or step == args.steps:
            elapsed = time.time() - start_t
            print(
                f"  step {step:4d}/{args.steps} | sim={best_sim:.4f} | "
                f"score={best_score:.4f} | accepted={accepted} | "
                f"scale={scale:.4f} | {elapsed:.1f}s"
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.voice_id}.pt"
    torch.save(best_tensor.cpu(), str(out_path))
    print(f"\nSaved custom Kokoro voicepack -> {out_path} (base={best_base_id}, final sim={best_sim:.4f})")

    preview_path = Path(args.preview_out) if args.preview_out else samples_dir / f"preview_{args.voice_id}.wav"
    preview_wav = synth_kokoro(pipeline, best_tensor, args.text)
    sf.write(str(preview_path), preview_wav, KOKORO_SAMPLE_RATE, subtype="PCM_16")
    print(f"Saved preview audio -> {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
