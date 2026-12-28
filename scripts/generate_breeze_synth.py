#!/usr/bin/env python3
"""Generate clean, diverse synthetic speaker samples using Breeze TTS 2.

Clones the target voice from a reference clip + transcript, generates a set
of phonetically balanced sentences, scores each clip with the MECT-B2 speaker
embedder against the real samples in --real-dir, and writes a manifest.jsonl
for downstream Kokoro voicepack training / fine-tuning.

Example:
    backend/venv/bin/python scripts/generate_breeze_synth.py \
        --ref-audio data/profiles/128a7cb7-01ac-4efa-bbc8-6ea3fa252c0a/db91d650-0e81-4770-be28-8462a2b9eb7f.wav \
        --ref-text "That was fun! Rematch? Should I splash some water on you? It'll cool you off. I love a good scavenger hunt. Love Spike! Don't forget to stretch!" \
        --real-dir samples/Francis \
        --out-dir samples/Francis_synth
"""

from __future__ import annotations

import argparse
import asyncio
import json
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

from backend.backends.breeze_backend import BreezeTTSBackend

# 30 phonetically rich, varied sentences covering statements, questions,
# exclamations, soft/warm phrasing, and consonant/vowel diversity.
SYNTH_LINES = [
    "Good morning! I hope you had a restful night and are ready for a great day.",
    "Wait a second, did you actually see where I left my keys on the counter?",
    "Let's take a quick look at the map before we head down that narrow trail.",
    "Honestly, I couldn't believe how bright the stars looked from the top of the hill.",
    "Sure thing! Just give me a minute to finish up these notes and I'll be right there.",
    "Sometimes the simplest solutions are the ones hiding right in front of our eyes.",
    "Have you ever tried making homemade soup on a rainy Sunday afternoon?",
    "Wow, that was so much closer than I expected! Let's try that one more time.",
    "Please remember to save your work before closing the window or restarting the machine.",
    "I think we should double-check the schedule so nobody misses the early train.",
    "Oh, don't worry about it at all — we can always adjust the plan as we go.",
    "The cool breeze through the open window carried the faint scent of pine and rain.",
    "Can you believe how quickly this week flew by? It feels like Monday was yesterday.",
    "Keep steady breathing, relax your shoulders, and take your time with the next step.",
    "That sounds like a fantastic idea! Count me in whenever you want to get started.",
    "Between you and me, I actually prefer the quiet walk along the river path.",
    "Three bright blue birds hopped gently across the wet stones near the garden gate.",
    "If anything looks unclear or confusing, just ask and we'll work through it together.",
    "Look at the way the afternoon light reflects off the glass across the street.",
    "Okay, let's break this problem into smaller pieces so it's easier to solve.",
    "I really appreciate how patient and thoughtful you were throughout the whole conversation.",
    "Watch out for that loose step right by the doorway — it gets slippery when it rains.",
    "What a lovely surprise! I wasn't expecting to hear from you until next Friday.",
    "Music has a funny way of bringing back memories we thought we had completely forgotten.",
    "Let's keep the pace relaxed and clear so every single word comes through naturally.",
    "You did a wonderful job pulling all of those pieces together under such a tight deadline.",
    "Curious how things turn out when we follow our instincts instead of overthinking everything.",
    "Take a deep breath, smile a little, and read the next paragraph with confidence.",
    "Do you want to grab coffee down by the corner bakery, or head straight to the park?",
    "Everything is lined up and ready to go — just say the word and we're off!",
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
    return emb_np / (np.linalg.norm(emb_np) + 1e-8)


async def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Breeze TTS 2 synthetic speaker dataset")
    parser.add_argument("--ref-audio", required=True)
    parser.add_argument("--ref-text", required=True)
    parser.add_argument("--real-dir", required=True, help="Directory with real speaker clips for similarity filtering")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--min-sim", type=float, default=0.55, help="Minimum MECT-B2 cosine similarity to keep")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=len(SYNTH_LINES))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    lines = SYNTH_LINES[: args.limit]
    print(f"Generating {len(lines)} synthetic clips with Breeze TTS 2 (eager)...")
    t0 = time.time()

    breeze = BreezeTTSBackend()
    await breeze.load_model("eager")
    voice_prompt, _ = await breeze.create_voice_prompt(args.ref_audio, args.ref_text, use_cache=False)

    generated: list[dict] = []
    total_dur = 0.0
    for idx, text in enumerate(lines, start=1):
        out_wav = out_dir / f"synth_{idx:03d}.wav"
        audio, sr = await breeze.generate(
            text,
            voice_prompt,
            language="en",
            seed=args.seed + idx,
        )
        audio = np.asarray(audio, dtype=np.float32).squeeze()
        # Resample to 24 kHz mono for Kokoro training compatibility
        if sr != 24000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=24000).astype(np.float32)
            sr = 24000
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = audio / peak * 0.9
        sf.write(str(out_wav), audio, sr, subtype="PCM_16")
        dur = len(audio) / sr
        total_dur += dur
        generated.append({"path": str(out_wav), "text": text, "duration": round(dur, 3), "sr": sr})
        print(f"  [{idx:02d}/{len(lines)}] {dur:5.2f}s  {text[:64]}")

    breeze.unload_model()
    print(f"Generated {len(generated)} clips ({total_dur:.1f}s total) in {time.time() - t0:.1f}s.")

    # Score with MECT-B2 speaker embedder against real samples
    print("Scoring synthetic clips with MECT-B2 against real reference clips...")
    from zonos3.models.speaker_cloning import create_speaker_embedder

    embedder = create_speaker_embedder("ownmect_s2", 192, device="cuda" if torch.cuda.is_available() else "cpu")
    real_files = sorted(
        p for p in Path(args.real_dir).iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg")
        and not p.name.startswith("preview_")
    )
    real_embs = [embed_waveform(embedder, load_audio_mono(p, 24000), 24000) for p in real_files]
    target_emb = np.mean(real_embs, axis=0)
    target_emb = target_emb / (np.linalg.norm(target_emb) + 1e-8)

    kept = 0
    kept_dur = 0.0
    with manifest_path.open("w", encoding="utf-8") as mf:
        for item in generated:
            wav = load_audio_mono(Path(item["path"]), 24000)
            sim = float(np.dot(embed_waveform(embedder, wav, 24000), target_emb))
            item["sim"] = round(sim, 4)
            item["keep"] = sim >= args.min_sim
            if item["keep"]:
                kept += 1
                kept_dur += item["duration"]
            mf.write(json.dumps(item) + "\n")

    sims = [x["sim"] for x in generated]
    print(
        f"Scoring done: mean_sim={np.mean(sims):.4f}, min={np.min(sims):.4f}, max={np.max(sims):.4f} | "
        f"kept {kept}/{len(generated)} ({kept_dur:.1f}s) >= {args.min_sim:.2f}"
    )
    print(f"Manifest saved -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
