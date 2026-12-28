#!/usr/bin/env python3
"""Generate emotion-steered reference clips for a speaker using Breeze TTS 2.

Saves clean 24 kHz mono WAVs ready to drop into Pocket TTS (or any zero-shot
cloning engine) to switch delivery/mood without retraining.

Example:
    backend/venv/bin/python scripts/generate_breeze_emotions.py \
        --ref-audio data/profiles/128a7cb7-01ac-4efa-bbc8-6ea3fa252c0a/db91d650-0e81-4770-be28-8462a2b9eb7f.wav \
        --ref-text "That was fun! Rematch? Should I splash some water on you? It'll cool you off. I love a good scavenger hunt. Love Spike! Don't forget to strad!" \
        --out-dir samples/Francis_emotions
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.backends.breeze_backend import BreezeTTSBackend

EMOTION_PRESETS = [
    (
        "neutral",
        None,
        "Hello! It's really nice to talk with you today. Let's take a look at what we have lined up and go from there.",
    ),
    (
        "happy_warm",
        "Warm, smiling, cheerful, and friendly tone",
        "Oh, that makes me so happy to hear! Seriously, you did such a great job putting everything together today.",
    ),
    (
        "excited",
        "Bright, enthusiastic, upbeat, and energetic delivery",
        "Wait, are you serious right now? That is amazing! Let's jump straight into it, I can't wait to see how it turns out!",
    ),
    (
        "calm_soft",
        "Calm, gentle, relaxed, and reassuring slower pace",
        "Hey, take a deep breath and don't rush. Everything is going to be completely fine — we can take this one step at a time.",
    ),
    (
        "angry_sharp",
        "Frustrated, sharp, tense, and assertive delivery",
        "Are you kidding me? I told you twice already to check that before starting, and now we have to redo the entire thing!",
    ),
    (
        "whisper",
        "Quiet, close-mic, secretive whisper",
        "Hey, keep your voice down for a second. Come closer — I think I just figured out what actually happened.",
    ),
]


async def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Breeze TTS 2 emotion reference clips")
    parser.add_argument("--ref-audio", required=True)
    parser.add_argument("--ref-text", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Breeze TTS 2 (eager) to generate {len(EMOTION_PRESETS)} emotion references...")
    t0 = time.time()
    breeze = BreezeTTSBackend()
    await breeze.load_model("eager")
    vp, _ = await breeze.create_voice_prompt(args.ref_audio, args.ref_text, use_cache=False)

    for idx, (label, instruct, text) in enumerate(EMOTION_PRESETS, start=1):
        audio, sr = await breeze.generate(
            text,
            vp,
            language="en",
            seed=args.seed + idx,
            instruct=instruct,
        )
        audio = np.asarray(audio, dtype=np.float32).squeeze()
        if sr != 24000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=24000).astype(np.float32)
            sr = 24000
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            audio = audio / peak * 0.88
        out_path = out_dir / f"francis_{label}.wav"
        sf.write(str(out_path), audio, sr, subtype="PCM_16")
        print(f"  [{idx}/{len(EMOTION_PRESETS)}] {label:12s} {len(audio)/sr:5.2f}s -> {out_path}")

    breeze.unload_model()
    print(f"Done in {time.time() - t0:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
