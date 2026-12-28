#!/usr/bin/env python3
"""Gradient-based Kokoro-82M custom voicepack optimizer.

Unlike random-walk search (kokoro_voicewalk.py), this script removes @torch.no_grad()
from Kokoro's forward graph and optimizes the 256-d style vector (both timbre
ref_s[:, :128] and prosody ref_s[:, 128:]) using AdamW directly against:
  1. Differentiable MECT-B2 speaker embedding cosine loss
  2. Multi-utterance log-mel spectral summary loss (timbre / brightness / warmth)
  3. Mild L2 anchor toward the starting voicepack to stay natural & artifact-free

Saves a drop-in [510, 1, 256] Kokoro .pt voicepack to data/kokoro_voices/<voice_id>.pt
plus a preview WAV.

Example:
    backend/venv/bin/python scripts/kokoro_train_voice.py \
        --real-dir samples/Francis \
        --synth-manifest samples/Francis_synth/manifest.jsonl \
        --voice-id af_francis_grad \
        --steps 250
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
VENDOR_DIR = REPO_ROOT / "backend" / "vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from backend.backends.kokoro_backend import KOKORO_HF_REPO, KOKORO_SAMPLE_RATE


def load_audio_mono(path: Path, target_sr: int = KOKORO_SAMPLE_RATE) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    return wav


def embed_waveform_diff(embedder, wav_t: torch.Tensor, sr: int = KOKORO_SAMPLE_RATE) -> torch.Tensor:
    """Differentiable forward through MECT-B2 speaker embedder (wav_t: [T] or [1, T] on device)."""
    wav_1d = wav_t.reshape(-1)
    if sr != embedder.sample_rate:
        import torchaudio

        wav_1d = torchaudio.functional.resample(wav_1d, sr, embedder.sample_rate)
    feats = embedder.fbank(wav_1d.float())[None].transpose(1, 2)  # (1, mel, T')
    emb = embedder.model(feats).to(torch.float32).reshape(-1)
    return F.normalize(emb, dim=0)


def log_mel_stats(wav_t: torch.Tensor, n_fft: int = 1024, hop: int = 256, n_mels: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable frame-level log-magnitude STFT mean & std across time."""
    if wav_t.ndim == 2:
        wav_t = wav_t.squeeze(0)
    window = torch.hann_window(n_fft, device=wav_t.device, dtype=wav_t.dtype)
    spec = torch.stft(wav_t, n_fft=n_fft, hop_length=hop, window=window, return_complex=True)
    mag = torch.log(spec.abs().clamp(min=1e-5))  # [F, T]
    return mag.mean(dim=-1), mag.std(dim=-1)


def kokoro_forward_diff(model, input_ids: torch.Tensor, ref_s: torch.Tensor, speed: float = 1.0) -> torch.Tensor:
    """Differentiable Kokoro forward pass (exact mirror of KModel.forward_with_tokens)."""
    device = model.device
    input_lengths = torch.full((input_ids.shape[0],), input_ids.shape[-1], device=device, dtype=torch.long)
    text_mask = torch.arange(input_lengths.max(), device=device).unsqueeze(0).expand(input_lengths.shape[0], -1)
    text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1))

    with torch.no_grad():
        bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())
        t_en = model.text_encoder(input_ids, input_lengths, text_mask)
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)

    s = ref_s[:, 128:]
    d = model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
    x, _ = model.predictor.lstm(d)
    duration = model.predictor.duration_proj(x)
    duration = torch.sigmoid(duration).sum(axis=-1) / speed
    with torch.no_grad():
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze(0)
        indices = torch.repeat_interleave(torch.arange(input_ids.shape[1], device=device), pred_dur)
        pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]), device=device)
        pred_aln_trg[indices, torch.arange(indices.shape[0], device=device)] = 1.0
        pred_aln_trg = pred_aln_trg.unsqueeze(0)

    en = d.transpose(-1, -2) @ pred_aln_trg
    F0_pred, N_pred = model.predictor.F0Ntrain(en, s)
    asr = t_en @ pred_aln_trg
    audio = model.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze()
    return audio


def text_to_ids(model, pipeline, text: str) -> torch.Tensor:
    ps = None
    for _, p, _ in pipeline(text, voice="af_jessica", speed=1.0):
        ps = p
        break
    if not ps:
        raise ValueError(f"Failed to phonemize text: {text!r}")
    ids = [i for i in (model.vocab.get(ch) for ch in ps) if i is not None]
    ids = [0, *ids, 0]
    return torch.LongTensor([ids]).to(model.device)


def synth_eval(pipeline, voice_tensor: torch.Tensor, text: str) -> np.ndarray:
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
    parser = argparse.ArgumentParser(description="Gradient-based Kokoro-82M custom voicepack training")
    parser.add_argument("--real-dir", required=True, help="Folder of real target speaker audio files")
    parser.add_argument("--synth-manifest", default=None, help="Optional manifest.jsonl from generate_breeze_synth.py")
    parser.add_argument("--voice-id", required=True, help="Output voice id (e.g. af_francis_grad)")
    parser.add_argument("--base-voice", default="af_jessica", help="Base Kokoro preset voicepack to initialize from")
    parser.add_argument("--steps", type=int, default=250, help="Optimization steps")
    parser.add_argument("--lr", type=float, default=0.04, help="AdamW learning rate for style vector")
    parser.add_argument("--reg-weight", type=float, default=0.02, help="L2 regularization toward base voice")
    parser.add_argument("--spec-weight", type=float, default=0.08, help="STFT log-mag summary loss weight")
    parser.add_argument("--real-weight", type=float, default=0.75, help="Weight of real samples vs synth in target embedding")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "kokoro_voices"))
    parser.add_argument("--preview-out", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    from kokoro import KModel, KPipeline
    from zonos3.models.speaker_cloning import create_speaker_embedder

    print(f"Loading MECT-B2 embedder & Kokoro-82M on {device}...")
    embedder = create_speaker_embedder("ownmect_s2", 192, device=args.device)
    embedder.eval()
    for p in embedder.parameters():
        p.requires_grad_(False)

    model = KModel(repo_id=KOKORO_HF_REPO).to(args.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pipeline = KPipeline(lang_code="a", repo_id=KOKORO_HF_REPO, model=model)

    # 1. Load real target speaker audio & embeddings
    real_files = sorted(
        p for p in Path(args.real_dir).iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg")
        and not p.name.startswith("preview_")
    )
    real_embs = []
    real_means, real_stds = [], []
    print(f"Real samples ({len(real_files)}):")
    with torch.no_grad():
        for p in real_files:
            wav = load_audio_mono(p, KOKORO_SAMPLE_RATE)
            print(f"  - {p.name} ({len(wav) / KOKORO_SAMPLE_RATE:.2f}s)")
            wt = torch.from_numpy(wav).to(device)
            real_embs.append(embed_waveform_diff(embedder, wt, KOKORO_SAMPLE_RATE))
            m, s = log_mel_stats(wt)
            real_means.append(m)
            real_stds.append(s)
    real_emb = F.normalize(torch.stack(real_embs).mean(dim=0), dim=0)

    # 2. Load optional Breeze synthetic manifest
    synth_items = []
    synth_embs = []
    if args.synth_manifest and Path(args.synth_manifest).is_file():
        with Path(args.synth_manifest).open("r", encoding="utf-8") as mf:
            for line in mf:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if item.get("keep", True):
                    synth_items.append(item)
        print(f"Synthetic kept samples from manifest: {len(synth_items)}")
        with torch.no_grad():
            for item in synth_items:
                wav = load_audio_mono(Path(item["path"]), KOKORO_SAMPLE_RATE)
                wt = torch.from_numpy(wav).to(device)
                synth_embs.append(embed_waveform_diff(embedder, wt, KOKORO_SAMPLE_RATE))
                m, s = log_mel_stats(wt)
                real_means.append(m)
                real_stds.append(s)

    if synth_embs:
        synth_emb = F.normalize(torch.stack(synth_embs).mean(dim=0), dim=0)
        target_emb = F.normalize(args.real_weight * real_emb + (1.0 - args.real_weight) * synth_emb, dim=0)
    else:
        target_emb = real_emb

    target_spec_mean = torch.stack(real_means).mean(dim=0).detach()
    target_spec_std = torch.stack(real_stds).mean(dim=0).detach()

    # 3. Prepare diverse training texts (use synth manifest texts when available)
    if synth_items:
        train_texts = [x["text"] for x in synth_items]
    else:
        train_texts = [
            "That was fun! Rematch? I love a good challenge and a great adventure.",
            "Good morning! I hope you had a restful night and are ready for today.",
            "Honestly, I couldn't believe how bright the stars looked from the hill.",
            "Sure thing, just give me a minute and I'll be right there with you.",
            "Keep steady breathing, relax your shoulders, and take your time.",
            "What a lovely surprise! I wasn't expecting to hear from you until Friday.",
        ]

    print(f"Pre-phonemizing {len(train_texts)} training utterances...")
    train_ids = []
    for txt in train_texts:
        try:
            ids = text_to_ids(model, pipeline, txt)
            if ids.shape[1] >= 8:
                train_ids.append((txt, ids))
        except Exception as exc:
            print(f"  skipped text ({exc}): {txt[:40]}")
    print(f"Ready with {len(train_ids)} utterances.")

    # 4. Initialize learnable style delta around base voicepack's mean style
    base_pack = pipeline.load_voice(args.base_voice).detach().cpu().float()  # [510, 1, 256]
    base_mean = base_pack.mean(dim=0).to(device)  # [1, 256]
    base_residual = (base_pack - base_pack.mean(dim=0, keepdim=True)).to(device)

    ref_delta = torch.zeros_like(base_mean, requires_grad=True)
    optimizer = torch.optim.AdamW([ref_delta], lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)

    eval_text = "That was fun! Rematch? I love a good challenge, and honestly I think we are just getting started."

    def build_pack(delta: torch.Tensor) -> torch.Tensor:
        return (base_residual + (base_mean + delta).unsqueeze(0)).detach().cpu()

    with torch.inference_mode():
        base_audio = synth_eval(pipeline, base_pack, eval_text)
        base_eval_sim = float(torch.dot(embed_waveform_diff(embedder, torch.from_numpy(base_audio).to(device)), target_emb).item())
    print(f"Base voice {args.base_voice} eval sim (vs real+synth target): {base_eval_sim:.4f}")

    best_sim = base_eval_sim
    best_delta = ref_delta.detach().clone()
    t0 = time.time()

    print(f"Starting {args.steps} AdamW gradient steps (lr={args.lr}, reg={args.reg_weight}, spec={args.spec_weight})...")
    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        _, ids = train_ids[(step - 1) % len(train_ids)]
        ref_s = base_mean + ref_delta

        with torch.backends.cudnn.flags(enabled=False):
            audio = kokoro_forward_diff(model, ids, ref_s, speed=1.0)
            if audio.numel() < 4000:
                continue

            emb = embed_waveform_diff(embedder, audio, KOKORO_SAMPLE_RATE)
            sim_loss = 1.0 - torch.dot(emb, target_emb)

            m_pred, s_pred = log_mel_stats(audio)
            spec_loss = F.l1_loss(m_pred, target_spec_mean) + 0.5 * F.l1_loss(s_pred, target_spec_std)

            reg_loss = (ref_delta ** 2).mean()
            loss = sim_loss + args.spec_weight * spec_loss + args.reg_weight * reg_loss

            loss.backward()
        torch.nn.utils.clip_grad_norm_([ref_delta], max_norm=2.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            eval_pack = build_pack(ref_delta)
            with torch.inference_mode():
                ev_wav = synth_eval(pipeline, eval_pack, eval_text)
                ev_t = torch.from_numpy(ev_wav).to(device)
                ev_emb = embed_waveform_diff(embedder, ev_t, KOKORO_SAMPLE_RATE)
                ev_real_sim = float(torch.dot(ev_emb, real_emb).item())
                ev_target_sim = float(torch.dot(ev_emb, target_emb).item())
            if ev_real_sim > best_sim:
                best_sim = ev_real_sim
                best_delta = ref_delta.detach().clone()
            print(
                f"  step {step:4d}/{args.steps} | loss={loss.item():.4f} "
                f"| sim_real={ev_real_sim:.4f} | sim_tgt={ev_target_sim:.4f} "
                f"| best_real={best_sim:.4f} | delta_norm={ref_delta.norm().item():.3f} "
                f"| {time.time() - t0:.1f}s"
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_pack = build_pack(best_delta)
    out_path = out_dir / f"{args.voice_id}.pt"
    torch.save(final_pack, str(out_path))
    print(f"\nSaved gradient-trained voicepack -> {out_path} (best real sim={best_sim:.4f})")

    preview_path = Path(args.preview_out) if args.preview_out else Path(args.real_dir) / f"preview_{args.voice_id}.wav"
    preview_wav = synth_eval(pipeline, final_pack, eval_text)
    sf.write(str(preview_path), preview_wav, KOKORO_SAMPLE_RATE, subtype="PCM_16")
    print(f"Saved preview audio -> {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
