#!/usr/bin/env python3
"""Fine-tune Kokoro-82M acoustic decoder + F0/N predictor weights for one speaker.

Unlike style-vector-only optimization (which plateaus ~0.43 MECT-B2 sim on Francis),
this script unfreezes Kokoro's acoustic decoder and F0/N predictor while keeping the
BERT / text_encoder / duration predictor frozen so pronunciation and pacing stay crisp.

Saves:
  - <out-dir>/kokoro_francis.pth  (full KModel state_dict, drop-in for KModel.load_state_dict)
  - <voice-out-dir>/<voice_id>.pt (companion optimized [510, 1, 256] voicepack)
  - <real-dir>/preview_<voice_id>.wav

Example:
    backend/venv/bin/python scripts/kokoro_finetune_weights.py \
        --real-dir samples/Francis \
        --synth-manifest samples/Francis_synth/manifest.jsonl \
        --voice-id af_francis_ft \
        --out-dir data/finetunes/kokoro_francis_ft \
        --steps 300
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
    wav_1d = wav_t.reshape(-1)
    if sr != embedder.sample_rate:
        import torchaudio

        wav_1d = torchaudio.functional.resample(wav_1d, sr, embedder.sample_rate)
    feats = embedder.fbank(wav_1d.float())[None].transpose(1, 2)  # (1, mel, T')
    emb = embedder.model(feats).to(torch.float32).reshape(-1)
    return F.normalize(emb, dim=0)


def multi_res_spec_stats(wav_t: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if wav_t.ndim == 2:
        wav_t = wav_t.squeeze(0)
    stats = []
    for n_fft, hop in ((512, 128), (1024, 256), (2048, 512)):
        window = torch.hann_window(n_fft, device=wav_t.device, dtype=wav_t.dtype)
        spec = torch.stft(wav_t, n_fft=n_fft, hop_length=hop, window=window, return_complex=True)
        mag = torch.log(spec.abs().clamp(min=1e-5))
        stats.append((mag.mean(dim=-1), mag.std(dim=-1)))
    return stats


def kokoro_forward_diff(model, input_ids: torch.Tensor, ref_s: torch.Tensor, speed: float = 1.0) -> torch.Tensor:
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
    parser = argparse.ArgumentParser(description="Fine-tune Kokoro-82M decoder + predictor weights")
    parser.add_argument("--real-dir", required=True)
    parser.add_argument("--synth-manifest", required=True)
    parser.add_argument("--voice-id", default="af_francis_ft")
    parser.add_argument("--base-voice", default="af_jessica")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "finetunes" / "kokoro_francis_ft"))
    parser.add_argument("--voice-out-dir", default=str(REPO_ROOT / "data" / "kokoro_voices"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr-model", type=float, default=6e-5)
    parser.add_argument("--lr-style", type=float, default=0.02)
    parser.add_argument("--spec-weight", type=float, default=0.10)
    parser.add_argument("--anchor-weight", type=float, default=2.0)
    parser.add_argument("--real-weight", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    from kokoro import KModel, KPipeline
    from zonos3.models.speaker_cloning import create_speaker_embedder

    print(f"Loading MECT-B2 embedder & Kokoro-82M on {device}...")
    embedder = create_speaker_embedder("ownmect_s2", 192, device=args.device).eval()
    for p in embedder.parameters():
        p.requires_grad_(False)

    model = KModel(repo_id=KOKORO_HF_REPO).to(args.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Unfreeze acoustic decoder + F0/N predictor (keep BERT/text_encoder/duration frozen!)
    trainable_params = []
    anchor_pairs = []
    for mod in (model.decoder, model.predictor.F0, model.predictor.N, model.predictor.F0_proj, model.predictor.N_proj):
        for p in mod.parameters():
            p.requires_grad_(True)
            trainable_params.append(p)
            anchor_pairs.append((p, p.detach().clone()))

    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable Kokoro weights: {n_trainable/1e6:.2f}M / {n_total/1e6:.2f}M ({100*n_trainable/n_total:.1f}%)")

    pipeline = KPipeline(lang_code="a", repo_id=KOKORO_HF_REPO, model=model)

    # 1. Target embeddings & multi-res STFT stats from real + Breeze synth clips
    real_files = sorted(
        p for p in Path(args.real_dir).iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg")
        and not p.name.startswith("preview_")
    )
    real_embs = []
    all_means = [[] for _ in range(3)]
    all_stds = [[] for _ in range(3)]
    with torch.no_grad():
        for p in real_files:
            wt = torch.from_numpy(load_audio_mono(p)).to(device)
            real_embs.append(embed_waveform_diff(embedder, wt))
            for i, (m, s) in enumerate(multi_res_spec_stats(wt)):
                all_means[i].append(m)
                all_stds[i].append(s)
    real_emb = F.normalize(torch.stack(real_embs).mean(dim=0), dim=0)

    synth_items = []
    synth_embs = []
    with Path(args.synth_manifest).open("r", encoding="utf-8") as mf:
        for line in mf:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("keep", True):
                synth_items.append(item)
    with torch.no_grad():
        for item in synth_items:
            wt = torch.from_numpy(load_audio_mono(Path(item["path"]))).to(device)
            synth_embs.append(embed_waveform_diff(embedder, wt))
            for i, (m, s) in enumerate(multi_res_spec_stats(wt)):
                all_means[i].append(m)
                all_stds[i].append(s)

    synth_emb = F.normalize(torch.stack(synth_embs).mean(dim=0), dim=0)
    target_emb = F.normalize(args.real_weight * real_emb + (1.0 - args.real_weight) * synth_emb, dim=0)
    target_specs = [
        (torch.stack(all_means[i]).mean(dim=0).detach(), torch.stack(all_stds[i]).mean(dim=0).detach())
        for i in range(3)
    ]

    train_ids = []
    for item in synth_items:
        try:
            ids = text_to_ids(model, pipeline, item["text"])
            if ids.shape[1] >= 8:
                train_ids.append((item["text"], ids))
        except Exception:
            pass
    print(f"Loaded {len(real_files)} real + {len(synth_items)} Breeze synth clips ({len(train_ids)} train utterances).")

    # 2. Initialize style vector from base voicepack
    base_pack = pipeline.load_voice(args.base_voice).detach().cpu().float()
    base_mean = base_pack.mean(dim=0).to(device)
    base_residual = (base_pack - base_pack.mean(dim=0, keepdim=True)).to(device)
    ref_delta = torch.zeros_like(base_mean, requires_grad=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": trainable_params, "lr": args.lr_model, "weight_decay": 1e-4},
            {"params": [ref_delta], "lr": args.lr_style, "weight_decay": 0.0},
        ]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-6)

    eval_text = "That was fun! Rematch? I love a good challenge, and honestly I think we are just getting started."
    heldout_text = "Good morning! Everything is lined up and ready to go whenever you want to start."

    def build_pack(delta: torch.Tensor) -> torch.Tensor:
        return (base_residual + (base_mean + delta).unsqueeze(0)).detach().cpu()

    best_sim = -1.0
    best_state = None
    best_delta = ref_delta.detach().clone()
    t0 = time.time()

    print(f"Running {args.steps} joint weight + style steps (lr_model={args.lr_model}, lr_style={args.lr_style})...")
    for step in range(1, args.steps + 1):
        optimizer.zero_grad()
        _, ids = train_ids[(step - 1) % len(train_ids)]
        ref_s = base_mean + ref_delta

        with torch.backends.cudnn.flags(enabled=False):
            audio = kokoro_forward_diff(model, ids, ref_s, speed=1.0)
            if audio.numel() < 4000:
                continue

            emb = embed_waveform_diff(embedder, audio)
            sim_loss = 1.0 - torch.dot(emb, target_emb)

            pred_specs = multi_res_spec_stats(audio)
            spec_loss = sum(
                F.l1_loss(pm, tm) + 0.5 * F.l1_loss(ps, ts)
                for (pm, ps), (tm, ts) in zip(pred_specs, target_specs)
            ) / 3.0

            anchor_loss = torch.zeros((), device=device)
            for p, p0 in anchor_pairs:
                anchor_loss = anchor_loss + ((p - p0) ** 2).mean()
            anchor_loss = anchor_loss / max(1, len(anchor_pairs))

            loss = sim_loss + args.spec_weight * spec_loss + args.anchor_weight * anchor_loss
            loss.backward()

        torch.nn.utils.clip_grad_norm_(trainable_params + [ref_delta], max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 25 == 0 or step == args.steps:
            eval_pack = build_pack(ref_delta)
            with torch.inference_mode():
                ev1 = synth_eval(pipeline, eval_pack, eval_text)
                ev2 = synth_eval(pipeline, eval_pack, heldout_text)
                s1 = float(torch.dot(embed_waveform_diff(embedder, torch.from_numpy(ev1).to(device)), real_emb).item())
                s2 = float(torch.dot(embed_waveform_diff(embedder, torch.from_numpy(ev2).to(device)), real_emb).item())
                avg_sim = 0.5 * (s1 + s2)
            if avg_sim > best_sim:
                best_sim = avg_sim
                best_delta = ref_delta.detach().clone()
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  step {step:4d}/{args.steps} | loss={loss.item():.4f} "
                f"| sim_eval={s1:.4f} | sim_held={s2:.4f} | avg={avg_sim:.4f} "
                f"| best={best_sim:.4f} | {time.time() - t0:.1f}s"
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "kokoro_francis.pth"
    assert best_state is not None
    torch.save(best_state, str(ckpt_path))
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    voice_out_dir = Path(args.voice_out_dir)
    voice_out_dir.mkdir(parents=True, exist_ok=True)
    final_pack = build_pack(best_delta)
    voice_path = voice_out_dir / f"{args.voice_id}.pt"
    torch.save(final_pack, str(voice_path))

    preview_path = Path(args.real_dir) / f"preview_{args.voice_id}.wav"
    preview_wav = synth_eval(pipeline, final_pack, eval_text)
    sf.write(str(preview_path), preview_wav, KOKORO_SAMPLE_RATE, subtype="PCM_16")

    print(f"\nSaved Kokoro fine-tuned checkpoint -> {ckpt_path} (best avg real sim={best_sim:.4f})")
    print(f"Saved companion voicepack -> {voice_path}")
    print(f"Saved preview audio -> {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
