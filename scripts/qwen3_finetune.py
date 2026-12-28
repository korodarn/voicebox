#!/usr/bin/env python3
"""Fine-tune Qwen3-TTS-12Hz-0.6B-Base into a baked-in single-speaker CustomVoice model.

Uses the cached Qwen3-TTS-12Hz-0.6B-Base snapshot + embedded speech_tokenizer,
trains with sdpa (no flash-attn required) and bf16 AdamW, bakes the speaker
embedding into talker.model.codec_embedding.weight[3000], and evaluates the
resulting checkpoint against real speaker reference clips with MECT-B2.

Example:
    backend/venv/bin/python scripts/qwen3_finetune.py \
        --synth-manifest samples/Francis_synth/manifest.jsonl \
        --ref-audio data/profiles/128a7cb7-01ac-4efa-bbc8-6ea3fa252c0a/db91d650-0e81-4770-be28-8462a2b9eb7f.wav \
        --ref-text "That was fun! Rematch? Should I splash some water on you? It'll cool you off. I love a good scavenger hunt. Love Spike! Don't forget to strad!" \
        --real-dir samples/Francis \
        --speaker-name francis \
        --out-dir data/finetunes/qwen3_0.6b_francis
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
VENDOR_DIR = REPO_ROOT / "backend" / "vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from qwen3_ft_dataset import TTSDataset
from qwen_tts import Qwen3TTSTokenizer
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

DEFAULT_BASE_MODEL = (
    "/home/korodarn/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/"
    "snapshots/5d83992436eae1d760afd27aff78a71d676296fc"
)


def load_mono_24k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 24000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=24000).astype(np.float32)
    return wav


def embed_waveform(embedder, wav: np.ndarray, sr: int = 24000) -> np.ndarray:
    wav_t = torch.from_numpy(np.asarray(wav, dtype=np.float32)).unsqueeze(0)
    with torch.inference_mode():
        emb = embedder(wav_t, sr)
    emb_np = emb.detach().cpu().float().numpy().reshape(-1)
    return emb_np / (np.linalg.norm(emb_np) + 1e-8)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-TTS-12Hz-0.6B-Base")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--synth-manifest", required=True)
    parser.add_argument("--ref-audio", required=True)
    parser.add_argument("--ref-text", required=True)
    parser.add_argument("--real-dir", required=True)
    parser.add_argument("--speaker-name", default="francis")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-out", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    base_dir = Path(args.base_model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Ensure 24 kHz mono copy of reference audio for consistent speaker conditioning
    ref_24k = out_dir / "ref_24k.wav"
    sf.write(str(ref_24k), load_mono_24k(Path(args.ref_audio)), 24000, subtype="PCM_16")

    # 2. Build raw JSONL from synthetic manifest (+ real reference clip repeated once as anchor)
    raw_items = [{"audio": str(ref_24k), "text": args.ref_text, "ref_audio": str(ref_24k)}]
    with Path(args.synth_manifest).open("r", encoding="utf-8") as mf:
        for line in mf:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("keep", True):
                raw_items.append(
                    {"audio": item["path"], "text": item["text"], "ref_audio": str(ref_24k)}
                )
    print(f"Prepared {len(raw_items)} training items (1 real anchor + {len(raw_items) - 1} Breeze synth).")

    # 3. Encode 12Hz audio codes using embedded speech_tokenizer
    tok_dir = base_dir / "speech_tokenizer"
    print(f"Encoding 12Hz audio codes via {tok_dir}...")
    tokenizer_12hz = Qwen3TTSTokenizer.from_pretrained(str(tok_dir), device_map=str(device))
    audio_paths = [x["audio"] for x in raw_items]
    enc_res = tokenizer_12hz.encode(audio_paths)
    for code, item in zip(enc_res.audio_codes, raw_items):
        item["audio_codes"] = code.cpu().tolist()
    del tokenizer_12hz
    torch.cuda.empty_cache()

    codes_jsonl = out_dir / "train_with_codes.jsonl"
    with codes_jsonl.open("w", encoding="utf-8") as f:
        for item in raw_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 4. Load base model in bf16 with sdpa (no flash-attn required)
    print(f"Loading Qwen3-TTS-12Hz-0.6B-Base from {base_dir}...")
    qwen3tts = Qwen3TTSModel.from_pretrained(
        str(base_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    qwen3tts.model.to(device)
    config = AutoConfig.from_pretrained(str(base_dir))

    dataset = TTSDataset(raw_items, qwen3tts.processor, config)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate_fn)

    model = qwen3tts.model
    model.train()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    target_speaker_embedding = None
    t0 = time.time()
    print(f"Training for {args.epochs} epochs (batch={args.batch_size}, accum={args.grad_accum}, lr={args.lr})...")
    for epoch in range(1, args.epochs + 1):
        epoch_losses = []
        optimizer.zero_grad()
        for step, batch in enumerate(loader, start=1):
            input_ids = batch["input_ids"].to(device)
            codec_ids = batch["codec_ids"].to(device)
            ref_mels = batch["ref_mels"].to(device=device, dtype=model.dtype)
            text_embedding_mask = batch["text_embedding_mask"].to(device)
            codec_embedding_mask = batch["codec_embedding_mask"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            codec_0_labels = batch["codec_0_labels"].to(device)
            codec_mask = batch["codec_mask"].to(device)

            with torch.no_grad():
                speaker_embedding = model.speaker_encoder(ref_mels).detach()
                if target_speaker_embedding is None:
                    target_speaker_embedding = speaker_embedding[0].detach().clone()

            input_text_ids = input_ids[:, :, 0]
            input_codec_ids = input_ids[:, :, 1]

            input_text_embedding = model.talker.text_projection(
                model.talker.model.text_embedding(input_text_ids)
            ) * text_embedding_mask
            input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
            input_codec_embedding[:, 6, :] = speaker_embedding

            input_embeddings = input_text_embedding + input_codec_embedding
            for i in range(1, 16):
                codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                input_embeddings = input_embeddings + codec_i_embedding

            outputs = model.talker(
                inputs_embeds=input_embeddings[:, :-1, :],
                attention_mask=attention_mask[:, :-1],
                labels=codec_0_labels[:, 1:],
                output_hidden_states=True,
            )

            hidden_states = outputs.hidden_states[0][-1]
            talker_hidden_states = hidden_states[codec_mask[:, :-1]]
            talker_codec_ids = codec_ids[codec_mask]

            _, sub_talker_loss = model.talker.forward_sub_talker_finetune(
                talker_codec_ids, talker_hidden_states
            )
            loss = (outputs.loss + 0.3 * sub_talker_loss) / args.grad_accum
            loss.backward()
            epoch_losses.append(float(loss.item() * args.grad_accum))

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        print(f"  epoch {epoch}/{args.epochs} | mean_loss={np.mean(epoch_losses):.4f} | elapsed={time.time() - t0:.1f}s")

    # 5. Save baked-in CustomVoice checkpoint (spk_id = {speaker_name: 3000})
    print(f"Saving fine-tuned CustomVoice checkpoint -> {out_dir}")
    for entry in base_dir.iterdir():
        dst = out_dir / entry.name
        if entry.name == "model.safetensors":
            continue
        if entry.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(entry, dst, symlinks=False)
        else:
            shutil.copyfile(entry, dst)

    cfg_path = out_dir / "config.json"
    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_dict["tts_model_type"] = "custom_voice"
    talker_cfg = cfg_dict.get("talker_config", {})
    talker_cfg["spk_id"] = {args.speaker_name: 3000}
    talker_cfg["spk_is_dialect"] = {args.speaker_name: False}
    cfg_dict["talker_config"] = talker_cfg
    cfg_path.write_text(json.dumps(cfg_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    state_dict = {k: v.detach().to("cpu") for k, v in model.state_dict().items()}
    for k in [k for k in state_dict if k.startswith("speaker_encoder")]:
        del state_dict[k]
    w = state_dict["talker.model.codec_embedding.weight"]
    state_dict["talker.model.codec_embedding.weight"][3000] = target_speaker_embedding.to(w.device, w.dtype)
    save_file(state_dict, str(out_dir / "model.safetensors"))

    del model, qwen3tts, optimizer
    torch.cuda.empty_cache()

    # 6. Evaluate preview audio & MECT-B2 speaker similarity against real samples
    print("Evaluating fine-tuned checkpoint...")
    ft_model = Qwen3TTSModel.from_pretrained(
        str(out_dir),
        device_map=str(device),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    eval_text = "That was fun! Rematch? I love a good challenge, and honestly I think we are just getting started."
    t_gen = time.time()
    wavs, sr = ft_model.generate_custom_voice(
        text=eval_text,
        language="English",
        speaker=args.speaker_name,
    )
    gen_dur = time.time() - t_gen
    audio = np.asarray(wavs[0], dtype=np.float32).squeeze()
    audio_dur = len(audio) / sr
    preview_path = Path(args.preview_out) if args.preview_out else Path(args.real_dir) / f"preview_qwen3_0.6b_{args.speaker_name}_ft.wav"
    sf.write(str(preview_path), audio, sr, subtype="PCM_16")
    del ft_model
    torch.cuda.empty_cache()

    from zonos3.models.speaker_cloning import create_speaker_embedder

    embedder = create_speaker_embedder("ownmect_s2", 192, device=str(device))
    real_files = sorted(
        p for p in Path(args.real_dir).iterdir()
        if p.is_file() and p.suffix.lower() in (".wav", ".mp3", ".flac", ".ogg")
        and not p.name.startswith("preview_")
    )
    real_embs = [embed_waveform(embedder, load_mono_24k(p), 24000) for p in real_files]
    target_emb = np.mean(real_embs, axis=0)
    target_emb = target_emb / (np.linalg.norm(target_emb) + 1e-8)
    sim = float(np.dot(embed_waveform(embedder, audio, sr), target_emb))
    print(f"Preview saved -> {preview_path}")
    print(f"Eval: audio_dur={audio_dur:.2f}s, gen_time={gen_dur:.2f}s (RTF={gen_dur/max(audio_dur,1e-3):.2f}), MECT-B2 sim_real={sim:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
