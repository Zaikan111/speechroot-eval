#!/usr/bin/env python3
"""
scripts/make_voice.py

Build a voice clone conditioning directory from a folder of WAV files.
Matches production _do_clone embedding pipeline exactly (server.py:469-512):
  - Per-clip speaker embedding via model.ve.embeds_from_wavs at S3_SR (16kHz)
  - np.mean across all clip embeddings -> averaged_embedding.pt
  - best_clip.wav: selected clip closest to 10s duration
  - reference.wav: all selected clips concatenated at 24kHz with 0.3s gaps

Do NOT concatenate clips before embedding — production embeds per-clip then
averages (server.py:481-488). Embedding a concatenation would give a different
(and worse) result, biased toward the acoustic content of the long concatenation
rather than the speaker identity averaged across clips.

Output: /mnt/data/voices/{user_id}/
  - averaged_embedding.pt  (torch tensor, shape (1, 256))
  - best_clip.wav          (24kHz mono, clip closest to 10s)
  - reference.wav          (24kHz mono, all clips concatenated, fallback)

Run:
    # All clips, no duration limit:
    python3 scripts/make_voice.py --input_folder data/raw/84 --user_id spk84_full

    # Limit enrollment to first 60 seconds of audio:
    python3 scripts/make_voice.py --input_folder data/raw/84 --user_id spk84_60s \\
        --max_seconds 60
"""

import argparse
import shutil
import time
from pathlib import Path

import librosa
import numpy as np
import torch
import torchaudio

from chatterbox.tts import ChatterboxTTS
from chatterbox.models.s3tokenizer import S3_SR  # 16 000 Hz

VOICES_DIR  = Path("/mnt/data/voices")
SAMPLE_RATE = 24_000                                               # server.py:59
SILENCE_03S = np.zeros(int(SAMPLE_RATE * 0.3), dtype=np.float32)  # server.py:61


def parse_args():
    p = argparse.ArgumentParser(
        description="Build split-conditioning voice artifacts from local WAV files."
    )
    p.add_argument("--input_folder", required=True,
                   help="Folder of WAV files (24kHz mono recommended)")
    p.add_argument("--user_id",      required=True,
                   help="Voice ID; artifacts written to /mnt/data/voices/{user_id}/")
    p.add_argument("--max_seconds",  type=float, default=None,
                   help="If set, take clips in sorted order until cumulative "
                        "duration reaches this many seconds")
    return p.parse_args()


def get_duration(wav_path: Path) -> float:
    info = torchaudio.info(str(wav_path))
    return info.num_frames / info.sample_rate


def select_clips(wav_files: list[Path], max_seconds: float | None
                 ) -> tuple[list[Path], list[float]]:
    """Take clips in sorted order up to max_seconds cumulative duration."""
    selected: list[Path]  = []
    durations: list[float] = []
    cumulative = 0.0

    for wav_path in sorted(wav_files):
        dur = get_duration(wav_path)
        selected.append(wav_path)
        durations.append(dur)
        cumulative += dur
        if max_seconds is not None and cumulative >= max_seconds:
            break  # we've hit the requested enrollment budget

    return selected, durations


def build_reference_wav(wav_paths: list[Path]) -> np.ndarray:
    """Concatenate WAVs with 0.3s silence between clips.
    Mirror of _build_reference_wav (server.py:327-337).
    """
    chunks: list[np.ndarray] = []
    for i, wav_path in enumerate(wav_paths):
        waveform, sr = torchaudio.load(str(wav_path))
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        chunks.append(waveform.numpy().flatten().astype(np.float32))
        if i < len(wav_paths) - 1:
            chunks.append(SILENCE_03S.copy())               # server.py:336
    return np.concatenate(chunks)


def main() -> None:
    args   = parse_args()
    in_dir = Path(args.input_folder).resolve()
    voice_dir = VOICES_DIR / args.user_id

    if not in_dir.exists():
        raise FileNotFoundError(f"Input folder not found: {in_dir}")

    wav_files = sorted(in_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV files in {in_dir}")

    voice_dir.mkdir(parents=True, exist_ok=True)

    # ── Clip selection ────────────────────────────────────────────────────────
    selected, durations = select_clips(wav_files, args.max_seconds)
    total_dur = sum(durations)
    print(f"Selected {len(selected)} clips, {total_dur:.1f}s total")
    for p, d in zip(selected, durations):
        print(f"  {p.name}: {d:.1f}s")

    # ── Model load ────────────────────────────────────────────────────────────
    print("\nLoading ChatterboxTTS on CUDA...")
    t0 = time.perf_counter()
    model = ChatterboxTTS.from_pretrained(device="cuda")
    model_load_ms = (time.perf_counter() - t0) * 1000
    print(f"  model_load_ms: {model_load_ms:.0f}")

    # ── Per-clip embedding (mirror server.py:469-488) ─────────────────────────
    # Load each to 16kHz (librosa resamples from any input rate automatically)
    print("\nExtracting per-clip speaker embeddings...")
    t1 = time.perf_counter()

    wav_16k_list: list[np.ndarray] = []
    for wav_path in selected:
        wav_16k, _ = librosa.load(str(wav_path), sr=S3_SR)  # server.py:475
        wav_16k_list.append(wav_16k)

    # Embed each clip individually, then average — DO NOT embed the concatenation.
    # server.py:480-488
    embeddings: list[np.ndarray] = []
    for i, wav_16k in enumerate(wav_16k_list):
        embed = model.ve.embeds_from_wavs([wav_16k], sample_rate=S3_SR)  # server.py:482
        embeddings.append(embed)
        print(f"  [{i+1}/{len(selected)}] {selected[i].name}: {durations[i]:.1f}s "
              f"embed={np.array(embed).shape}")

    avg_embed  = np.mean(embeddings, axis=0)    # server.py:485 — shape (1, 256)
    avg_tensor = torch.from_numpy(avg_embed)
    embed_ms   = (time.perf_counter() - t1) * 1000

    embed_path = voice_dir / "averaged_embedding.pt"
    torch.save(avg_tensor, str(embed_path))     # server.py:487-488
    print(f"\n  averaged shape : {avg_embed.shape}")
    print(f"  embed_ms       : {embed_ms:.0f}")
    print(f"  saved          : {embed_path}")

    # ── best_clip.wav: clip closest to 10s (server.py:492-493) ───────────────
    best_idx = min(range(len(selected)), key=lambda i: abs(durations[i] - 10.0))
    best_dst = voice_dir / "best_clip.wav"
    shutil.copy2(str(selected[best_idx]), str(best_dst))
    print(f"\n  best_clip.wav  : {selected[best_idx].name} "
          f"({durations[best_idx]:.1f}s) -> {best_dst}")

    # ── reference.wav: full concatenation (server.py:503-512) ────────────────
    reference = build_reference_wav(selected)
    ref_path  = voice_dir / "reference.wav"
    torchaudio.save(
        str(ref_path),
        torch.from_numpy(reference).unsqueeze(0),
        SAMPLE_RATE,
    )
    print(f"  reference.wav  : {len(reference)/SAMPLE_RATE:.1f}s -> {ref_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n=== Voice {args.user_id!r} ready ===")
    print(f"  Directory      : {voice_dir}")
    print(f"  model_load_ms  : {model_load_ms:.0f}")
    print(f"  embed_ms       : {embed_ms:.0f}  ({len(selected)} clips)")
    print(f"  Files written  :")
    for fname in ("averaged_embedding.pt", "best_clip.wav", "reference.wav"):
        p = voice_dir / fname
        print(f"    {fname}: {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
