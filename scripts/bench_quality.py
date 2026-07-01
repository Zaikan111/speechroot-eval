"""
scripts/bench_quality.py

Quality benchmark: how does TTS clone quality degrade with
  (a) less enrollment audio  — quantity variants: max_seconds in [10, 30, 60, 120]
  (b) noisy enrollment audio — noise variants: SNR in [20, 10, 5] dB

All synthesis: ChatterboxTurboTTS via synth_lib_turbo (Turbo default params).
All metrics  : metrics.py (speaker_similarity, mel_cepstral_distortion, utmos).

Usage
-----
    python3 scripts/bench_quality.py \\
        --speaker_input_folder data/raw/1673 \\
        --speaker_id spk1673

Held-out ground truth
---------------------
    sorted(all_clips)[-1] — the last clip in filename order.
    NEVER enrolled in any variant. Used as the reference wav for
    speaker_similarity and mel_cepstral_distortion in every row.

Quantity variants
-----------------
    For max_seconds in [10, 30, 60, 120]:
        Take clips from enrollment_pool (sorted order) until cumulative
        duration >= max_seconds.  Identical to make_voice.py select_clips().
        Voice artifacts → /mnt/data/voices/{speaker_id}_q{max_seconds}/

Noise variants
--------------
    For snr_db in [20, 10, 5]:
        Take ALL enrollment clips, add white Gaussian noise at target SNR
        BEFORE embedding and before writing best_clip.wav.
        Voice artifacts → /mnt/data/voices/{speaker_id}_snr{snr_db}/

SNR formula
-----------
    SNR (dB) = 20 * log10( RMS(signal) / RMS(noise) )
    Solving for noise amplitude given target SNR_dB:

        sigma = RMS(signal) / 10^(SNR_dB / 20)

    where  RMS(x) = sqrt( mean(x ** 2) )

    Noise sampled from N(0, sigma^2), then added and clipped:

        noisy = clip(signal + noise, -1.0, 1.0)

    Fixed RNG seed (42) so every run is reproducible.

Output
------
    out/quality_turbo_{speaker_id}.csv
    Columns: speaker, condition, variant_type, n_clips, actual_secs,
             sentence_id, similarity, mcd, utmos, infer_ms
"""

import argparse
import csv
import shutil
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio

REPO_ROOT = Path(__file__).resolve().parent.parent
_scripts = str(REPO_ROOT / "scripts")
if _scripts not in sys.path:
    sys.path.insert(0, _scripts)

from synth_lib_turbo import (
    load_model, set_conditioning, synthesize,
    VOICES_DIR, SAMPLE_RATE,
)
from chatterbox.models.s3tokenizer import S3_SR
import metrics as _m

QUALITY_SENTENCES_N = 6       # first N medium sentences used per variant
QUANTITY_VARIANTS   = [10, 30, 60, 120]   # max enrollment seconds
NOISE_VARIANTS      = [20, 10, 5]         # SNR in dB

SILENCE_03S = np.zeros(int(SAMPLE_RATE * 0.3), dtype=np.float32)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--speaker_input_folder", required=True,
                   help="Folder of 24 kHz mono WAV clips")
    p.add_argument("--speaker_id", required=True,
                   help="Base ID string, e.g. spk1673")
    return p.parse_args()


# ── Sentence loading ──────────────────────────────────────────────────────────

import json

def load_medium_sentences(n: int) -> list[dict]:
    path = REPO_ROOT / "data" / "sentences.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    medium = [s for s in data["sentences"] if s["bucket"] == "medium"]
    return medium[:n]


# ── Clip utilities ─────────────────────────────────────────────────────────────

def clip_duration(wav_path: Path) -> float:
    info = torchaudio.info(str(wav_path))
    return info.num_frames / info.sample_rate


def select_by_seconds(
    clips: list[Path], durs: list[float], max_secs: float
) -> tuple[list[Path], list[float]]:
    """
    Take clips in sorted order until cumulative duration >= max_secs.
    Mirrors make_voice.py select_clips() exactly: the clip that pushes
    cumulative over the threshold is INCLUDED (same break-after-append logic).
    """
    sel_clips: list[Path]  = []
    sel_durs:  list[float] = []
    cumulative = 0.0
    for clip, dur in zip(clips, durs):
        sel_clips.append(clip)
        sel_durs.append(dur)
        cumulative += dur
        if cumulative >= max_secs:
            break
    return sel_clips, sel_durs


# ── Noise ─────────────────────────────────────────────────────────────────────

def add_noise_at_snr(
    wav: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Add white Gaussian noise to achieve a target signal-to-noise ratio.

    SNR formula (amplitude form of the power definition):

        SNR_dB = 20 * log10( RMS(signal) / RMS(noise) )

    Solving for the noise standard deviation:

        sigma = RMS(signal) / 10^(SNR_dB / 20)
        where RMS(x) = sqrt( mean(x ** 2) )

    Noise is drawn from N(0, sigma^2) and added sample-by-sample:

        noisy = clip(signal + noise, -1.0, 1.0)

    The clip prevents integer overflow when the result is saved as PCM.

    Parameters
    ----------
    wav    : float32 array at any sample rate, expected range [-1, 1]
    snr_db : target SNR in dB  (20 dB = light noise, 10 = moderate, 5 = heavy)
    rng    : seeded Generator (use a fixed seed for reproducibility)

    Returns
    -------
    float32 array, same length as wav, clipped to [-1, 1]
    """
    rms_signal = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    if rms_signal < 1e-8:
        return wav.copy()
    sigma = rms_signal / (10.0 ** (snr_db / 20.0))
    noise = rng.standard_normal(len(wav)).astype(np.float32) * np.float32(sigma)
    return np.clip(wav.astype(np.float32) + noise, -1.0, 1.0)


# ── Voice enrollment (inline port of make_voice.py) ───────────────────────────

def _embed_clips(model, wavs_24k: list[np.ndarray]) -> np.ndarray:
    """
    Per-clip speaker embedding → mean.
    Mirrors server.py:480-488 and make_voice.py:142-148.
    Each clip is resampled from SAMPLE_RATE (24 kHz) to S3_SR (16 kHz)
    before embedding. Clips are embedded individually; NEVER concatenated
    first — concatenation biases toward acoustic content rather than identity.
    """
    embeddings: list[np.ndarray] = []
    for wav_24k in wavs_24k:
        wav_16k = librosa.resample(wav_24k, orig_sr=SAMPLE_RATE, target_sr=S3_SR)
        embed = model.ve.embeds_from_wavs([wav_16k], sample_rate=S3_SR)
        embeddings.append(embed)
    return np.mean(embeddings, axis=0)  # shape (1, 256)


def build_voice(
    model,
    enroll_clips: list[Path],
    enroll_durs:  list[float],
    variant_id:   str,
    noisy_wavs:   list[np.ndarray] | None = None,
) -> None:
    """
    Build split-conditioning artifacts for one benchmark variant.

    Files written to VOICES_DIR / variant_id:
      averaged_embedding.pt  — mean speaker embedding across enrollment clips
      best_clip.wav          — clip closest to 10 s (for acoustic conditioning)
      reference.wav          — full concatenation with 0.3 s gaps (fallback)

    Parameters
    ----------
    enroll_clips : clip paths already excluding the held-out clip
    enroll_durs  : durations corresponding to enroll_clips (seconds)
    variant_id   : directory name, e.g. "spk1673_q30" or "spk1673_snr10"
    noisy_wavs   : if provided, use these float32 arrays (already at SAMPLE_RATE)
                   instead of loading clips from disk.  Must be 1:1 with enroll_clips.
                   Used for noise variants.
    """
    voice_dir = VOICES_DIR / variant_id
    voice_dir.mkdir(parents=True, exist_ok=True)

    # Load 24 kHz audio (from disk or use pre-built noisy arrays)
    if noisy_wavs is not None:
        wavs_24k = noisy_wavs
    else:
        wavs_24k = []
        for clip_path in enroll_clips:
            wav, _ = librosa.load(str(clip_path), sr=SAMPLE_RATE, mono=True)
            wavs_24k.append(wav)

    # Speaker embeddings: per-clip → average
    avg_embed  = _embed_clips(model, wavs_24k)
    avg_tensor = torch.from_numpy(avg_embed)
    torch.save(avg_tensor, str(voice_dir / "averaged_embedding.pt"))

    # best_clip.wav: clip closest to 10 s (server.py:492-493)
    best_idx = min(range(len(enroll_clips)), key=lambda i: abs(enroll_durs[i] - 10.0))
    best_dst  = voice_dir / "best_clip.wav"
    if noisy_wavs is not None:
        sf.write(str(best_dst), noisy_wavs[best_idx], SAMPLE_RATE, subtype="PCM_16")
    else:
        shutil.copy2(str(enroll_clips[best_idx]), str(best_dst))

    # reference.wav: full concatenation with 0.3 s gaps
    ref_chunks: list[np.ndarray] = []
    for i, wav_24k in enumerate(wavs_24k):
        ref_chunks.append(wav_24k)
        if i < len(wavs_24k) - 1:
            ref_chunks.append(SILENCE_03S.copy())
    reference = np.concatenate(ref_chunks)
    torchaudio.save(
        str(voice_dir / "reference.wav"),
        torch.from_numpy(reference).unsqueeze(0),
        SAMPLE_RATE,
        encoding="PCM_S",
        bits_per_sample=16,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args       = parse_args()
    speaker_dir = Path(args.speaker_input_folder).resolve()
    speaker_id  = args.speaker_id

    out_dir = REPO_ROOT / "out"
    out_dir.mkdir(exist_ok=True)
    out_csv  = out_dir / f"quality_turbo_{speaker_id}.csv"
    tmp_dir  = out_dir / "tmp_quality_wavs"
    tmp_dir.mkdir(exist_ok=True)

    # ── Clip inventory ────────────────────────────────────────────────────────
    all_clips = sorted(speaker_dir.glob("*.wav"))
    if len(all_clips) < 3:
        raise ValueError(f"Need ≥ 3 clips in {speaker_dir}, found {len(all_clips)}")
    all_durs = [clip_duration(p) for p in all_clips]

    # Held-out ground truth: last clip in filename order, NEVER enrolled
    held_out_clip = all_clips[-1]
    enroll_clips  = all_clips[:-1]
    enroll_durs   = all_durs[:-1]

    print(f"Speaker      : {speaker_id}")
    print(f"Total clips  : {len(all_clips)}  ({sum(all_durs):.1f} s)")
    print(f"Enrollment   : {len(enroll_clips)} clips  ({sum(enroll_durs):.1f} s)")
    print(f"Held-out GT  : {held_out_clip.name}  ({all_durs[-1]:.1f} s)")

    # ── Sentences ─────────────────────────────────────────────────────────────
    sentences = load_medium_sentences(QUALITY_SENTENCES_N)
    print(f"\nSentences    : {len(sentences)} medium")
    for s in sentences:
        print(f"  {s['id']}: {s['text'][:60]}")

    # ── Model (one load for all variants) ────────────────────────────────────
    print("\nLoading ChatterboxTurboTTS...")
    t0 = time.perf_counter()
    model = load_model()
    print(f"  model_load_ms: {(time.perf_counter()-t0)*1000:.0f}")

    # Pre-load UTMOS singleton so timing loop isn't disrupted by a 392 MB download
    print("\nPre-loading UTMOS predictor...")
    _m._load_utmos()

    rng  = np.random.default_rng(42)   # fixed seed → reproducible noise
    rows: list[dict] = []

    # ── Quantity variants ─────────────────────────────────────────────────────
    for max_secs in QUANTITY_VARIANTS:
        variant_id = f"{speaker_id}_q{max_secs}"
        sel_clips, sel_durs = select_by_seconds(enroll_clips, enroll_durs, max_secs)
        actual_secs = sum(sel_durs)
        n_clips     = len(sel_clips)

        print(f"\n[quantity] max={max_secs}s → {n_clips} clip(s)  {actual_secs:.1f}s actual")
        _bq = min(range(len(sel_clips)), key=lambda i: abs(sel_durs[i] - 10.0))
        print(f"  best_clip → {sel_clips[_bq].name}  ({sel_durs[_bq]:.1f}s, rank {_bq+1}/{n_clips})")
        build_voice(model, sel_clips, sel_durs, variant_id)
        set_conditioning(model, variant_id)

        for s in sentences:
            audio, sr, infer_ms, _ = synthesize(model, s["text"])
            synth_path = tmp_dir / f"{variant_id}_{s['id']}.wav"
            sf.write(str(synth_path), audio, sr, subtype="PCM_16")

            sim = _m.speaker_similarity(synth_path, held_out_clip, model)
            mcd = _m.mel_cepstral_distortion(synth_path, held_out_clip)
            mos = _m.utmos(synth_path)

            rows.append({
                "speaker"     : speaker_id,
                "condition"   : f"q{max_secs}",
                "variant_type": "quantity",
                "n_clips"     : n_clips,
                "actual_secs" : round(actual_secs, 1),
                "sentence_id" : s["id"],
                "similarity"  : round(sim, 4),
                "mcd"         : round(mcd, 4),
                "utmos"       : round(mos, 4),
                "infer_ms"    : round(infer_ms, 1),
            })
            print(f"  {s['id']:12s}  sim={sim:.3f}  mcd={mcd:.2f}  utmos={mos:.3f}")

    # ── Noise variants ────────────────────────────────────────────────────────
    for snr_db in NOISE_VARIANTS:
        variant_id = f"{speaker_id}_snr{snr_db}"
        n_clips    = len(enroll_clips)

        print(f"\n[noise] SNR={snr_db} dB → {n_clips} clip(s)  (all enrollment, noise added before embed)")

        # Add noise to every enrollment clip BEFORE any embedding
        noisy_wavs: list[np.ndarray] = []
        for clip_path in enroll_clips:
            wav, _ = librosa.load(str(clip_path), sr=SAMPLE_RATE, mono=True)
            noisy_wavs.append(add_noise_at_snr(wav, snr_db, rng))

        build_voice(model, enroll_clips, enroll_durs, variant_id, noisy_wavs=noisy_wavs)
        set_conditioning(model, variant_id)

        for s in sentences:
            audio, sr, infer_ms, _ = synthesize(model, s["text"])
            synth_path = tmp_dir / f"{variant_id}_{s['id']}.wav"
            sf.write(str(synth_path), audio, sr, subtype="PCM_16")

            sim = _m.speaker_similarity(synth_path, held_out_clip, model)
            mcd = _m.mel_cepstral_distortion(synth_path, held_out_clip)
            mos = _m.utmos(synth_path)

            rows.append({
                "speaker"     : speaker_id,
                "condition"   : f"snr{snr_db}",
                "variant_type": "noise",
                "n_clips"     : n_clips,
                "actual_secs" : round(sum(enroll_durs), 1),
                "sentence_id" : s["id"],
                "similarity"  : round(sim, 4),
                "mcd"         : round(mcd, 4),
                "utmos"       : round(mos, 4),
                "infer_ms"    : round(infer_ms, 1),
            })
            print(f"  {s['id']:12s}  sim={sim:.3f}  mcd={mcd:.2f}  utmos={mos:.3f}")

    # ── CSV output ────────────────────────────────────────────────────────────
    fieldnames = ["speaker", "condition", "variant_type", "n_clips", "actual_secs",
                  "sentence_id", "similarity", "mcd", "utmos", "infer_ms"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows → {out_csv}")

    # ── Summary table ─────────────────────────────────────────────────────────
    import statistics
    print("\n=== Quality Summary (mean across 6 sentences) ===")
    print(f"  {'condition':10s}  {'type':8s}  {'sim':>7s}  {'mcd':>7s}  {'utmos':>7s}")
    print(f"  {'-'*10}  {'-'*8}  {'-'*7}  {'-'*7}  {'-'*7}")
    all_conditions = (
        [(f"q{s}", "quantity") for s in QUANTITY_VARIANTS] +
        [(f"snr{s}", "noise") for s in NOISE_VARIANTS]
    )
    for cond, vtype in all_conditions:
        cr = [r for r in rows if r["condition"] == cond]
        if not cr:
            continue
        mean_sim = statistics.mean(r["similarity"] for r in cr)
        mean_mcd = statistics.mean(r["mcd"] for r in cr)
        mean_mos = statistics.mean(r["utmos"] for r in cr)
        print(f"  {cond:10s}  {vtype:8s}  {mean_sim:7.3f}  {mean_mcd:7.2f}  {mean_mos:7.3f}")


if __name__ == "__main__":
    main()
