"""
scripts/metrics.py

Three objective quality metrics for benchmarking synthesized speech against
a ground-truth reference recording of the same speaker.

Public API
----------
speaker_similarity(synth_path, ref_path, model) -> float
    Cosine similarity [−1, 1] between Chatterbox VE embeddings.
    Requires a loaded ChatterboxTTS (or ChatterboxTurboTTS) instance.

mel_cepstral_distortion(synth_path, ref_path) -> float
    MCD in dB, DTW-aligned. Lower is better (<7 dB is good clone quality).
    Implementation: pymcd.mcd.Calculate_MCD with MCD_mode="dtw".
    Install: pip install pymcd

utmos(synth_path) -> float
    Reference-free naturalness MOS estimate [1–5]. Higher is better.
    Implementation: torch.hub tarepan/SpeechMOS:v1.2.0 "utmos22_strong".
    No separate pip install — model downloads from GitHub on first call.

Dependencies new to this file
------------------------------
    pip install pymcd
    # torch and librosa already required by inference-server/requirements.txt
"""

from pathlib import Path

import librosa
import numpy as np

# S3_SR is the Chatterbox tokenizer's native input rate (chatterbox/models/s3tokenizer.py).
# Hardcoded here so metrics.py can be imported on machines without chatterbox installed.
S3_SR = 16_000


# -- 1. Speaker Similarity -----------------------------------------------------

def speaker_similarity(
    synth_path: str | Path,
    ref_path: str | Path,
    model,
) -> float:
    """
    Cosine similarity between Chatterbox VE embeddings of synth and ref.

    Mirrors precompute_embedding.py:60 exactly:
        embed = model.ve.embeds_from_wavs([wav_16k], sample_rate=S3_SR)
    Both wavs are resampled to S3_SR (16 kHz) before embedding — the VE's
    native input rate. The returned embedding is (1, D) numpy; D=256 in
    the current Chatterbox checkpoint.

    Parameters
    ----------
    synth_path : path to synthesized wav (any sample rate, mono or stereo)
    ref_path   : path to ground-truth reference wav of the same speaker
    model      : loaded ChatterboxTTS or ChatterboxTurboTTS (exposes model.ve)

    Returns
    -------
    float in [-1, 1]. Same-speaker pairs typically score 0.75–0.95.
    Cross-speaker pairs typically score below 0.70.
    """
    synth_wav, _ = librosa.load(str(synth_path), sr=S3_SR, mono=True)
    ref_wav,   _ = librosa.load(str(ref_path),   sr=S3_SR, mono=True)

    emb_synth = model.ve.embeds_from_wavs([synth_wav], sample_rate=S3_SR)  # (1, D)
    emb_ref   = model.ve.embeds_from_wavs([ref_wav],   sample_rate=S3_SR)  # (1, D)

    a = np.asarray(emb_synth).flatten().astype(np.float64)
    b = np.asarray(emb_ref).flatten().astype(np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


# -- 2. Mel Cepstral Distortion ------------------------------------------------

def mel_cepstral_distortion(
    synth_path: str | Path,
    ref_path: str | Path,
) -> float:
    """
    Mel Cepstral Distortion in dB, DTW-aligned.

    Implementation: pymcd.mcd.Calculate_MCD with MCD_mode="dtw".
    pymcd extracts 13 MFCCs (C1–C13, excluding C0) from both wavs, DTW-aligns
    the sequences, and returns the mean per-frame MCD in dB.

    The argument order is (ref, synth) as required by pymcd's convention.

    Typical interpretation:
      < 5 dB   near-indistinguishable clone
      5–7 dB   good clone quality
      7–10 dB  noticeable but intelligible difference
      > 10 dB  significant speaker mismatch

    Returns
    -------
    float — MCD in dB (lower is better)
    """
    from pymcd.mcd import Calculate_MCD

    mcd_toolbox = Calculate_MCD(MCD_mode="dtw")
    return float(mcd_toolbox.calculate_mcd(str(ref_path), str(synth_path)))


# -- 3. UTMOS ------------------------------------------------------------------

_utmos_predictor = None  # lazy-loaded singleton; avoids repeated hub downloads


def _load_utmos():
    import torch  # lazy — not available on dev machines without GPU env
    global _utmos_predictor
    if _utmos_predictor is None:
        _utmos_predictor = torch.hub.load(
            "tarepan/SpeechMOS:v1.2.0",
            "utmos22_strong",
            trust_repo=True,
        )
        _utmos_predictor.eval()
    return _utmos_predictor


def utmos(synth_path: str | Path) -> float:
    """
    Reference-free naturalness MOS estimate via UTMOS22-strong.

    Implementation: torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong").
    The predictor expects a mono float32 tensor at 16 kHz, shape (batch, time).
    First call downloads the checkpoint from GitHub (~50 MB); subsequent calls
    within the same process reuse the in-process singleton.

    Typical interpretation:
      3.5–4.5  natural human speech
      3.0–4.2  good TTS clone
      < 3.0    detectable artifacts or unnatural prosody

    Returns
    -------
    float in [1, 5] — predicted MOS (higher is better)
    """
    import torch  # lazy — not available on dev machines without GPU env
    predictor = _load_utmos()
    wav_16k, _ = librosa.load(str(synth_path), sr=16_000, mono=True)
    wav_tensor = torch.from_numpy(wav_16k).unsqueeze(0)  # (1, T)
    with torch.no_grad():
        score = predictor(wav_tensor, 16_000)
    return float(score.mean().item())


# -- Dummy self-test -----------------------------------------------------------

if __name__ == "__main__":
    import tempfile
    import soundfile as sf  # installed as a pymcd/librosa dependency

    print("Generating dummy wav pair …")
    SR = 24_000
    duration = 3.0
    n = int(SR * duration)
    t = np.linspace(0, duration, n, dtype=np.float32)

    # Two slightly different sine waves — same pitch, small phase shift + noise
    rng = np.random.default_rng(42)
    synth_np = 0.3 * np.sin(2 * np.pi * 220 * t)
    ref_np   = (0.3 * np.sin(2 * np.pi * 220 * t + 0.25)
                + 0.02 * rng.standard_normal(n).astype(np.float32))

    with tempfile.TemporaryDirectory() as tmpdir:
        synth_path = Path(tmpdir) / "synth.wav"
        ref_path   = Path(tmpdir) / "ref.wav"
        sf.write(str(synth_path), synth_np, SR, subtype="PCM_16")
        sf.write(str(ref_path),   ref_np,   SR, subtype="PCM_16")

        # -- MCD ---------------------------------------------------------------
        print("\n-- mel_cepstral_distortion ----------------------------------")
        mcd = mel_cepstral_distortion(synth_path, ref_path)
        print(f"  result: {mcd:.4f} dB")

        # -- UTMOS (requires torch + GPU server) -------------------------------
        print("\n-- utmos ----------------------------------------------------")
        try:
            mos = utmos(synth_path)
            print(f"  result: {mos:.4f}")
        except ImportError:
            print("  SKIP — torch not installed in this env (GPU server only)")

        # -- speaker_similarity (requires chatterbox + GPU server) -------------
        print("\n-- speaker_similarity ---------------------------------------")
        try:
            from chatterbox.tts import ChatterboxTTS
            print("  Loading ChatterboxTTS on CPU (VE only needed) …")
            cb_model = ChatterboxTTS.from_pretrained(device="cpu")
            sim = speaker_similarity(synth_path, ref_path, cb_model)
            print(f"  result: {sim:.4f}")
        except ImportError:
            print("  SKIP — chatterbox not installed in this env (GPU server only)")
        except Exception as exc:
            print(f"  SKIP — {exc}")

    print("\nDone. Confirm MCD value above, then complete UTMOS + speaker_similarity on GPU server.")
