"""
scripts/synth_lib_turbo.py

Turbo version of synth_lib.py for benchmarking ChatterboxTurboTTS.
Same three-function API, same split-conditioning path (averaged_embedding.pt
for speaker identity, best_clip.wav for acoustic/token conditioning).

Key differences vs synth_lib.py (standard model):
  - Imports from chatterbox.tts_turbo, not chatterbox.tts
  - Conditionals is the tts_turbo-local class (same dataclass shape: t3, gen)
  - emotion_adv set to 0.0 (Turbo default; model ignores it — tts_turbo.py:267)
  - generate() active params: temperature=0.8, repetition_penalty=1.2,
    top_p=0.95, top_k=1000. exaggeration/cfg_weight/min_p are silently
    ignored by Turbo (tts_turbo.py:266-267).
  - Output is perth-watermarked inside generate() (tts_turbo.py:295)
  - Post-processing: same peak-normalize to 0.9 as synth_lib.py

Public API:
  load_model()                     -> ChatterboxTurboTTS (on CUDA)
  set_conditioning(model, user_id) -> None  (mutates model.conds in place)
  synthesize(model, text)          -> (audio_f32, sr, infer_ms, out_secs)
"""

import re
import time
from pathlib import Path

import librosa
import numpy as np
import torch

from chatterbox.tts_turbo import ChatterboxTurboTTS, Conditionals
from chatterbox.models.t3.modules.cond_enc import T3Cond
from chatterbox.models.s3tokenizer import S3_SR   # 16 000 Hz
from chatterbox.models.s3gen import S3GEN_SR       # 24 000 Hz


# ── Constants — mirror synth_lib.py / server.py:59,61,67-68 ──────────────────

SAMPLE_RATE = S3GEN_SR                                             # 24 000 — same as standard
SILENCE_03S = np.zeros(int(SAMPLE_RATE * 0.3), dtype=np.float32)  # server.py:61
VOICES_DIR  = Path("/mnt/data/voices")                             # server.py:67-68


# ── Model ─────────────────────────────────────────────────────────────────────

def load_model() -> ChatterboxTurboTTS:
    """
    Load ChatterboxTurboTTS on CUDA.

    Mirrors tts_turbo.py:186-202:
        local_path = snapshot_download(repo_id="ResembleAI/chatterbox-turbo", ...)
        return cls.from_local(local_path, device)
    Uses snapshot_download (whole repo) rather than per-file hf_hub_download
    used by the standard model.
    """
    return ChatterboxTurboTTS.from_pretrained(device="cuda")


# ── Conditioning — mirror of _set_split_conds (server.py:342-397) ────────────
# Adapted for Turbo: same pipeline, Turbo's Conditionals class, emotion_adv=0.0

def set_conditioning(
    model: ChatterboxTurboTTS,
    user_id: str,
) -> None:
    """
    Replicate the split-conditioning pipeline for Turbo.

    Mirrors server.py:342-397 (_set_split_conds) with two Turbo-specific
    adaptations:
      1. Uses Conditionals from chatterbox.tts_turbo (same dataclass shape,
         different module — tts_turbo.py:69-107).
      2. emotion_adv=0.0 instead of 0.3 — Turbo's T3Config has emotion_adv=False
         (tts_turbo.py:155) and generate() logs a warning and ignores any
         exaggeration value (tts_turbo.py:266-267).

    Everything else is identical to synth_lib.set_conditioning:
      averaged_embedding.pt → speaker_emb  (all-recording average)
      best_clip.wav         → s3gen_ref_dict + t3_cond_prompt_tokens
    """
    # server.py:356-358
    voice_dir  = VOICES_DIR / user_id
    embed_path = voice_dir / "averaged_embedding.pt"
    best_clip  = voice_dir / "best_clip.wav"

    if not embed_path.exists():
        raise FileNotFoundError(
            f"averaged_embedding.pt not found at {embed_path}\n"
            "Run inference-server/precompute_embedding.py first."
        )
    if not best_clip.exists():
        raise FileNotFoundError(
            f"best_clip.wav not found at {best_clip}\n"
            "Run inference-server/precompute_embedding.py first."
        )

    # ── Acoustic conditioning from best_clip.wav ──────────────────────────────
    # server.py:371-372 / tts_turbo.py:219,226
    s3gen_ref_wav, _ = librosa.load(str(best_clip), sr=S3GEN_SR)
    ref_16k_wav = librosa.resample(s3gen_ref_wav, orig_sr=S3GEN_SR, target_sr=S3_SR)

    # server.py:374-375 / tts_turbo.py:228-229
    s3gen_ref_wav_trimmed = s3gen_ref_wav[:model.DEC_COND_LEN]
    s3gen_ref_dict = model.s3gen.embed_ref(
        s3gen_ref_wav_trimmed, S3GEN_SR, device=model.device
    )

    # server.py:377-385 / tts_turbo.py:232-235
    plen = model.t3.hp.speech_cond_prompt_len
    if plen:
        s3_tokzr = model.s3gen.tokenizer
        t3_cond_prompt_tokens, _ = s3_tokzr.forward(
            [ref_16k_wav[:model.ENC_COND_LEN]], max_len=plen
        )
        t3_cond_prompt_tokens = torch.atleast_2d(t3_cond_prompt_tokens).to(model.device)
    else:
        t3_cond_prompt_tokens = None

    # ── Speaker identity from averaged embedding ───────────────────────────────
    # server.py:388
    ve_embed = torch.load(str(embed_path), map_location=model.device, weights_only=True)

    # server.py:390-396 / tts_turbo.py:241-246
    # emotion_adv=0.0 matches Turbo's default exaggeration=0.0; model ignores it
    t3_cond = T3Cond(
        speaker_emb=ve_embed,
        cond_prompt_speech_tokens=t3_cond_prompt_tokens,
        emotion_adv=0.0 * torch.ones(1, 1, 1),  # tts_turbo.py:155,267 — ignored
    ).to(device=model.device)

    # tts_turbo.py:246 — Conditionals is tts_turbo's own class (same shape)
    model.conds = Conditionals(t3_cond, s3gen_ref_dict)


# ── Sentence splitter — identical to synth_lib.py / server.py:608-636 ─────────

def _split_sentences(text: str, max_chars: int = 500) -> list[str]:
    if len(text) <= max_chars:
        return [text.strip()]

    parts   = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks: list[str] = []
    current = ""

    for part in parts:
        if not part:
            continue
        candidate = (current + " " + part).strip() if current else part
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            while len(part) > max_chars:
                chunks.append(part[:max_chars])
                part = part[max_chars:]
            current = part

    if current:
        chunks.append(current)

    return chunks


# ── Synthesis ─────────────────────────────────────────────────────────────────

def synthesize(
    model: ChatterboxTurboTTS,
    text: str,
) -> tuple[np.ndarray, int, float, float]:
    """
    Run Turbo's generate loop on already-loaded conditioning.

    set_conditioning() must be called before this function.

    generate() params — Turbo's own defaults (tts_turbo.py:248-260).
    Params NOT passed:
      exaggeration  — silently ignored (tts_turbo.py:266-267)
      cfg_weight    — silently ignored (tts_turbo.py:266-267)
      min_p         — left at default 0.00

    Post-processing: same peak-normalize to 0.9 as synth_lib.py / server.py:720-722.
    Note: Turbo's generate() already applies perth watermarking to the output
    (tts_turbo.py:295) before we receive the tensor.

    Returns
    -------
    audio    : float32 ndarray, 24 000 Hz mono, peak-normalized to 0.9
    sr       : int — always 24 000
    infer_ms : GPU inference wall-time in ms, torch.cuda.synchronize()-bracketed
    out_secs : duration of generated audio in seconds
    """
    chunks = _split_sentences(text)

    audio_parts: list[np.ndarray] = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i, chunk in enumerate(chunks):
        wav = model.generate(
            chunk,
            temperature=0.8,          # tts_turbo.py:259 default
            repetition_penalty=1.2,   # tts_turbo.py:251 default
            top_p=0.95,               # tts_turbo.py:253 default
            top_k=1000,               # tts_turbo.py:258 default
        )
        audio_parts.append(wav.squeeze().cpu().numpy().astype(np.float32))
        if i < len(chunks) - 1:
            audio_parts.append(SILENCE_03S.copy())  # server.py:711-712

    torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000

    # server.py:716-722 — same peak-normalize as standard
    combined = np.concatenate(audio_parts)
    peak = np.abs(combined).max()
    if peak > 1e-6:
        combined = combined * (0.9 / peak)

    out_secs = len(combined) / SAMPLE_RATE

    return combined, SAMPLE_RATE, infer_ms, out_secs
