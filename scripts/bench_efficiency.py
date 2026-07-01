"""
scripts/bench_efficiency.py

Efficiency benchmark: latency and RTF for ChatterboxTurboTTS across sentence lengths.

Usage
-----
    python3 scripts/bench_efficiency.py --user_id spk1673_full

Protocol
--------
  Model       : ChatterboxTurboTTS (synth_lib_turbo, Turbo default params)
  Conditioning: set_conditioning called ONCE before the timing loop, never per-sentence
  Per sentence: 3 synthesis runs
                Run 1 discarded (GPU warm-up / cache fill)
                inference_ms = mean of runs 2 and 3
  Metric      : rtf = inference_ms / (output_seconds * 1000)
  Output      : out/efficiency_turbo_{user_id}.csv

CSV columns
-----------
  sentence_id, bucket, text, word_count, char_count,
  inference_ms, output_seconds, rtf
"""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from synth_lib_turbo import load_model, set_conditioning, synthesize


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--user_id", required=True,
                   help="Voice ID in /mnt/data/voices/ (must have averaged_embedding.pt + best_clip.wav)")
    return p.parse_args()


def load_sentences(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["sentences"]


def timed_runs(model, text: str, n_runs: int = 3) -> tuple[float, float]:
    """
    Synthesize `text` n_runs times.
    Discard run 1 (warm-up). Return (mean_inference_ms, output_seconds).
    output_seconds is from the last run (stable across runs for same text).
    """
    kept_ms: list[float] = []
    out_secs_last = 0.0
    for i in range(n_runs):
        _, _, infer_ms, out_secs = synthesize(model, text)
        if i > 0:
            kept_ms.append(infer_ms)
            out_secs_last = out_secs
    return statistics.mean(kept_ms), out_secs_last


def main() -> None:
    args = parse_args()
    sentences = load_sentences(REPO_ROOT / "data" / "sentences.json")

    out_dir = REPO_ROOT / "out"
    out_dir.mkdir(exist_ok=True)
    out_csv = out_dir / f"efficiency_turbo_{args.user_id}.csv"

    print(f"Loaded {len(sentences)} sentences")
    counts = {}
    for s in sentences:
        counts[s["bucket"]] = counts.get(s["bucket"], 0) + 1
    for bucket, n in sorted(counts.items()):
        print(f"  {bucket}: {n}")

    # ── Model + conditioning (once) ───────────────────────────────────────────
    print("\nLoading ChatterboxTurboTTS...")
    t0 = time.perf_counter()
    model = load_model()
    print(f"  model_load_ms : {(time.perf_counter()-t0)*1000:.0f}")

    print(f"\nSetting conditioning for '{args.user_id}'...")
    t1 = time.perf_counter()
    set_conditioning(model, args.user_id)
    print(f"  set_cond_ms   : {(time.perf_counter()-t1)*1000:.0f}")

    # ── Timing loop ───────────────────────────────────────────────────────────
    print(f"\nTiming loop  (3 runs/sentence, run 1 discarded):\n")
    rows: list[dict] = []

    for s in sentences:
        text = s["text"]
        wc   = len(text.split())
        cc   = len(text)
        infer_ms, out_secs = timed_runs(model, text, n_runs=3)
        rtf = infer_ms / (out_secs * 1000) if out_secs > 0 else float("nan")

        rows.append({
            "sentence_id"   : s["id"],
            "bucket"        : s["bucket"],
            "text"          : text,
            "word_count"    : wc,
            "char_count"    : cc,
            "inference_ms"  : round(infer_ms, 1),
            "output_seconds": round(out_secs, 3),
            "rtf"           : round(rtf, 4),
        })
        print(f"  {s['id']:12s}  words={wc:3d}  infer={infer_ms:6.0f}ms  "
              f"out={out_secs:.2f}s  rtf={rtf:.4f}")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    fieldnames = ["sentence_id", "bucket", "text", "word_count", "char_count",
                  "inference_ms", "output_seconds", "rtf"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows → {out_csv}")

    # ── Summary ───────────────────────────────────────────────────────────────
    all_rtf = [r["rtf"] for r in rows]
    all_ms  = [r["inference_ms"] for r in rows]

    print(f"\n=== Overall ({len(rows)} sentences) ===")
    print(f"  mean RTF    : {statistics.mean(all_rtf):.4f}")
    print(f"  median RTF  : {statistics.median(all_rtf):.4f}")
    print(f"  mean latency: {statistics.mean(all_ms):.0f} ms")

    print()
    for bucket in ("short", "medium", "long"):
        br = [r for r in rows if r["bucket"] == bucket]
        if not br:
            continue
        rtfs = [r["rtf"] for r in br]
        lats = [r["inference_ms"] for r in br]
        print(f"  [{bucket}] n={len(br)}")
        print(f"    mean RTF    : {statistics.mean(rtfs):.4f}")
        print(f"    median RTF  : {statistics.median(rtfs):.4f}")
        print(f"    mean latency: {statistics.mean(lats):.0f} ms")


if __name__ == "__main__":
    main()
