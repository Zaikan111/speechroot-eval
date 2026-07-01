# SpeechRoot Voice-Clone Evaluation

Benchmark of [Chatterbox Turbo](https://github.com/resemble-ai/chatterbox) for patient-facing voice cloning, self-hosted on an NVIDIA A10G. Evaluated on 5 LibriSpeech speakers across three axes: synthesis speed, enrollment quantity, and enrollment noise robustness.

## Results at a glance

| | |
|---|---|
| **RTF (overall)** | 0.39 — ~2.5× faster than real-time, 100% of utterances under RTF 1.0 |
| **Short sentence latency** | 839 ms mean |
| **Speaker similarity (clean)** | 0.832 cosine (10 s enrollment) |
| **UTMOS naturalness (clean)** | 4.28 / 5.0 |
| **Enrollment saturation** | Quality flat from 10 s → 120 s; more audio buys nothing |
| **Noise threshold** | Degrades past ~20 dB SNR; naturalness first casualty |

Full writeup: [eval/SpeechRoot_Eval.pdf](eval/SpeechRoot_Eval.pdf)

## Repo layout

```
eval/
  SpeechRoot_Eval.pdf       Full evaluation report
  SpeechRoot_Eval.md        Same report in markdown
  fig1_efficiency.png       RTF + latency by sentence length
  fig2_quantity.png         Quality vs enrollment quantity (null result)
  fig3_noise.png            Quality vs enrollment noise (clear degradation)

results/
  efficiency_turbo_all.csv  180 rows: 5 speakers × 36 sentences, RTF + latency
  quality_turbo_all.csv     210 rows: 5 speakers × 7 conditions × 6 sentences

data/
  sentences.json            36 test sentences (short / medium / long buckets)

scripts/
  synth_lib_turbo.py        Turbo synthesis library — load_model / set_conditioning / synthesize
  make_voice.py             Build voice artifacts from WAV files (matches production pipeline)
  metrics.py                speaker_similarity, mel_cepstral_distortion, utmos
  bench_efficiency.py       RTF + latency benchmark
  bench_quality.py          Quality vs quantity + noise benchmark
```

## Figures

**Figure 1 — Synthesis efficiency**

![RTF and latency by sentence length](eval/fig1_efficiency.png)

**Figure 2 — Quality vs enrollment quantity (null result)**

![Speaker similarity and UTMOS flat across 10–120 s enrollment](eval/fig2_quantity.png)

**Figure 3 — Quality vs enrollment noise**

![Both metrics degrade past ~20 dB SNR and floor at 10 dB](eval/fig3_noise.png)

## Reproducing the benchmark

Requires an NVIDIA GPU with Chatterbox Turbo installed, and LibriSpeech speaker audio in `data/raw/<speaker_id>/`.

```bash
pip install chatterbox-audio pymcd soundfile

# 1. Build voice artifacts for a speaker
python scripts/make_voice.py \
    --input_folder data/raw/1673 \
    --user_id spk1673_full

# 2. Efficiency benchmark (RTF + latency over 36 sentences)
python scripts/bench_efficiency.py --user_id spk1673_full

# 3. Quality benchmark (quantity + noise conditions, 6 medium sentences)
python scripts/bench_quality.py \
    --speaker_input_folder data/raw/1673 \
    --speaker_id spk1673
```

Results are written to `out/` as CSV files.

## Model and conditioning

SpeechRoot uses split conditioning:

- **Speaker identity** — voice-encoder embeddings computed per enrollment clip, then averaged (`averaged_embedding.pt`)
- **Acoustic detail** — single reference clip closest to 10 seconds (`best_clip.wav`)

The benchmark harness reproduces this exact path, so numbers reflect the production model rather than a simplified stand-in.

Generation parameters: temperature 0.8, repetition penalty 1.2, top-p 0.95, top-k 1000 (Chatterbox Turbo library defaults). Output is perth-watermarked by the model; all metrics are computed on watermarked audio.

## Metrics

**Speaker similarity** — cosine similarity of Chatterbox voice-encoder embeddings between synthesized and held-out natural audio. Content-independent. Range [−1, 1]; same-speaker pairs typically 0.75–0.95.

**UTMOS** — reference-free naturalness MOS via [UTMOS22-strong](https://github.com/tarepan/SpeechMOS). Content-independent. Range [1–5].

**MCD** — mel-cepstral distortion was computed but excluded from analysis. MCD requires parallel data (natural recording of the exact synthesized sentence); without it, MCD measures content difference rather than voice fidelity. The raw values are in the CSVs for transparency.

## Data

5 speakers from [LibriSpeech](https://www.openslr.org/12/) (CC-BY 4.0): spk1673, spk1988, spk2035, spk2086, spk2277. Each speaker's last clip (filename-sorted) is held out as ground truth and never enrolled.

## License

Benchmark code: MIT. LibriSpeech data: CC-BY 4.0. Chatterbox Turbo model weights: see [ResembleAI/chatterbox](https://github.com/resemble-ai/chatterbox).
