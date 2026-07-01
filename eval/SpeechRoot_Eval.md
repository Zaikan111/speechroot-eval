# SpeechRoot Voice-Clone Evaluation

Chatterbox Turbo, self-hosted on an NVIDIA A10G, evaluated on public multi-speaker speech. This document reports what a patient-facing voice clone actually costs and where it holds up, across three axes that decide whether the system is usable in a clinic: how fast it synthesizes, how much enrollment audio a patient really needs, and how well the clone survives noisy enrollment. All numbers below come from 5 LibriSpeech speakers scored on held-out sentences the speakers never recorded. Per-condition writeups follow each table. Practical setup (how the harness runs and what it measures) is at the bottom.

## What gets evaluated

SpeechRoot clones a voice with split conditioning: speaker identity comes from an averaged voice-encoder embedding computed across all of a patient's enrollment clips, and acoustic detail comes from a single reference clip closest to 10 seconds. The evaluation harness reproduces that exact conditioning path, so the numbers describe the production model and not a simplified stand-in. The model under test is Chatterbox Turbo, the intended engine, run with its own library-default generation parameters.

All results are on 5 speakers (spk1673, spk1988, spk2035, spk2086, spk2277). Each speaker is cloned from their enrollment clips, then used to synthesize held-out test sentences spanning three length buckets (short, 4 to 6 words; medium, 12 to 14 words; long, 28 to 34 words). Every test sentence is unique, so nothing is ever served from cache. Efficiency is measured over all 36 sentences per speaker (180 observations total); quality is measured over 6 medium sentences per condition per speaker (30 observations per condition).

## Efficiency (the headline for a conversational product)

Real-time factor (RTF) is synthesis time divided by the duration of audio produced. RTF below 1.0 means the clone generates speech faster than it would take to say it, which is the threshold a real-time conversation needs. Lower is better.

| Bucket | n | Mean RTF | Median RTF | Stdev | Mean latency |
|--------|-----|----------|------------|-------|--------------|
| short  | 60  | 0.4214   | 0.4215     | 0.0298 | 839 ms      |
| medium | 60  | 0.3848   | 0.3843     | 0.0145 | 1584 ms     |
| long   | 60  | 0.3653   | 0.3634     | 0.0145 | 3662 ms     |
| **overall** | **180** | **0.3905** | **0.3850** | **0.0312** | **2028 ms** |

![Figure 1 — Synthesis efficiency by sentence-length bucket](fig1_efficiency.png)

*Figure 1. Real-time factor (RTF) and mean latency by sentence-length bucket, computed over 60 observations per bucket. Error bars are population standard deviations. The dashed red line marks RTF = 1.0 (real-time); every bar sits well below it, confirming synthesis is consistently 2 to 3 times faster than speech. Short sentences pay the highest relative overhead (RTF 0.42) and long sentences the lowest (0.37), even as wall-clock latency scales up with output duration.*

How to read it. **Mean RTF** is the ratio of synthesis time to output duration, averaged over 5 speakers. Every one of the 180 observations sits under 1.0, so synthesis is always faster than real-time; overall the clone runs at roughly 2.5 times real-time, and the tight standard deviation (0.031) means that speed barely varies from speaker to speaker or sentence to sentence. **Mean latency** is wall-clock time to produce one utterance, which grows with sentence length simply because longer sentences are more audio to generate. **The short-to-long trend matters:** RTF falls from 0.42 on short sentences to 0.37 on long ones, because there is a fixed per-synthesis overhead that gets amortized over more audio as sentences get longer. In practice the system is fastest, relative to speech duration, on exactly the longer utterances where latency would otherwise be most noticeable.

The one-line takeaway. Synthesis is comfortably real-time on an A10G (RTF 0.39, about 2.5 times faster than speech, 100 percent of utterances under real-time), and most efficient on long utterances, so conversational latency is not a bottleneck for the deployment.

## Quality versus enrollment quantity (a null result, and a useful one)

Two content-independent quality metrics. **Speaker similarity** is the cosine similarity between the voice-encoder embeddings of the synthesized audio and a held-out natural clip of the same speaker; it measures voice identity regardless of what is being said, and 1.0 is a perfect match. **UTMOS** is a reference-free naturalness score from 1 to 5; higher is more natural. Both are averaged over 5 speakers and 6 sentences per condition. The enrollment clip closest to 10 seconds is used as the acoustic reference in every case.

| Enrollment | n | Speaker similarity | UTMOS |
|------------|-----|--------------------|-------|
| q10   | 30 | 0.8324 +/- 0.0508 | 4.278 +/- 0.170 |
| q30   | 30 | 0.8390 +/- 0.0433 | 4.178 +/- 0.206 |
| q60   | 30 | 0.8355 +/- 0.0487 | 4.203 +/- 0.180 |
| q120  | 30 | 0.8349 +/- 0.0505 | 4.227 +/- 0.157 |

![Figure 2 — Quality vs enrollment quantity (null result)](fig2_quantity.png)

*Figure 2. Speaker similarity (top) and UTMOS (bottom) versus target enrollment duration, with population-std error bars. Y-axes span a wide honest range so genuine flatness is visible rather than manufactured trend: the similarity panel covers 0.60 to 1.00 (perfect match at the top gridline) and the UTMOS panel covers 3.0 to 5.0. Both metrics are effectively flat across the 12-fold enrollment range and every error bar overlaps every other, confirming that beyond about 10 seconds additional enrollment audio does not improve clone quality.*

How to read it. Each row builds the clone from a different target amount of enrollment audio, from 10 seconds up to 120 seconds, and measures whether more audio produces a better clone. It does not. **Speaker similarity is flat** across all four conditions (0.832 at q10, 0.835 at q120), and **UTMOS is flat** as well (4.28 to 4.23), with error bars that fully overlap. Beyond roughly 10 seconds of enrollment, additional recording produces no measurable improvement in either voice match or naturalness.

For the product this is a feature, not a disappointment. It means a patient does not need a long recording session to get a good clone; about 10 seconds of clean speech reaches the quality ceiling. For a population that may be recording under time pressure or physical difficulty before surgery, that is an actionable design finding: keep enrollment short, because longer does not help.

Two caveats on the axis. First, the acoustic reference clip is selected as the one closest to 10 seconds, so that reference can change between enrollment conditions as more candidate clips become available; this null is therefore on the combined effect of quantity and reference-clip choice, not on quantity in perfect isolation. Second, not every speaker had a full 120 seconds of usable audio, so the q120 condition for some speakers is closer to 50 to 66 seconds of real enrollment; the high end of the axis is ragged rather than a clean 120 seconds. Neither caveat changes the finding, since quality does not move across any of these conditions, but a cleaner study would fix the reference clip and guarantee equal audio budgets.

The one-line takeaway. Clone quality saturates by about 10 seconds of enrollment audio, so short recording sessions are sufficient and longer ones buy nothing.

## Quality versus enrollment noise (the real effect, and the operating boundary)

The same two metrics, now against the clean 10-second baseline and three noise levels. Gaussian noise is added to the enrollment audio at each signal-to-noise ratio before the clone is built, to simulate audio captured in a clinic rather than a studio. The q10 row from the table above is the clean baseline (10 seconds of un-noised enrollment).

| Enrollment | n | Speaker similarity | UTMOS |
|------------|-----|--------------------|-------|
| clean (q10) | 30 | 0.8324 +/- 0.0508 | 4.278 +/- 0.170 |
| 20 dB SNR   | 30 | 0.7945 +/- 0.0457 | 3.719 +/- 0.168 |
| 10 dB SNR   | 30 | 0.7643 +/- 0.0477 | 3.702 +/- 0.246 |
| 5 dB SNR    | 30 | 0.7729 +/- 0.0478 | 3.586 +/- 0.297 |

![Figure 3 — Quality vs enrollment noise (clear degradation with a floor at 5 dB)](fig3_noise.png)

*Figure 3. Speaker similarity (top) and UTMOS (bottom) versus enrollment SNR: clean (10-second baseline), 20 dB, 10 dB, 5 dB, with population-std error bars. Dotted horizontal lines mark the clean-baseline value for each metric. Both metrics degrade monotonically from clean to 10 dB SNR and then flatten; similarity even ticks up slightly at 5 dB, consistent with the clone hitting a floor under heavy noise rather than continuing to collapse. Naturalness (UTMOS) takes its largest single drop at the first noise step (clean to 20 dB), so even mild enrollment noise is audible in the output.*

How to read it. Each row degrades the enrollment audio to a target noise level before cloning, and measures how much quality drops relative to clean. Here there is a clear effect. **Speaker similarity** falls from 0.83 on clean audio to 0.79 at 20 dB, then to 0.76 at 10 dB. **UTMOS** falls harder and faster: from 4.28 clean to 3.72 at 20 dB, and to 3.59 at 5 dB. Both voice match and naturalness degrade as enrollment gets noisier, which is expected, but the shape of the degradation is the useful part: **most of the damage happens by 10 dB**, and the step from 10 dB to 5 dB adds almost nothing further (similarity 0.76 versus 0.77, UTMOS 3.70 versus 3.59). The clone hits a floor under heavy noise rather than continuing to collapse. Notably, naturalness (UTMOS) takes the biggest single hit at the very first noise step, dropping more than half a point from clean to 20 dB, so even mild enrollment noise is audible in the output.

The one-line takeaway. Enrollment above roughly 20 dB SNR stays close to clean voice match but already costs naturalness; audio at 10 dB or below lands the clone in a degraded regime it does not recover from, which sets a concrete threshold for enrollment guidance and for when to prompt a re-record.

## A metric we dropped

We originally included mel-cepstral distortion (MCD), the standard spectral-fidelity metric for TTS, and removed it after confirming it was invalid for this setup. MCD requires parallel data: a natural recording of the exact sentence being synthesized. We do not have natural recordings of our test sentences from each speaker, so MCD was being computed against a reference clip of different spoken content, which measures the spectral distance between different words rather than voice fidelity. The symptom was diagnostic: MCD returned a flat 10 to 12 dB across every condition, including clean high-quality clones, because it was measuring content difference (constant across conditions) rather than clone quality. The raw values remain in the data for transparency but are excluded from analysis. Speaker similarity and UTMOS are both content-independent and remain valid.

## Limitations

This is a small study and the results are trends, not statistically established effects. We evaluate 5 speakers with 6 test sentences per condition, so each per-condition mean rests on 30 observations and the error bars are wide; the direction of each effect is clear but the precise magnitudes are not tightly pinned. Quality rests on two metrics rather than three after dropping MCD. The enrollment-quantity axis co-varies the acoustic reference clip and does not hold a constant audio budget across speakers, as noted. The noise model is additive Gaussian noise, a reasonable proxy for recording noise but not identical to the room and device noise of a real clinical recording. A larger evaluation with more speakers, more sentences per condition, a fixed reference clip and equal audio budgets across quantity conditions, and real recorded noise would tighten all of these.

## What this says for SpeechRoot

Three findings, each with a deployment implication. Synthesis is real-time on an A10G at about 2.5 times faster than speech, with every utterance under real-time and the best efficiency on the long utterances where latency matters most. Clone quality saturates by about 10 seconds of enrollment audio, so recording sessions should be kept short. And clone quality is robust to how much audio a patient provides but sensitive to how noisy it is, degrading past roughly 20 dB SNR to a floor it does not recover from, with naturalness the first casualty. None of these is about whether cloning works; they are about the operating envelope a clinical deployment has to live inside, which is the part that actually determines whether the system is usable for the patients it is built for.

## Setup (how to reproduce)

Model: Chatterbox Turbo, loaded on an EC2 g5.xlarge (NVIDIA A10G, 24 GB), run with the library-default generation parameters (temperature 0.8, repetition penalty 1.2, top-p 0.95, top-k 1000). Output is watermarked by the model, so all quality metrics are computed on watermarked audio as a patient would receive it.

Data: 5 speakers from LibriSpeech (CC-BY 4.0). Each speaker cloned via SpeechRoot's own pipeline (per-clip voice-encoder embeddings averaged into one speaker embedding, plus the enrollment clip closest to 10 seconds as the acoustic reference). Test sentences held out from enrollment; one clean held-out clip per speaker reserved as ground truth for speaker similarity and never enrolled.

Metrics: RTF from CUDA-synchronized timing around generation, averaged over two runs after a discarded warmup. Speaker similarity from cosine similarity of voice-encoder embeddings. UTMOS from a public reference-free MOS-prediction model. Noise added as additive Gaussian at target SNR, with noise standard deviation set to RMS(signal) divided by 10^(SNR_dB / 20), fixed seed for reproducibility.
