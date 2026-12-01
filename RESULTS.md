# Talk to Your Washing Machine: measured results (working notes)

All numbers measured on 2026-11-27/28 unless noted. Board: Arduino UNO Q 4 GB (QRB2210, 4× Cortex-A53, Debian 13).
Edge Impulse project: `washing-machine-talk` (ID 1176171). Raw logs: `~/breadmaker/logs/` on the board.

## Dataset (Edge Impulse)

| | Clips | Notes |
|---|---|---|
| 18 keywords × 400 isolated words | 7,200 | Piper TTS, 14 voices / ~1,050 speakers, speed + noise augmentation, random placement in 1 s |
| `noise` | 1,200 | Edge Impulse keyword dataset noise + synthetic hum / motor / white / pink / brown |
| `unknown` | 1,200 | TTS non-keywords (near-misses + appliance words) + real "yes"/"no" speech from the EI dataset |
| In-context keywords (added later) | 18 × 252 = 4,536 | 1 s windows cut from fluent TTS sentences at Whisper word timestamps |
| In-context `unknown` (added later) | 1,200 | windows centred on non-keyword words inside the same sentences |

Split 80/20 by Edge Impulse (first 9,600: 7,698 train / 1,902 test).

Keywords: how what why not start stop clean water timer door drain spin rinse wash cycle filter detergent smell.

## KWS models (isolated-word dataset, before in-context data)

| Model | Validation int8 | Test float32 (EI Model Testing) | `unknown` (test) |
|---|---|---|---|
| #1 MFCC + 1D CNN (EI default, augmentation, 100 ep) | 73.0% | 56.6% | 2.1% |
| **#2 MFE + Transfer Learning MobileNetV2 0.35** (EI defaults, 30 ep) | **92.7%** | **91.1%** | 65.0% |

Worst confusions, baseline: start→stop 18%, drain→clean 20%, smell→stop 14%, water→what/why 11%.
Transfer model: start→stop 8%, water→why 6%, how→unknown 9.5%.

### EON Tuner (UNO Q target, `speech_keyword` search space, 2 h budget → 5 trials)

| Trial | Features | Model | Test int8 | Est. latency |
|---|---|---|---|---|
| mfe-mobilenetv2 | MFE 20/10 ms, 40 filters | MobileNetV2 0.35 (transfer) | 89.5% | 7 ms |
| mfe-conv1d | MFE 32/16 ms, 32 filters | custom conv | 73.7% | 1 ms |
| mfcc-conv2d | MFCC 32/16 ms | custom conv | 73.3% | 1 ms |
| mfcc-conv1d | MFCC 20/10 ms | custom conv | 72.2% | 1 ms |
| mfe-conv2d | MFE 32/32 ms | custom conv | 12.3% | 1 ms |

→ The Tuner independently lands on the same transfer-learning configuration; latency is never the constraint on the UNO Q.

### On-device (UNO Q), `.eim` Linux AARCH64, float32, TensorFlow Lite engine

| | |
|---|---|
| Accuracy on 800 held-out test clips (threshold 0.6) | 92.4% |
| MFE | 9.4 ms mean / 11 ms p95 |
| Classification | 3.7 ms mean / 7 ms p95 |
| Wall time per 1 s window incl. IPC | 27 ms mean / 33 ms p95 |

## End-to-end cascade on spoken questions (30 questions, held-out voices)

Isolated-word model #2, threshold 0.8:

| | Fluent sentences | Keyword-style (~0.4 s pauses) |
|---|---|---|
| Exact keyword sequence | 1/30 | 23/30 |
| Keyword recall / precision | 36% / 62% | 97% / 94% |
| `not` heard when spoken | 2/8 | 8/8 |
| `not` falsely heard | 0/22 | 0/22 |

Lowering the threshold barely helps fluent speech (0.4 → recall 47%, precision 54%).
→ Cause: model trained on isolated words only. Fix: in-context clips (see dataset), retrained impulse #2 (same settings).

## After adding in-context clips (impulse #2 retrained, 15,336 samples)

Clip-level accuracy on the UNO Q (`.eim` float32, threshold 0.6, 40 held-out clips per class):

| Test clips | Isolated-word model | + in-context model |
|---|---|---|
| Isolated words (800) | 92.4% | 91.6% |
| Cut from fluent sentences (760) | **8.8%** | **76.3%** |

EI Model Testing on the new mixed test set: 83.4% float32 (validation int8 88.3%). Latency unchanged
(MFE 9.6 ms, classification 4.0 ms, 28.5 ms wall per window).

End-to-end cascade, same 30 spoken questions, held-out voices, threshold 0.8:

| | Fluent: before | Fluent: after | Keyword-style: before | Keyword-style: after |
|---|---|---|---|---|
| Exact keyword sequence | 1/30 | **8/30** | 23/30 | 22/30 |
| Keyword recall / precision | 36% / 62% | **69% / 76%** | 97% / 94% | 96% / 93% |
| `not` heard when spoken | 2/8 | 2/8 | 8/8 | 8/8 |
| `not` falsely heard | 0/22 | 2/22 | 0/22 | 0/22 |
| Similarity spoken vs rebuilt question | 0.631 | **0.740** | | |
| Rebuild time | | 3.4 s | | |

Fluent threshold sweep (after): 0.6 → 79% / 73%, 0.7 → 71% / 72%, 0.8 → 69% / 76%.

→ Recall on fluent speech nearly doubles, with no loss on isolated or keyword-style speech. Fluent `not` is still
the weak spot: it's short, unstressed and merges with the next word ("doesn't", "won't" aren't "not").

## Question rebuild (Qwen3.5-2B Q4_0, llama-server on the UNO Q)

30 questions, perfect keywords given (text only):

| Prompt | `not` kept | `not` invented | All keywords kept | Avg time |
|---|---|---|---|---|
| v1 naive few-shot | 7/8 | 3/22 | 28/30 | 4.8 s |
| v3 + negation guard (logit_bias bans negation tokens when "not" wasn't heard) | 7/8 | 0/22 | 23/30 | 4.0 s |
| **v4 + check & retry (missing keyword → one more turn)** | **8/8** | **0/22** | **29/30** | **4.2 s** (retry 1/30) |

### v5 and the question bank (after the first live-microphone test, 2026-11-29)

**Rebuild v5.** The live test showed the board was still running prompt v3 (the retry check was
off: `WM_PROMPT` defaulted to v3) and that the shot "how timer start" made the model add "timer"
("how stop start" -> "How do I stop the timer?"). v5: keywords that were not heard are banned with
`logit_bias` like negation, repeated words are merged, a lone how/what/why/not asks the user to
repeat, new shots ("how start wash", "how drain water", "how clean door"). 30 questions, perfect
keywords: `not` kept 8/8, invented 0/22, **all keywords kept 30/30** (v4 29/30), similarity to the
spoken question **0.873** (v4 0.853), 4.0 s.

**Question bank (board/app/intents.py).** 57 common questions written from the manual's topics,
each tagged with its keywords. Naive-Bayes score per question from the KWS model's own rates
(Model Testing recall x 0.8 for sentences; false alarm over ~8 windows, floor 2%; live overrides:
door false alarm 15% because "do" is heard as "door", `not` recall <= 0.5), + order bonus +
prior weight 2 for the most common question in a group; softmax -> probability. If the questions
sharing the top keyword set reach p >= 0.5, use the top one (no SLM); else fall back to the v5
rebuild. The web UI shows the top 3 as "Did you mean" buttons.

| Input (30 questions) | Similarity, SLM only -> bank + fallback | Retrieval hit@2 | Time | Bank confident | Right intent* |
|---|---|---|---|---|---|
| Perfect keywords | 0.873 -> **0.906** | 23 -> 23 /29 | 4.8 -> **0.9 s** | 26/30 | 18/21 |
| Keyword-style speech | 0.864 -> **0.900** | 24 -> 24 /29 | 7.2 -> **2.4 s** | 27/30 | 17/21 |
| Fluent speech | 0.702 -> **0.722** | 17 -> **19** /29 | 4.4 -> **1.4 s** | 16/30 | 10/21 |

*of the 21 test questions that have an equivalent in the bank. The bank was written by us after
the test questions existed, so it is biased towards them; treat "right intent" as an upper bound
for questions a manufacturer's FAQ covers. Wrong picks are mostly near misses the keywords cannot
separate ("What cycle should I use?" for "...for towels?").

## Live microphone test (2026-11-29, one speaker, USB PnP mic via powered hub)

- The USB mic only supports 44.1/48 kHz: PyAudio at 16 kHz failed ("Invalid sample rate").
  Fixed: open at 48 kHz and resample (`MicStream` in kws.py).
- Background had strong hum below 100 Hz (~30 dB above the rest of the spectrum): 100 Hz
  high-pass on the mic path. Gain was +23.8 dB and speech clipped (peak 1.0): set to +11.9 dB.
- Session recorded (logs/live/, 16 kHz after filtering) and transcribed with Whisper small.en:

| Said | KWS heard |
|---|---|
| Why does the door not open? | why |
| Why does the door not open? | why ... door (split: 1.5 s silence) |
| How do I clean the filter? | door door door clean filter |
| How do I start a wash? | how door how wash |
| How do I start a wash? | how stop start (wash came after the utterance closed) |

  Main live failure modes: "do" heard as **door** (in "How do I"/"Why does"), "start" and "not"
  missed, utterances split by pauses (silence timeout raised to 2.0 s). The synthetic-voice
  results above are optimistic for real speech; the next KWS improvement is unknown-class clips of
  "do/does/don't" and real recordings.

## RAG over the manual

Manual: `manual/manual.pdf`, a generic 4-page sample manual written for this project (no real brand; it
covers all 18 keywords; swap in a real manual later). pdftotext → 18 sections → 24 chunks (~100 words),
bge-small embeddings + SQLite FTS5, hybrid RRF, top 2. Index build 12 s on the UNO Q; search 80 ms.

Retrieval, 30 test questions (29 answerable), correct manual section in top 1 / top 2:

| Question fed to retrieval | hit@1 | hit@2 |
|---|---|---|
| As spoken (perfect speech recognition) | 20/29 | 26/29 |
| Rebuilt by Qwen from the perfect keywords | 19/29 | 24/29 |
| Full cascade, isolated-word KWS | 11/29 | 12/29 (3 with nothing heard) |
| Full cascade, in-context KWS | 14/29 | 19/29 (2 with nothing heard) |
| Full cascade, in-context KWS, keyword-style recordings | 20/29 | 23/29 |

Answer (Qwen3.5-2B, answer prompt v2: one spoken sentence ≤ 25 words, refuse only if nothing relevant).
Useful = correct and answers the question actually spoken (hand-graded):

| | Useful answers | Wrongly refused | Words | Answer time |
|---|---|---|---|---|
| As spoken | 19/29 | 5/29 | 19 | 32.5 s |
| Full cascade, in-context KWS | 8/29 | 6/29 | 15 | 30.9 s |
| Full cascade, in-context KWS, **keyword-style** recordings | 10/29 | 7/29 | 17 | 30.5 s |
| As spoken, top 1 excerpt only (`BM_TOP_K=1`) | 14/29 | 8/29 | 17 | 20.2 s |

The unanswerable question ("How much water does a wash use?") is correctly refused when asked as spoken. Through
the cascade it was rebuilt into a different question and answered with something unrelated.

Answer prompt v1 (≤ 2 sentences): 30 words, 35.4 s, 7/29 wrongly refused. v2 shortens answers by a third
but saves only ~3 s. One excerpt instead of two halves the prompt (300 → 168 tokens) and saves 12 s, but loses 5 useful answers, so top 2 stays the default. **Latency is dominated by reading the prompt**: ~300 tokens of excerpts at ~11 tok/s
prompt processing, then generation at 3.4 tok/s (Cortex-A53, no dotprod). End-to-end per question:
KWS < 0.1 s + rebuild ~3.4 s + retrieval 0.08 s + answer ~31 s ≈ **35 s**.

Memory: llama-server (Qwen) 2.3 GB RSS, bge 42 MB, 1.8 GB available, steady over 90 min.
**Pitfall:** recent llama.cpp keeps a host-RAM prompt cache, default `--cache-ram 8192` (MiB). On the 3.6 GB
UNO Q it grows with every new prompt until the board swaps (answers slowed to ~90 s), and then the OOM killer
kills llama-server. Fixed with `--cache-ram 256`.

Where the cascade loses answers: a missing keyword changes the question ("How do I clean the filter?" →
"How clean is the filter?" → refused; "Why does my laundry smell?": only "stop" heard → "Why did the rinse stop?"). Retrieval and
answering are fine once the question is right.

**Keyword-style speech only helps a little (8 → 10 useful out of 29), although KWS is nearly perfect there**
(96% recall, `not` 8/8, similarity spoken vs rebuilt 0.862, rebuild 4.8 s). The bottleneck is the 18-word vocabulary:
words that carry the meaning aren't keywords ("set", "towels", "locked", "seal", "temperature", "delicate",
"wool", "much"), so "How do I set the timer?" arrives as "how timer", and "Why is the door locked?" as
"why door", which is rebuilt as "Why is the door open?". With perfect keywords, roughly a third of the
questions can't be recovered. → Answer accuracy is capped by the vocabulary, not by the KWS model: 66% when
the full question is typed, ~34% from keywords even when every keyword is heard.

## Text web UI (board/app/web.py, service `washer-web`, port 8000)

Standard-library Python server plus one HTML page; live updates over Server-Sent Events. It shows the live KWS
label and score every 250 ms, keywords lighting up as they're accepted, the rebuilt question, the manual
sections used (expandable), the answer streaming token by token, and per-stage timings for every turn.
Inputs: USB mic (auto-detected; the board's own codec is skipped), test recordings played in real time
through the `.eim` (fluent or keyword-style), typed keywords, or a typed question. Turns are logged to
`logs/turns.jsonl`. Open `http://<board-ip>:8000`, or over USB: `ssh -L 8000:127.0.0.1:8000 unoq-usb`.

Example turn (keyword-style recording "Why does the door not open after the cycle?"): heard
why · door · not · cycle → "Why is the door not opening?" → 8. Door Lock + 16. Troubleshooting →
correct answer. KWS 38 ms/window, rebuild 3.9 s, retrieval 81 ms.

**Pitfall 2, one server slot:** with `-np 1` the answer prompt evicts the cached few-shot rebuild prompt, so every
rebuild re-reads it: **24 s instead of 3.7 s**. Fix: `-c 4096 -np 2`, rebuild pinned to slot 0 and answers to
slot 1 (`id_slot`), plus a warm-up rebuild when the service starts. Time to the first answer word for a new
question is still ~25 s (prompt processing of the excerpts), then ~3.4 tokens/s.

## Corrections to the outline found while building

- Linux (AARCH64) deployment has **no EON Compiler** option (all Linux/UNO Q targets: TensorFlow Lite only). Requesting EON fails the build.
- There is a dedicated **Arduino UNO Q** deployment target in Edge Impulse.
- MFE + Transfer Learning (KWS) beats the outline's MFCC + Classification block by a wide margin.

## Edge Impulse issues hit (worth reporting to Edge Impulse)

1. Transfer Learning (Keyword Spotting) + spectrogram augmentation → generated `train.py` calls
   `SpecAugment(spectrogram_shape=..., spectrogram_shape=...)` → SyntaxError; training job fails.
2. API-created impulses default to MFCC/MFE **implementation v1** unless set; v1 MFCC fails on 16 kHz audio
   with default settings ("mel filterbank contains all zeros"). Studio uses v4.
3. `edgeimpulse-api` 1.98 (Python): sends `assertGpuUsagePercentage: null` (server rejects it), can't parse some
   `getKeras` / `getKerasMetadata` responses (BlockThresholdValue oneOf), no SOCKS proxy support.
4. Ingestion API returns HTTP 200 with `success: false` per file for rejected files (e.g. truncated WAV header).
