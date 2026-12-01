# Talk to Your Washing Machine

Cascading an Edge Impulse keyword-spotting model and a local small language model on the Arduino UNO Q 4 GB.

You say a question to the washing machine. An 18-word Edge Impulse KWS model picks out the keywords
("why · door · not"), Qwen3.5-2B rebuilds the question ("Why is the door not opening?"), and the same model
answers it from the machine's manual using retrieval (RAG). Everything runs offline on the UNO Q's
QRB2210 Linux side; the answer is shown in a small web page served by the board.

```
USB mic ─► Edge Impulse KWS (.eim, 1 s window every 250 ms) ─► word buffer (closes after 1.5 s)
        ─► Qwen3.5-2B rebuilds the question ─► hybrid search over the manual (bge-small + SQLite FTS5)
        ─► Qwen3.5-2B answers from the top 2 excerpts ─► web UI (text, streamed)
```

Measured results (accuracy, latency, RAM) are in [RESULTS.md](RESULTS.md).

## Repository layout

| Path | What it is |
|---|---|
| `board/keywords.txt` | The 18 keywords |
| `board/setup/` | Board setup: system packages, models, llama.cpp services, Python venv, web service |
| `board/app/` | The cascade: `kws.py` (continuous KWS, mic resampling + high-pass), `intents.py` (question bank matched with the KWS error rates), `llm.py` (SLM rebuild fallback + answer prompts), `rag.py` (manual index + search), `web.py` + `static/index.html` (web UI), `main.py` (command line), `eval_*.py` (evaluations) |
| `board/ei/` | Edge Impulse API scripts: impulse design, training, Model Testing, EON Tuner, deployment, on-device benchmark |
| `board/dataset/` | Synthetic KWS dataset generator and the uploader that keeps Edge Impulse in sync |
| `tools/` | PC-side generators: isolated-word dataset, in-context clips (Whisper-aligned), test sentences, manual PDF |
| `manual/` | The sample washing machine manual used for RAG (written for this project, no real brand) |
| `figures/` | Charts (`tools/make_figures.py`) and screenshots used in the write-up |
| `article/` | The tutorial draft (`draft.md`), `to_gdoc.py` (draft -> Google Docs requests) and `gdoc_patch.py` (insert new sections) |

## Hardware

- Arduino UNO Q 4 GB (Debian 13 image), with about 3 GB free on `/home`
- USB microphone, through a powered USB-C hub
- A PC for generating the dataset and for viewing the web page

## 1. Board setup

Copy the board code to the UNO Q and run the setup (about 45 minutes, mostly compiling llama.cpp).
It runs detached, so an SSH drop doesn't stop it; every step is skipped on a rerun once it's done.

```bash
# on the PC
scp -r board/* arduino@<board>:~/washer/src/    # create ~/washer/src first
# on the board
setsid nohup bash ~/washer/src/setup/run_all.sh >/dev/null 2>&1 &
tail -f ~/washer/logs/setup.log
```

| Step | What it does |
|---|---|
| `01-system.sh` | apt packages (build tools, PortAudio, poppler, SQLite), Edge Impulse Linux CLI |
| `00-models.sh` | Downloads Qwen3.5-2B Q4_0 and bge-small-en-v1.5 Q8_0 (GGUF) |
| `03-python.sh` | venv with the Edge Impulse Linux SDK, `edgeimpulse-api`, PyAudio, NumPy/SciPy |
| `02-llama.sh` | Builds llama.cpp; services `washer-llm` (:8080) and `washer-embed` (:8081) |
| `04-web.sh` | Service `washer-web` (:8000) |

Two llama-server settings matter on the 3.6 GB board: `--cache-ram 256` (the default 8 GiB prompt cache
eventually gets llama-server killed by the OOM killer) and `-np 2` (separate slots keep the rebuild prompt
cached; with one slot every rebuild takes ~24 s instead of ~4 s).

## 2. Dataset (on the PC)

```bash
uv venv tools/.venv --python 3.11 && uv pip install --python tools/.venv -r tools/requirements.txt
bash tools/gen_wm_dataset.sh       # 18 x 400 isolated keywords + 1,200 unknown + 1,200 noise
bash tools/gen_context_all.sh      # 18 x 252 keywords cut from fluent sentences + 1,200 unknown
python tools/gen_sentences.py      # 30 spoken test questions (held-out voices)
python tools/gen_sentences.py --telegraphic   # the same questions, keyword-style
```

All speech is synthetic (Piper TTS, many voices and speakers); noise and some unknown speech come from the
Edge Impulse keyword dataset. Copy `data/` to `~/washer/data/` on the board.

## 3. Edge Impulse

Create a project, then save an API key on the board (it is read from this file and never printed):

```bash
echo -n "ei_..." > ~/washer/.ei_api_key && chmod 600 ~/washer/.ei_api_key
export EI_PROJECT_ID=<your project id>
mkdir -p ~/washer/data/kws_final && cp -l ~/washer/data/kws/*.wav ~/washer/data/kws_ctx/*.wav ~/washer/data/kws_final/
cd ~/washer/src/dataset && WM_KWS_DIR=~/washer/data/kws_final ../../venv/bin/python ei_reconcile.py upload
cd ~/washer/src/ei
../../venv/bin/python train_tl.py impulse features train test report   # MFE + MobileNetV2 transfer learning
EI_DEPLOY_IMPULSE=2 ../../venv/bin/python train_kws.py deploy          # .eim -> ~/washer/models/kws.eim
../../venv/bin/python bench_eim.py                                     # on-device accuracy + latency
```

Everything here can also be done in Edge Impulse Studio; the scripts just make the runs repeatable.
`train_kws.py` covers the MFCC + 1D CNN baseline and the EON Tuner.

## 4. Manual and web UI

```bash
cp manual/manual.pdf ~/washer/manual/
cd ~/washer/src/app && ../../venv/bin/python rag.py build      # 24 chunks, ~12 s
sudo systemctl restart washer-web
```

Open `http://<board-ip>:8000`. Ask through the USB mic, play one of the test recordings through the KWS
model, type keywords, or type a full question. Command line: `python main.py` (mic), `--wav file.wav`,
or `--words why door not`.

## Settings

All settings are environment variables with a `WM_` prefix (see `board/app/config.py`), for example
`WM_KWS_THRESHOLD` (0.8), `WM_SILENCE_S` (2.0), `WM_TOP_K` (2), `WM_MIC` (device index or name),
`WM_ANSWER` (answer prompt version), `WM_PROMPT` (rebuild prompt, default v5), `WM_INTENTS` (0 disables the question bank),
`WM_MIC_HIGHPASS_HZ` (100). Touch `~/washer/logs/live/RECORD` to record live sessions (audio + per-window scores).

## Evaluations

| Script | Measures |
|---|---|
| `board/ei/bench_eim.py` | `.eim` accuracy and latency on held-out clips (`--subset isolated|ctx`) |
| `board/app/eval_rebuild.py` | Question rebuild from perfect keywords (negation kept or invented, keywords kept) |
| `board/app/eval_cascade.py` | Recording → KWS → rebuild (keyword recall/precision, `not`, similarity) |
| `board/app/eval_rag.py` | Retrieval hit@k and answers at each stage of the cascade |
| `board/app/eval_intents.py` | Question bank vs SLM rebuild: similarity, retrieval, time |
