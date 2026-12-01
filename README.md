# SpeechToText — Speech-to-Text from Scratch

An English speech recognition model built and trained from scratch with PyTorch:
a **CNN + 5-layer BiGRU + CTC** network with **3.37 M parameters**, random
initialization, and a character-level tokenizer written for this project.
No pretrained models, pretrained weights, pretrained tokenizers or speech APIs are used.
A local Gradio web UI transcribes uploaded or recorded audio with the trained model.

## Results and limitations

| | |
|---|---|
| Model | CNN + 5×BiGRU + CTC, 3,371,005 parameters, trained from random initialization |
| Training data | LibriSpeech `train-clean-100` (read English audiobooks), trained on a Kaggle GPU with `notebooks/kaggle_train.ipynb` |
| Checkpoint | `best_model.pt` (12.9 MB), epoch 53, step 25,085 |
| **Validation WER** | **35.6 %** (CER 12.0 %) on all of LibriSpeech `dev-clean` |

- **This is a validation result, not a test result.** `dev-clean` was also used to choose the
  best epoch. No separate test-set evaluation (e.g. `test-clean`) has been run yet.
- **Exact training configuration is unconfirmed.** The training logs of this run were not kept.
  The checkpoint's step count (25,085 steps in 53 epochs ≈ 473 batches per epoch) matches the
  50-hour random subset of `configs/train_kaggle_fast.yaml` (at least 50 h ÷ 400 s per batch
  = 450 batches per epoch); the full 100-hour config would need at least 900. So the run was most likely
  the fast config, but this has not been verified from logs.
- Roughly one word in three is wrong even on clean audiobook speech. Typical errors are
  phonetic misspellings ("sup" for "soup"), garbled rare names and merged words, because
  decoding is greedy, character by character, without a language model.
- **Microphone / everyday speech works poorly.** The model has only heard read audiobook
  speech, with no noise, echo or microphone augmentation in training. Short conversational
  phrases recorded on a laptop microphone (especially with noise suppression on) are often
  transcribed as nonsense.
- English only (26 letters, apostrophe and space).

## Quick start (use the trained model)

Requires **Python 3.12** (Windows commands shown; on Linux/macOS use `python3.12` and
`.venv/bin/python`).

```powershell
git clone https://github.com/<your-username>/SpeechToText.git
cd SpeechToText
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r app\requirements.txt
```

Download `best_model.pt` from this repository's **Releases** page and put it at
`checkpoints\best_model.pt` (the folder is not in the repository). Then:

```powershell
.\.venv\Scripts\python.exe app\app.py          # -> open http://127.0.0.1:7860
.\.venv\Scripts\python.exe -m pytest tests -q   # optional: run the tests
```

Without the checkpoint the app starts and shows "Model not trained yet"; it never invents text.

## Architecture

```
audio (16 kHz mono)
  -> log-Mel spectrogram (80 bins)        feature extraction
  -> SpecAugment (training only)          data augmentation
  -> 2-layer Conv2D subsampling (4x)      shortens the sequence
  -> 5-layer bidirectional GRU encoder    learns acoustic patterns
  -> Linear layer -> character scores     CTC output head
  -> CTC greedy decoding                  text generation
```

Character-level CTC is used. It trains reliably on small datasets, and Hindi
and Marathi only need a Devanagari character list added later.

## Folder layout

| Folder            | Purpose                                         |
|-------------------|-------------------------------------------------|
| `data/raw`        | Downloaded datasets (not committed)             |
| `data/processed`  | Cleaned / resampled audio (not committed)       |
| `data/manifests`  | CSV lists: audio path, duration, transcript     |
| `src`             | Model, dataset, tokenizer, training code        |
| `configs`         | Training settings (YAML)                        |
| `scripts`         | Download / preparation helpers                  |
| `checkpoints`     | Saved model weights (not committed; `best_model.pt` is a Release asset) |
| `logs`            | Training logs (not committed)                   |
| `notebooks`       | Kaggle notebook for GPU training                |
| `app`             | Local Gradio web UI                             |
| `tests`           | Quick checks for each stage                     |

## Setup (Phase 2)

Python 3.12, from the repository folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe scripts\verify_env.py
```

## Dataset preparation (Phase 3)

Local testing uses **LibriSpeech dev-clean** (5.4 h, 40 speakers). The
100-hour `train-clean-100` set is only ever downloaded/used on Kaggle.

```powershell
# 1. Download (resumable, MD5-checked), extract, delete archive  (~338 MB download)
.\.venv\Scripts\python.exe scripts\download_librispeech.py --subset dev-clean
# 2. Clean + check every file, convert to 16 kHz mono if needed, write manifests
.\.venv\Scripts\python.exe scripts\prepare_dataset.py
# 3. Independent verification of the manifests (--full decodes every file)
.\.venv\Scripts\python.exe scripts\verify_dataset.py --full
# 4. Pipeline tests (planted corrupt / missing / silent / stereo files)
.\.venv\Scripts\python.exe -m pytest tests -q
```

| Script | What it does |
|---|---|
| `scripts/download_librispeech.py` | Mirror fallback, resume after interruptions, MD5 check, safe extraction, deletes the archive. Refuses 6+ GB subsets without `--allow-large` (Kaggle only). |
| `scripts/prepare_dataset.py` | Pairs audio and transcripts, fully decodes every file, rejects corrupt / empty / silent / NaN audio, missing audio or transcripts, empty text, clips outside 0.5–20 s. Re-encodes **only** files that are not 16 kHz mono (to `data/processed`); correct files are referenced in place. Splits by speaker (gender-balanced). |
| `scripts/verify_dataset.py` | Re-checks the manifests: columns, duplicates, speaker overlap, file existence, 16 kHz mono, durations, charset, feature extraction. |
| `src/audio_utils.py`, `src/text_utils.py` | Shared audio loading (16 kHz mono) and transcript normalization (lowercase a-z, `'`, space). |
| `notebooks/kaggle_prepare_data.py` | Kaggle: uses an attached LibriSpeech dataset in place or downloads train-clean-100 there; train = train-clean-100, val = dev-clean. |

Manifest format (`data/manifests/train.csv`, `val.csv`):
`utt_id, audio_path, duration, text, speaker_id`. Paths are absolute, so
regenerate manifests on each machine (fast) rather than copying them.

### Results on dev-clean (local)

| | Utterances | Hours | Speakers (F/M) | Duration range |
|---|---|---|---|---|
| train | 2,393 | 4.49 | 36 (18/18) | 1.4–19.9 s |
| val | 249 | 0.48 | 4 (2/2) | 1.6–19.7 s |

- Source files: 2,703 FLAC + 97 transcript files, MD5 `42e2234ba48799c1f50f24a7926300a1` OK.
- Rejected: 61 clips longer than 20 s (kept out to limit GPU memory). Corrupt files: 0. Missing transcripts / audio: 0.
- Converted: 0 (all already 16 kHz mono) - so no audio was duplicated.
- Characters: `' abcdefghijklmnopqrstuvwxyz` (nothing removed by cleaning).
- Disk: 343.6 MB raw audio, 0.57 MB manifests, archive deleted.
- `verify_dataset.py --full`: 9/9 PASS. `pytest`: 3/3 PASS.

## Features and tokenizer (Phase 4)

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q            # unit tests
.\.venv\Scripts\python.exe scripts\check_features.py     # full dev-clean check
```

| File | What it does |
|---|---|
| `src/features.py` | `normalize_waveform` (DC removal, peak to 1.0, silence not amplified); `LogMelFeatures` - 80-band log-Mel, 25 ms window / 10 ms hop (100 frames/s), per-utterance mean/variance normalization over real frames only, padding zeroed, always float32 (safe under mixed precision), runs on a whole batch on GPU; `SpecAugment` - 2 frequency masks (≤27 bands) + 2 time masks (≤40 frames, ≤5% of clip), training only. |
| `src/tokenizer.py` | `CharTokenizer` written from scratch. Vocabulary `configs/vocab_en.json`: 29 tokens - `0=<blank>`, `1=space`, `2='`, `3-28=a-z`. Encode/decode, CTC collapse (merge repeats, then drop blanks), greedy batch decoding with lengths, space clean-up, `min_ctc_frames`, save/load, `from_texts` for Hindi/Marathi later. |
| `src/dataset.py` | `SpeechDataset` keeps only paths/texts in RAM and returns raw waveforms + target ids; `collate_batch` pads and returns lengths; `DurationBatchSampler` groups similar-length clips and caps padded seconds per batch (memory control on GPU). |
| `scripts/check_features.py` | Runs every dev-clean clip through tokenizer, CTC length check and feature extraction (`--device cuda` on Kaggle). |

CTC decoding rule: merge consecutive identical ids, then remove blanks:
`h h e l l <b> l o o -> "hello"`, while `h e l l o -> "helo"` (a repeated
letter needs a blank between its copies).

### Results (local CPU, all of dev-clean)

`check_features.py`: **10/10 PASS**. `pytest` at the end of Phase 4: **38 passed, 1 skipped** (GPU test - runs on Kaggle).

- Tokenizer: all 2,642 transcripts covered, encode→decode identical 2,642/2,642; 2,053 transcripts contain repeated letters and all decode correctly with CTC.
- CTC length after 4x subsampling: output frames / required frames min **1.05**, median 1.68 - every clip fits, but the fastest speakers are close to the limit, so the model must not subsample more than 4x.
- Features: 1,791,185 frames × 80 bands, 0 non-finite, 0 frame-count mismatches; normalization max |mean| 4e-6, max |std−1| 5e-5.
- A clip gives identical features alone or inside a padded batch (zero edge padding).
- Speed: 4.97 h of audio in 39 s (~458x real time on CPU, including FLAC decoding).
- Memory: largest batch (200 s padded audio) 18.3 MB of tensors; process peak RAM 354 MB.

## Model (Phase 5)

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_model.py -q     # model unit tests
.\.venv\Scripts\python.exe scripts\check_model.py               # real-batch checks
```

`src/model.py` (config: `configs/model_small.yaml`), written from scratch,
all weights randomly initialized:

```
audio (B, samples) 16 kHz
  -> LogMelFeatures             (B, 80, T)        100 frames/s           0 params
  -> SpecAugment                training only                              0
  -> ConvSubsampler             (B, T/4, 640)     2x Conv2d 3x3 s2 + GELU  9,568
  -> Linear + LayerNorm         (B, T/4, 256)                            164,608
  -> 5x BiGRU (192 per dir)     (B, T/4, 384)     packed, residual, LN 3,185,664
  -> Linear                     (B, T/4, 29)      CTC log-probs           11,165
                                                          total      3,371,005
```

- **Exactly 4x time reduction**: output frames = ceil(T/4), i.e. 25 frames/s.
- Padding handled with lengths throughout (masked conv outputs, packed GRUs): a
  clip gives the same output alone or in a padded batch.
- Initialization: Kaiming (conv), Xavier (linear, GRU input weights),
  orthogonal (GRU recurrent weights, per gate), zero biases.
- log-softmax in float32, so mixed precision (fp16 on Kaggle GPUs) is safe.
- `model.save()` / `SpeechRecognizer.load()` store config + weights; `model.transcribe()` does greedy CTC decoding.

### Results (local CPU)

| | |
|---|---|
| Parameters | **3,371,005** |
| Size | 12.9 MB float32 checkpoint (6.4 MB as float16) |
| Worst-case training batch (7 clips × 19.9 s = 200 s padded) | log-probs (7, 498, 29); forward 4.7 s + backward 28.4 s on CPU; peak RAM 746 MB |
| CTC loss at random init | 4.68, gradients finite in all 60 weight tensors |
| Inference, 10 s clip (CPU) | ~0.55 s (18x faster than real time) |
| Overfit sanity, 2 real 3 s clips, 150 steps | loss 5.05 → 0.002, both transcribed exactly ("presently it stole back to his coat sleeve") |

`check_model.py`: **6/6 PASS**. At the end of Phase 5: `test_model.py` **56 passed, 1 skipped**
(fp16 GPU test - runs on Kaggle); complete suite **94 passed, 2 skipped** (both GPU-only).

CPU backward pass takes ~30 s per 200 s batch (~45 min per epoch of dev-clean), which is
why real training runs on the Kaggle GPU.

## Training pipeline (Phase 6)

| File | What it does |
|---|---|
| `src/train.py` | Training loop: AdamW, linear warmup + cosine LR, gradient clipping, fp16 mixed precision + GradScaler on GPU, SortaGrad (first epoch short→long), validation every epoch (CTC loss, WER, CER, example transcripts), early stopping on WER, `best_model.pt` + `last.pt`, exact resume (also mid-epoch), checkpoints every 20 min, time budget for Kaggle's 12 h limit, `history.csv` / `train.log` / `summary.json`. |
| `src/metrics.py` | WER / CER from scratch (Levenshtein), corpus-level; tested against `jiwer`. |
| `scripts/train.py` | CLI: `--config`, `--resume`, `--output-dir`, `--epochs`, `--max-steps`, `--max-hours`, `--lr`, `--warmup-steps`, `--limit-train`, `--limit-val`, `--no-amp`, ... |
| `scripts/diagnose_learning.py` | Learning check on real clips: vocabulary, LR replay, blank share, gradients/updates, control run, 300-step learning test, checkpoint reload. |
| `configs/train_kaggle.yaml` | Full run: train-clean-100 → dev-clean, 60 epochs max, lr 1.5e-3, 400 s audio per batch, early stopping patience 8, stop after 11 h. |
| `configs/train_kaggle_fast.yaml` | **Fast run (used by the notebook): 1-2 h on a T4.** Same model; random 50 h subset of train-clean-100 (all speakers, fixed seed); validation on **all** of dev-clean every epoch; warmup 500; checkpoints every 10 min; hard stop at 2 h. Epochs set from the speed measurement. |
| `scripts/estimate_time.py` | Times 60 real training steps + part of a validation pass on the current GPU, prints minutes per epoch and `RECOMMENDED: --epochs N` for a time budget. Saves nothing. |
| `configs/train_local_smoke.yaml` | Local CPU pipeline check on dev-clean (1 short epoch + validation). |
| `scripts/package_for_kaggle.py` | Builds `dist/speechtotext_code.zip` (code only, ~64 KB) to upload to Kaggle. |
| `notebooks/kaggle_train.ipynb` | Kaggle notebook: code setup → GPU check → tests → data → model check → learning check → smoke run → full training → plots + sample transcripts. |

Checkpoints (in the run folder): `best_model.pt` - weights + config + vocabulary of
the epoch with the lowest validation WER (~13 MB, used by the app); `last.pt` -
everything needed to resume (weights, optimizer, scheduler, scaler, RNG states,
position in the epoch, history; ~39 MB).

Local smoke test:
```powershell
.\.venv\Scripts\python.exe scripts\train.py --config configs\train_local_smoke.yaml
```

### Kaggle: exact steps

**One-time setup (on the laptop)**
```powershell
cd C:\AI_Development\SpeechToText
.\.venv\Scripts\python.exe -m pytest tests -q          # everything green first
.\.venv\Scripts\python.exe scripts\package_for_kaggle.py
# -> dist\speechtotext_code.zip
```
1. kaggle.com → **Datasets → New Dataset** → upload `dist\speechtotext_code.zip`,
   title e.g. `speechtotext-code`, keep it **Private** → Create.
2. kaggle.com → **Code → New Notebook** → **File → Import Notebook** → upload
   `notebooks\kaggle_train.ipynb`.
3. In the notebook's right panel:
   - **Settings → Accelerator:** `GPU T4 x2` (or `GPU P100`). Phone verification is required for GPUs.
   - **Settings → Internet:** On.
   - **Input → Add Input:** your `speechtotext-code` dataset. Optional: a Kaggle dataset
     that already contains LibriSpeech `train-clean-100` - it is used in place, which
     saves the ~6.3 GB download.

The notebook uses the **fast config** (`configs/train_kaggle_fast.yaml`, target 1-2 h of training).

**One committed run (`RUN_FULL_TRAINING = True`, `EPOCHS = "auto"`)** - set
`RUN_FULL_TRAINING = True` in the first cell, then **Save Version → Save & Run All (Commit)**
(the browser can be closed). In order:
1. **Step 1 - build check:** the notebook carries the fingerprint of the code it belongs to
   (`EXPECTED_FINGERPRINT`, written by `package_for_kaggle.py`). If the uploaded zip is a
   different build, the run stops here.
2. **Steps 2-3:** GPU check and the 3 GPU unit tests (fp16 features, fp16 model, AMP training).
   Training does not start if they fail.
3. **Step 4:** data preparation (~15-25 min; faster with an attached LibriSpeech dataset).
4. **Step 8 - speed measurement on the T4:** 60 real training steps + a quarter of a validation
   pass → minutes per epoch → the number of epochs that fits `TARGET_TRAIN_HOURS` (1.5 h, with a
   10% margin). No guessed number: training refuses to start without a GPU measurement.
   Warmup is capped at 20% of the measured run so the learning rate reaches its peak.
5. **Step 9 - training** with that plan (printed as `PLAN: ...`). Hard time limit:
   `TARGET_TRAIN_HOURS + 0.5` h - then it stops and saves `last.pt`.
   `best_model.pt` is saved whenever validation WER improves (every epoch, all of dev-clean),
   `last.pt` every 10 min and after every epoch.

Progress: the version's **Logs**; results: its **Output** tab → `runs/fast_ctc/`.
Steps 5-7 (model check, learning check, smoke run) are skipped in this run; they passed on the
T4 earlier. With `RUN_FULL_TRAINING = False`, **Run All** is a check run that does all
checks + the speed measurement and trains nothing.

**Continue in the next session** (if training stopped at the time limit):
1. In the notebook: **Add Input → Your Work / Notebook Output Files** → the previous version.
2. Set `RESUME_FROM = "/kaggle/input/<that-output>/runs/fast_ctc/last.pt"`
   (check the exact path in the input panel), keep `RUN_FULL_TRAINING = True`.
3. **Save & Run All** again. No new speed measurement: epochs and warmup are taken from
   `last.pt`. Data is re-prepared (same paths, same 50 h subset), then training resumes exactly
   where it stopped - same epoch, batch, learning rate and history.

**After training** - download `runs/fast_ctc/best_model.pt` (and `history.csv`) from
the Output tab into `checkpoints\` on the laptop for evaluation (Phase 7) and the app (Phase 8).
The longer run (`configs/train_kaggle.yaml`, all 100 h, up to 11 h) is still available:
set `TRAIN_CONFIG` to it.

### Results (local CPU)

- `pytest tests` (current): **156 passed, 3 skipped** (GPU-only: fp16 features, fp16 model, AMP training - they run in notebook step 3 on Kaggle). In a fresh clone without local dev-clean manifests: **155 passed, 4 skipped**.
- Training tests cover: WER/CER equal to `jiwer` on 200 random pairs; LR schedule; no weight decay on biases/norms; early stopping; full train → checkpoints/history; **mid-epoch stop + resume (by step count or by time limit) gives bit-identical weights and identical WER history to an uninterrupted run**; resume refuses a different model config; validation limit `--val-max-dur`; warning when warmup is longer than the run; `--lr` / `--warmup-steps` overrides.
- The code zip extracted to a fresh folder passes the same suite (one more test is skipped there because that copy has no local manifests).
- Local smoke run (dev-clean, 150 clips, 17 steps, CPU): loss 5.12 → 3.12, validation ran, `best_model.pt` 12.9 MB and `last.pt` 38.7 MB written. WER 100% is expected this early (a fresh CTC model outputs only blanks for the first few thousand steps).
- Not testable locally: the `/kaggle/...` paths, the train-clean-100 download on Kaggle and real GPU speed - they are exercised by notebook steps 3-7.

### Pre-flight check before full training

| Check | Result |
|---|---|
| Latest code on Kaggle | `scripts/package_for_kaggle.py` writes `BUILD_INFO.json` with a fingerprint of all packed files; notebook step 1 prints it - it must equal the one printed on the laptop. |
| Tests | Full suite locally (GPU tests skipped); notebook step 3 runs the GPU tests on the GPU. |
| Paths / config | `tests/test_kaggle_readiness.py`: config manifests = the files `kaggle_prepare_data.py` writes, output under `/kaggle/working`, full data (no limits), warmup ends in epoch 1-2, AMP on. |
| Checkpoint + resume | `last.pt` at every epoch end, every 20 min and on stop; resume is bit-identical mid-epoch. **Bug fixed:** a DataLoader drew from the global RNG when created, so a mid-epoch resume diverged slightly (max weight diff ~0.01); loaders now use their own generator. The old test stopped exactly at an epoch boundary and missed it. |
| Session limit | Training time budget = 11 h − notebook time used; stop saves `last.pt`; resume with a wrong `RESUME_FROM` path fails loudly instead of starting fresh. |

### Smoke-run diagnosis (first Kaggle smoke run)

Kaggle smoke run: 1 epoch, 66 steps, train loss 3.64, val loss 2.96, WER 100%,
CER 99.99%, all transcripts empty. `scripts/diagnose_learning.py` (laptop CPU,
24 real dev-clean clips, real training components) found:

| Check | Result |
|---|---|
| Vocabulary: 29 tokens in order, blank = 0 everywhere, 2,393 transcripts round-trip | PASS |
| Gradients: all 60 parameter tensors get finite, non-zero gradients and change after a step | PASS |
| Checkpoint: reloaded `best_model.pt` gives bit-identical log-probs; `evaluate()` == `transcribe()` | PASS |
| **LR replay of the smoke run** (warmup 1000, run 66 steps) | lr only reached **9.9e-5 = 6.6 %** of 1.5e-3 |
| Control: that schedule on the 24 clips | blank frames 91 %, 8 % non-empty → **same symptom** |
| Learning test: lr 1.5e-3, warmup 30, 300 steps | loss 5.98 → 0.31, blank frames 100 %→25 %, CER **0.9 %**, WER 4.7 % |

Learning curve of the test: all-blank at step 30 (loss 3.7, the "blank plateau"),
first characters at step 60 (CER 73 %), CER 23 % at step 120, 0.9 % at step 300;
e.g. `REF/HYP: he had been a prisoner himself`.

**Conclusion:** no decoding, vocabulary, checkpoint or optimizer bug. The empty output
comes from (a) the smoke run ending inside the 1,000-step warmup and (b) normal CTC
behaviour: a from-scratch model first predicts only blanks (val loss ≈ 3 per character)
and needs on the order of 1,000-3,000 steps on varied speech before text appears.
Fix: the smoke cell uses `--warmup-steps 20`, training logs a warning when warmup ≥ run
length, and notebook step 6 runs the learning check on the GPU. The full-run config is
unchanged (warmup 1,000 of ~57,000 steps ≈ 1 epoch). Architecture unchanged.

```powershell
.\.venv\Scripts\python.exe scripts\diagnose_learning.py      # ~8 min on CPU, RESULT: PASS
```

## Web UI (Gradio)

A premium dark web app in `app/` (separate from the training code; it only *uses* `src/`).

| File | Role |
|---|---|
| `app/app.py` | Entry point: layout (header, hero, 3-column studio, sections) and all events |
| `app/backend.py` | Model registry (finds, validates, hot-loads best_model.pt), real inference, audio checks, file info + waveform peaks, TXT export |
| `app/components.py` | HTML building blocks (header, hero, details list, waveform, transcript card, stats) |
| `app/theme.py` | Gradio theme, forced dark mode, clipboard script |
| `app/static/style.css` | Design: navy/black base, purple → electric-blue gradients, glass cards, animations, responsive rules |

Features: sticky glass header with logo + navigation, hero "Turn Your Voice Into Text",
large drag-and-drop upload (WAV / FLAC / MP3), microphone recording with pulsing record /
live "recording" animation, player waveform + gradient waveform timeline, language selector
(English), Transcribe button with spinner + loading skeleton, transcript card, Copy /
Download TXT / Clear, audio details (name, format, duration, sample rate, channels, size)
and insights (words, characters, audio length, processing time). Layout adapts from three
columns to a single column on phones.

**Model connection (no placeholder, no external API):** the app loads our own trained
checkpoint `checkpoints\best_model.pt` (written by `src/train.py`; copy it from the Kaggle
Output tab) - or `--checkpoint PATH` / `STT_CHECKPOINT`. The file is checked on every request
and page load, so a checkpoint copied in while the app runs is picked up, and a newer one is
reloaded. The checkpoint must be a `best_model.pt` of this architecture with the same vocabulary;
otherwise the UI says why it could not be loaded. Inference uses exactly the training
preprocessing (16 kHz mono → `normalize_waveform` → the model's own log-Mel features, eval
mode, greedy CTC decoding).

Until a checkpoint exists the header shows **"Model not trained yet"** and the transcript card
says that no transcription is produced - no text is ever invented.

```powershell
.\.venv\Scripts\python.exe -m pip install -r app\requirements.txt      # gradio 6.32 (UI only)
.\.venv\Scripts\python.exe app\app.py                                  # -> http://127.0.0.1:7860
.\.venv\Scripts\python.exe app\app.py --checkpoint D:\models\best_model.pt   # optional: other location
```

Verification: `tests/test_app.py` (16: app output == model output, not-trained state, hot-load/reload, invalid checkpoints, end-to-end via the server) + `tests/test_app_ui.py` (4); a scripted
Edge browser session passed 27/27 interaction checks (upload, waveform, details, transcribe +
loading state, copy to clipboard, TXT download content, nav scrolling, fake-microphone
recording + animation, input switch resets results, corrupt file message, clear, no JS
errors, no horizontal overflow at 390 px).

## Status

- [x] Phase 1: System check, architecture, project structure
- [x] Phase 2: Environment and dependencies (`requirements.txt`, `scripts/verify_env.py`)
- [x] Phase 3: Dataset download, cleaning and manifests (dev-clean locally; Kaggle pipeline ready)
- [x] Phase 4: Features and tokenizer (log-Mel, SpecAugment, char CTC tokenizer, dataset/batching)
- [x] Phase 5: Model (CNN + 5x BiGRU + CTC, 3.37 M parameters, random init)
- [x] Phase 6: Training pipeline + Kaggle notebook; model trained on a Kaggle GPU (validation WER 35.6 %, CER 12.0 % on dev-clean)
- [ ] Phase 7: Evaluation on a held-out test set (`test-clean`) - not done yet
- [x] Phase 8: Gradio app (local; uses `checkpoints/best_model.pt`)
- [ ] Phase 9: Online deployment - not done

## License and credits

Code: [MIT License](LICENSE).

Training and validation data: [LibriSpeech ASR corpus](https://www.openslr.org/12)
(CC BY 4.0) - V. Panayotov, G. Chen, D. Povey and S. Khudanpur, "LibriSpeech: an ASR corpus
based on public domain audio books", ICASSP 2015. The dataset is not included in this repository.
