# MeetingAI : Intelligent Meeting Assistant

An end-to-end Python speech recognition and speaker diarization application for English (and Bonus Auto-Language Multilingual) meeting recordings, built on the **AMI Meeting Corpus** (`ES2002`–`ES2016`), **Whisper** (`openai/whisper-small.en` baseline & AMI LoRA fine-tuned), and frozen **SpeechBrain ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`) + **K-Means** speaker clustering, integrated into an interactive **Streamlit GUI**.

> **📦 Pre-Computed Checkpoints, Split IDs & Evaluation Outputs (Google Drive):**  
> [https://drive.google.com/drive/folders/1nXQsLFIYYfv93ZeiWMrD4ri1g6Or1ZHO?usp=sharing](https://drive.google.com/drive/folders/1nXQsLFIYYfv93ZeiWMrD4ri1g6Or1ZHO?usp=sharing)  
> Contains the fine-tuned Whisper checkpoint (`checkpoints/whisper-small-en-ami-best/`), training configuration & summary (`training_config.json`, `training_summary.json`), official split IDs (`data/manifests/splits.json`), held-out evaluation report (`outputs/full_evaluation_report.json`), and speaker-attributed example transcripts (`outputs/example_transcripts/`).

---

## 1. System Pipeline

```mermaid
flowchart TD
    A["Meeting Audio (WAV / MP3 / Microphone)"] --> B["Mono, 16 kHz, Peak Normalization<br/>Waveform / Log-Spectrogram / MFCC Analysis"]
    B --> C["Short-Frame Energy-Based VAD<br/>Merge nearby intervals & split long intervals <= 30s"]
    C --> D["Whisper ASR<br/>(Baseline / AMI Fine-Tuned / Bonus Auto-Multilingual)<br/>Local-to-Meeting Timestamps & Boundary Deduplication"]
    C --> E["Frozen ECAPA-TDNN Embeddings<br/>(1.5s sliding windows, 0.75s hop)"]
    E --> F["L2 Normalization + scikit-learn K-Means (2–4 Speakers)<br/>Merge Adjacent Turns & Anonymous Labels"]
    D --> G["Align Speaker Turns & Recognized Text by Timestamp Overlap<br/>Preserve Chronological Order"]
    F --> G
    G --> H["MeetingAI Streamlit GUI<br/>Audio Playback • Acoustic Plots • Searchable Transcript • TXT / JSON Export"]
```

---

## 2. Repository Structure

```text
MeetingAI/
├── README.md                                  # Architecture, results, Colab & local execution guide
├── requirements.txt                           # Python dependencies
├── pyproject.toml                             # Pytest configuration & package metadata
├── app.py                                     # Streamlit GUI application (WAV/MP3, plots, search, export)
│
├── src/                                       # Core modular library
│   ├── __init__.py
│   ├── config.py                              # AMI fixed splits (44/8/8), paths, model IDs, dataclasses
│   ├── dataset_prep.py                        # AMI downloader, ElementTree XML parser, overlap filter, clip cutter
│   ├── audio_processing.py                    # Mono 16 kHz loader, normalization, Waveform/Spectrogram/MFCC, Energy VAD
│   ├── asr_whisper.py                         # Whisper baseline, fine-tuned (Full/LoRA), Bonus Multilingual & dedup
│   ├── fine_tuning.py                         # AMIWhisperDataset, -100 padded collator, LoRA/Full Seq2SeqTrainer
│   ├── diarization.py                         # 1-2s windowing, frozen ECAPA-TDNN, L2 norm, K-Means, turn merging
│   ├── alignment.py                           # Timestamp-overlap speaker/text alignment, search, TXT/JSON export
│   ├── evaluation.py                          # Text normalizer, WER + RTF comparison, Hungarian speaker agreement
│   └── pipeline.py                            # End-to-end MeetingAIPipeline orchestrator
│
├── scripts/                                   # Command-line entry points (Colab & local)
│   ├── download_ami.py                        # Download 60 ES Mix-Headset WAVs & manual annotations v1.6.2
│   ├── prepare_dataset.py                     # Parse XMLs, cut non-overlapping <=30s clips, write CSV/JSON & splits.json
│   ├── train_whisper.py                       # Fine-tune openai/whisper-small.en (LoRA or Full) on GPU
│   ├── evaluate_system.py                     # Held-out test WER, timing, Hungarian speaker eval & example transcripts
│   └── run_inference.py                       # CLI inference on any WAV/MP3 recording
│
├── notebooks/
│   └── MeetingAI_Colab_Pipeline.ipynb         # Executed Google Colab T4 GPU training & evaluation notebook
│
└── tests/                                     # Offline dummy test suite (ZERO dataset/model downloads!)
    ├── __init__.py
    ├── conftest.py                            # Synthetic multi-speaker WAV, NITE XMLs & offline WhisperProcessor mock
    ├── test_dataset_prep.py                   # Tests split IDs, XML ElementTree parsing, overlap filter, >30s split
    ├── test_audio_processing.py               # Tests 16kHz mono norm, Waveform/Spec/MFCC, VAD merge/split, bad audio
    ├── test_asr_and_finetuning.py             # Tests timestamp offset, boundary dedup, multilingual, -100 label mask
    ├── test_diarization_alignment.py          # Tests 1.5s windows, L2 + K-Means (2-4), turn merge, overlap alignment
    └── test_evaluation_and_pipeline.py        # Tests WER, Hungarian label-matched speaker eval, pipeline & GUI smoke
```

> **Runtime data/output directories** (ignored via `.gitignore` and created automatically when running scripts):
> - `audio/` — Stores the 60 `ES2002a.Mix-Headset.wav` … `ES2016d.Mix-Headset.wav` recordings.
> - `annotations/` — Stores `words/`, `segments/`, and `corpusResources/` from AMI manual annotations `v1.6.2`.
> - `data/clips/` & `data/manifests/` — Cut `<= 30s` non-overlapping WAV clips, CSV/JSON manifests, and `splits.json`.
> - `checkpoints/whisper-small-en-ami-best/` — Best fine-tuned Whisper checkpoint (or LoRA adapter) + `training_config.json`.
> - `outputs/` — `full_evaluation_report.json` and `example_transcripts/`.

---

## 3. Official AMI Edinburgh Scenario-Only Split

All 4 session parts (`a`, `b`, `c`, `d`) are kept together per session (60 mixed headset recordings total):

| Split | Sessions | Recordings | Prepared Non-Overlapping Clips | Usage |
| :--- | :--- | :---: | :---: | :--- |
| **Training** | `ES2002`, `ES2005`–`ES2010`, `ES2012`–`ES2013`, `ES2015`–`ES2016` | **44** | **2,520** | Cut non-overlapping `<= 30s` clips for Whisper fine-tuning |
| **Validation** | `ES2003`, `ES2011` | **8** | **413** | Epoch-level validation WER & best-checkpoint selection |
| **Testing** | `ES2004`, `ES2014` | **8** | *Untouched (276.8 min raw audio)* | Strictly held-out; reference XMLs used **only** for final WER & speaker evaluation |

---

## 4. Experimental Results & Analysis (Google Colab Tesla T4)

All training logs, checkpoints, split manifests, evaluation reports, and example transcripts from the executed [notebooks/MeetingAI_Colab_Pipeline.ipynb](notebooks/MeetingAI_Colab_Pipeline.ipynb) run are hosted at the [Google Drive Output Folder](https://drive.google.com/drive/folders/1nXQsLFIYYfv93ZeiWMrD4ri1g6Or1ZHO?usp=sharing).

### A. Whisper LoRA Fine-Tuning Configuration & Validation WER

`openai/whisper-small.en` (`243,503,616` total parameters) was fine-tuned using **LoRA** (`r=16`, `lora_alpha=32`, `lora_dropout=0.05` on `q_proj` and `v_proj`), training only **`1,769,472` parameters (`0.7267%`)** across `2,520` non-overlapping AMI training clips (`batch_size=8`, `grad_accum=2`, effective batch size `16`, `lr=1e-4`, `warmup_ratio=0.1`, `weight_decay=0.01`, `fp16=True`, total runtime `1,512.8 s` / `~25.2 min` on an NVIDIA Tesla T4).

| Stage | Training Loss | Validation Loss | Validation WER (`413` clean clips) |
| :--- | :---: | :---: | :---: |
| **Epoch 0 (Pretrained Baseline)** | — | — | **18.45%** |
| **Epoch 1** | 0.7372 | 0.3627 | 9.63% |
| **Epoch 2** | 0.5620 | 0.3339 | 8.62% |
| **Epoch 3 (Best: `checkpoint-474`)** | **0.5443** *(avg 0.8513)* | **0.3305** | **8.43%** |

Fine-tuning reduced validation WER on clean non-overlapping meeting speech by **10.02 percentage points** (**54.3% relative WER reduction**) with smooth monotonic convergence and no overfitting.

### B. Held-Out Test Set ASR Comparison (`ES2004a–d`, `ES2014a–d`)

Both models were evaluated end-to-end on the **8 untouched test meetings** (`276.8 minutes` / `4.61 hours` total) using **identical blind energy-based VAD segmentation** (`--energy-threshold 0.002`, yielding `3,461` chunks `<= 30s`), **identical greedy decoding** (`num_beams=1`), and **identical text normalization**, with **zero reference annotations used at test time**:

| Test Meeting | Audio Duration | Blind VAD Chunks | Baseline WER (`whisper-small.en`) | Fine-Tuned WER (AMI LoRA) | Absolute WER Reduction | Baseline Time | Fine-Tuned Time* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ES2004a` | 17.5 min | 227 | 29.61% | **23.01%** | -6.60% | 56.4 s | 94.2 s |
| `ES2004b` | 39.1 min | 437 | 28.97% | **18.23%** | -10.74% | 125.1 s | 233.0 s |
| `ES2004c` | 38.9 min | 516 | 29.89% | **20.54%** | -9.35% | 140.8 s | 224.9 s |
| `ES2004d` | 37.0 min | 482 | 35.94% | **28.79%** | -7.15% | 113.3 s | 198.0 s |
| `ES2014a` | 19.2 min | 279 | 31.03% | **21.19%** | -9.84% | 53.1 s | 86.7 s |
| `ES2014b` | 38.7 min | 507 | 34.49% | **23.93%** | -10.56% | 114.6 s | 201.1 s |
| `ES2014c` | 37.9 min | 471 | 38.25% | **29.97%** | -8.28% | 116.2 s | 213.3 s |
| `ES2014d` | 48.5 min | 542 | 40.14% | **27.33%** | -12.81% | 141.3 s | 239.3 s |
| **Total / Corpus** | **276.8 min** | **3,461** | **34.18%** | **24.46%** | **-9.72% (28.44% rel.)** | **860.8 s** *(RTF 0.052)* | **1,490.4 s** *(RTF 0.090)* |

*\*Note on inference speed: During the Colab benchmark, the LoRA adapter executed as an unmerged `PeftModel` wrapper (adding low-rank projection branches on every autoregressive step). `HuggingFaceWhisperBackend` now calls `merge_and_unload()` at load time to fold the LoRA weights directly into the base linear layers, matching baseline inference speed with identical accuracy.*

### C. Speaker Diarization Evaluation (`speechbrain/spkrec-ecapa-voxceleb` + K-Means)

Evaluated across all 8 held-out test meetings against ground-truth AMI speaker timestamps using **Hungarian optimal 1-to-1 label-matched agreement**:

- **Label-Matched Speaker Agreement (Non-Overlapping Speech)**: **81.25%**
- **Label-Matched Speaker Agreement (All Active Speech, incl. Overlaps)**: **82.41%**

### D. Key Findings

1. **Consistent Generalization**: LoRA fine-tuning improved WER on **all 8 held-out test recordings** (by `6.60` to `12.81` percentage points), confirming strong domain adaptation to spontaneous multiparty AMI acoustics, accents, and meeting terminology.
2. **Clean-Clip Validation WER (`8.43%`) vs. Full-Meeting Blind-VAD Test WER (`24.46%`)**: Validation clips exclude overlapping crosstalk and non-lexical segments, whereas full-meeting test evaluation scores blind VAD output against the entire multi-speaker reference transcript (including simultaneous crosstalk/backchannels where single-channel mixed audio superimposes voices).
3. **Energy-VAD Calibration on Long Recordings**: Whole-meeting peak normalization scales by the single loudest transient spike (e.g., cough or mic bump) over 40+ minutes, placing conversational RMS energy around `0.003–0.015`. Setting `--energy-threshold 0.002` prevented quiet speaker turns from being dropped.

---

## 5. How to Run Everything

### A. Local Setup & Offline Dummy Unit Tests

No datasets or pretrained weights are downloaded by the test suite — all 20 tests run completely offline in ~2 seconds using synthetic multi-speaker audio, synthetic AMI NITE XMLs, and mock back-ends:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the offline unit test suite
pytest
```

### B. Training, Evaluation & Inference on Google Colab (GPU)

Open **`notebooks/MeetingAI_Colab_Pipeline.ipynb`** in Google Colab (**Runtime → Change runtime type → T4 GPU**).

- **Hybrid SSD + Google Drive Storage**: Raw WAVs, XMLs, cut training clips, and `HF_HOME` (`/content/hf_cache`) stay on Colab's fast local POSIX disk (avoiding DriveFS small-file I/O overhead and symlink issues), while **manifests, epoch & best checkpoints (`checkpoints/`), and evaluation/inference outputs (`outputs/`)** save directly to `/content/drive/MyDrive/MeetingAI`.
- **Auto-Resume & Auto-Reuse**: `train_whisper.py` saves checkpoints every epoch to Google Drive, automatically resumes from the latest `checkpoint-*` if Colab disconnects mid-run, and automatically reuses the completed checkpoint once finished (pass `--force-retrain` to overwrite).

```bash
# Step 1: Download the 60 AMI Mix-Headset WAVs & manual annotations v1.6.2
python3 scripts/download_ami.py --split all

# Step 2: Parse AMI XMLs & cut non-overlapping <=30s clips (writes splits.json & CSV/JSON manifests)
python3 scripts/prepare_dataset.py

# Step 3: Fine-tune openai/whisper-small.en with LoRA (or --mode full --lr 1e-5)
python3 scripts/train_whisper.py \
    --mode lora \
    --epochs 3 \
    --train-batch-size 8 \
    --eval-batch-size 8 \
    --grad-accum 2

# Step 4: Evaluate Baseline vs. Fine-Tuned WER, speed & ECAPA-TDNN speaker diarization on test set
python3 scripts/evaluate_system.py --energy-threshold 0.002
```

---

### C. Testing via Google Colab Terminal (Streamlit Web UI & CLI)

After mounting Google Drive in one notebook cell (`from google.colab import drive; drive.mount('/content/drive')`), open the **Colab Terminal** (`>_` icon at the bottom-left of Colab) and point the shell to your Google Drive checkpoints:

```bash
cd /content/MeetingAI
export MEETINGAI_DRIVE_DIR="/content/drive/MyDrive/MeetingAI"
export MEETINGAI_CHECKPOINTS_DIR="/content/drive/MyDrive/MeetingAI/checkpoints"
export HF_HOME="/content/hf_cache"
```

#### Option A: Open the Full Streamlit Web UI from Colab Terminal

Run these 3 lines in the Colab Terminal (no signup or token needed):

```bash
wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /tmp/cloudflared && chmod +x /tmp/cloudflared
nohup streamlit run app.py --server.port 8501 --server.headless true --server.maxUploadSize 500 > /tmp/streamlit.log 2>&1 &
/tmp/cloudflared tunnel --url http://localhost:8501
```

Click the printed **`https://....trycloudflare.com`** URL to open the interactive **MeetingAI Streamlit GUI** in your browser backed by Colab's T4 GPU:
- **Upload WAV or MP3** recordings (up to 500 MB) or record via microphone with built-in browser playback.
- **Inspect Acoustic Features**: 16 kHz normalized mono **Waveform** (with shaded VAD intervals), **Log-Power Spectrogram (dB)**, and **13-Coefficient MFCC** plots.
- **Configure Speakers & VAD**: Select **2–4 speakers** for K-means clustering and tune the **RMS Energy Threshold** (`0.002` default) and **Merge Gap**.
- **Choose ASR Model**:
  - `Baseline Whisper (whisper-small.en)`
  - `Fine-Tuned Whisper (AMI Corpus)` *(automatically loads your Google Drive checkpoint)*
  - `Bonus: Auto-Language Multilingual` *(uses `openai/whisper-small` to automatically detect the language of each speech chunk and display `[Language]`, `Speaker`, `Timestamps`, and `Text` — **with no manual language selection**)*
  - `Offline Demo Mode (No Downloads)` *(instant zero-download pipeline test)*
- **Search & Export**: Filter live by keyword or speaker and export to **TXT** or **JSON**. Silent recordings and corrupt files are handled gracefully.

#### Option B: Test Directly in the Colab Terminal via CLI (`scripts/run_inference.py`)

If you want to test transcription + speaker diarization purely inside the Colab Terminal on any `.wav` or `.mp3` file:

```bash
# 1. Test your Fine-Tuned AMI Whisper checkpoint + 4-speaker diarization + save plots
python3 scripts/run_inference.py /content/MeetingAI/audio/ES2004a.Mix-Headset.wav \
    --model-mode finetuned \
    --speakers 4 \
    --energy-threshold 0.002 \
    --save-plots

# 2. Test Baseline Whisper on the same recording
python3 scripts/run_inference.py /content/MeetingAI/audio/ES2004a.Mix-Headset.wav \
    --model-mode baseline \
    --speakers 4 \
    --energy-threshold 0.002

# 3. Test Bonus Auto-Language Multilingual mode (zero manual language selection)
python3 scripts/run_inference.py path/to/your_recording.mp3 \
    --model-mode multilingual \
    --speakers 2 \
    --energy-threshold 0.002
```

Prints the timestamped, speaker-labeled transcript directly to the terminal and saves `*_transcript.txt`, `*_transcript.json`, and Waveform / Spectrogram / MFCC `.png` plots to `$MEETINGAI_DRIVE_DIR/outputs/`.

---

## 6. Simultaneous / Overlapping Speech Handling & Limitations

- **During Fine-Tuning Dataset Preparation (`src/dataset_prep.py`)**: All speaker segments across channels `A`–`D` within each meeting are cross-checked for temporal intersection. Any segment overlapping another speaker's interval is flagged (`is_overlapping = True`) and **excluded** from Whisper fine-tuning clips so training pairs contain clean single-speaker speech.
- **At Inference Time (`src/diarization.py` & `src/alignment.py`)**: Because MeetingAI operates on single-channel mixed audio (`*.Mix-Headset.wav` or uploaded WAV/MP3) without blind source separation:
  1. Simultaneous voices add linearly in the waveform and log-Mel spectrogram, causing Whisper to transcribe primarily the acoustically dominant speaker.
  2. Sliding `1.5s` ECAPA-TDNN windows spanning simultaneous speech yield blended speaker embeddings, and hard K-means assigns each window to a single speaker cluster.
  3. Timestamp-overlap alignment assigns each recognized text segment to the speaker turn with maximum temporal overlap.
- **During Speaker Evaluation (`src/evaluation.py`)**: Reference frames with `>= 2` simultaneous active speakers are tracked explicitly (`overlap_speech_ratio`), and Hungarian label-matched speaker agreement is reported **both** on single-speaker regions (`label_matched_accuracy_non_overlap`) and across all active speech (`label_matched_accuracy_all_speech`).
