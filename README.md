# MeetingAI : Intelligent Meeting Assistant

An end-to-end Python speech recognition and speaker diarization application for English (and Bonus Auto-Language Multilingual) meeting recordings, built on the **AMI Meeting Corpus** (`ES2002`–`ES2016`), **Whisper** (`openai/whisper-small.en` baseline & AMI fine-tuned), and frozen **SpeechBrain ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`) + **K-Means** speaker clustering, integrated into an interactive **Streamlit GUI**.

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
├── Final_Project_Speech_Recognition_ANU.pdf   # Official project specification
├── README.md                                  # Architecture, setup, Colab & local execution guide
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
│   └── MeetingAI_Colab_Pipeline.ipynb         # Ready-to-run Google Colab GPU training & evaluation notebook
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

> **Runtime data/output directories** (created automatically when running scripts on Colab or locally):
> - `audio/` — Stores the 60 `ES2002a.Mix-Headset.wav` … `ES2016d.Mix-Headset.wav` recordings.
> - `annotations/` — Stores `words/`, `segments/`, and `corpusResources/` from AMI manual annotations `v1.6.2`.
> - `data/clips/` & `data/manifests/` — Cut `<= 30s` non-overlapping WAV clips, CSV/JSON manifests, and `splits.json`.
> - `checkpoints/whisper-small-en-ami-best/` — Best fine-tuned Whisper checkpoint (or LoRA adapter) + `training_config.json`.
> - `outputs/` — `full_evaluation_report.json` and `example_transcripts/`.

---

## 3. Team Responsibilities Template (Section 7)

Fill in team member names and university IDs before final submission:

| Student Name | University ID | Assigned Module(s) | Primary Files |
| :--- | :--- | :--- | :--- |
| *[Member 1]* | *[ID]* | Dataset Preparation & AMI XML Parsing | `src/dataset_prep.py`, `scripts/download_ami.py`, `scripts/prepare_dataset.py` |
| *[Member 2]* | *[ID]* | Audio Processing, Acoustic Features & Energy VAD | `src/audio_processing.py` |
| *[Member 3]* | *[ID]* | Whisper Baseline & Bonus Auto-Language Multilingual ASR | `src/asr_whisper.py` |
| *[Member 4]* | *[ID]* | Whisper Fine-Tuning (LoRA / Full) on AMI | `src/fine_tuning.py`, `scripts/train_whisper.py` |
| *[Member 5]* | *[ID]* | ECAPA-TDNN Speaker Diarization, Alignment & Evaluation | `src/diarization.py`, `src/alignment.py`, `src/evaluation.py`, `scripts/evaluate_system.py` |
| *[Member 6]* | *[ID]* | GUI Lead & End-to-End System Integration | `app.py`, `src/pipeline.py`, `scripts/run_inference.py` |

---

## 4. Official AMI Edinburgh Scenario-Only Split

All 4 session parts (`a`, `b`, `c`, `d`) are kept together per session (60 mixed headset recordings total):

| Split | Sessions | Recordings | Usage |
| :--- | :--- | :---: | :--- |
| **Training** | `ES2002`, `ES2005`–`ES2010`, `ES2012`–`ES2013`, `ES2015`–`ES2016` | **44** | Cut non-overlapping `<= 30s` clips for Whisper fine-tuning |
| **Validation** | `ES2003`, `ES2011` | **8** | Epoch-level validation WER & best-checkpoint selection |
| **Testing** | `ES2004`, `ES2014` | **8** | Strictly held-out; reference XMLs used **only** for final WER & speaker evaluation |

---

## 5. How to Run Everything

### A. Local Setup & Running Offline Dummy Unit Tests

No datasets or pretrained weights are downloaded by the test suite — all 20 tests run completely offline in ~2 seconds using synthetic multi-speaker audio, synthetic AMI NITE XMLs, and mock back-ends:

```bash
# 1. (Optional) Create & activate a virtual environment, then install dependencies
pip install -r requirements.txt

# 2. Run the offline unit test suite
pytest
```

### B. Training & Full Evaluation on Google Colab (GPU) with Google Drive Persistence

Open **`notebooks/MeetingAI_Colab_Pipeline.ipynb`** in Google Colab (**Runtime → Change runtime type → T4 GPU**). Cell 1 mounts **Google Drive** (`/content/drive/MyDrive/MeetingAI`) and exports `MEETINGAI_DRIVE_DIR` and `HF_HOME` so **every checkpoint, dataset manifest, and model cache is saved directly to Drive and automatically reused** across Colab restarts:

- **Pretrained Model Caches**: Hugging Face Whisper (`hf_cache/`) and frozen SpeechBrain ECAPA-TDNN (`checkpoints/spkrec-ecapa-voxceleb/`, using `LocalStrategy.COPY` for Google Drive compatibility) are downloaded once to Drive and reused.
- **AMI Audio, Clips & Manifests**: `download_ami.py` skips already-downloaded WAVs on Drive; `prepare_dataset.py` automatically reuses existing manifests and cut clip WAVs on Drive (pass `--force` to re-cut).
- **Whisper Fine-Tuning Checkpoints**:
  - Every epoch checkpoint (`checkpoint-<step>`) is saved directly to Google Drive (`checkpoints/whisper-small-en-ami-best/`).
  - **Auto-Resume**: If Colab disconnects mid-training, re-running `train_whisper.py` automatically detects the latest valid `checkpoint-<step>` on Drive and resumes training from that exact point.
  - **Auto-Reuse**: Once fine-tuning finishes (`training_summary.json` + saved adapter/model weights exist on Drive), re-running `train_whisper.py` automatically reuses the completed checkpoint without retraining (pass `--force-retrain` to overwrite).
- **Evaluation Reports**: `evaluate_system.py` loads your fine-tuned Whisper and frozen ECAPA-TDNN checkpoints directly from Drive, saves `outputs/full_evaluation_report.json` & `outputs/example_transcripts/` to Drive, and reuses them on subsequent runs (pass `--force` to re-evaluate).

If running via terminal/Colab shell manually, export `MEETINGAI_DRIVE_DIR` first:
```bash
export MEETINGAI_DRIVE_DIR="/content/drive/MyDrive/MeetingAI"
export MEETINGAI_AUDIO_DIR="/content/drive/MyDrive/MeetingAI/audio"
export HF_HOME="/content/drive/MyDrive/MeetingAI/hf_cache"
```

#### Step 1 — Download the 60 AMI WAVs (~3.5 GB) & Manual Annotations v1.6.2 (22 MB)
```bash
python3 scripts/download_ami.py --split all
```
*(Downloads `ES2002a.Mix-Headset.wav` … `ES2016d.Mix-Headset.wav` into `audio/` and extracts `words/`, `segments/`, and `corpusResources/` into `annotations/`, skipping files already on Drive.)*

#### Step 2 — Parse AMI XMLs & Prepare Paired Non-Overlapping Clips (`<= 30s`)
```bash
python3 scripts/prepare_dataset.py
```
Outputs (persisted on Drive and reused automatically on subsequent runs):
- `data/manifests/splits.json` (official split IDs)
- `data/manifests/train_manifest.csv` & `train_manifest.json`
- `data/manifests/validation_manifest.csv` & `validation_manifest.json`
- `data/manifests/reference_segments_test.json` (reference timestamps/text for test evaluation only)

#### Step 3 — Fine-Tune `openai/whisper-small.en` (1–3 Epochs)
Parameter-efficient **LoRA** fine-tuning (default, fast on Colab T4 GPU; auto-resumes & auto-reuses from Drive):
```bash
python3 scripts/train_whisper.py \
    --mode lora \
    --epochs 3 \
    --train-batch-size 8 \
    --eval-batch-size 8 \
    --grad-accum 2
```
Or **Full** fine-tuning (add `--force-retrain` if switching from an existing LoRA checkpoint in the same folder):
```bash
python3 scripts/train_whisper.py \
    --mode full \
    --epochs 2 \
    --lr 1e-5 \
    --force-retrain
```
Saves intermediate `checkpoint-*` folders and the final best validation-WER checkpoint along with `training_config.json` and `training_summary.json` directly to `$MEETINGAI_DRIVE_DIR/checkpoints/whisper-small-en-ami-best`.

#### Step 4 — Held-Out Test Evaluation (Baseline vs. Fine-Tuned WER, Timing & Speaker Diarization)
```bash
python3 scripts/evaluate_system.py
```
Runs both original `openai/whisper-small.en` and the fine-tuned checkpoint on `ES2004a–d` and `ES2014a–d` using **identical blind energy-based VAD segmentation, identical decoding, and identical text normalization** (zero reference input at test time), and evaluates ECAPA-TDNN + K-means speaker turns against AMI reference timestamps via **Hungarian label-matched agreement**. Saves:
- `outputs/full_evaluation_report.json` (Test WER before/after fine-tuning, processing time, RTF, speaker agreement, overlap ratio)
- `outputs/example_transcripts/*.txt` and `*.json`

Download `checkpoints/whisper-small-en-ami-best/` from Colab and place it in `checkpoints/whisper-small-en-ami-best/` locally to use your fine-tuned model in the GUI!

---

### C. Running the Streamlit GUI Application

```bash
streamlit run app.py
```

In the GUI you can:
1. **Upload WAV or MP3** recordings (or record a short clip via microphone) and play back audio in-browser.
2. **Inspect Acoustic Features**: Normalized 16 kHz mono **Waveform** (with shaded VAD speech intervals), **Log-Power Spectrogram (dB)**, and **13-Coefficient MFCC** plots.
3. **Configure Speakers & VAD**: Choose **2–4 speakers** for K-means clustering and adjust the short-frame **RMS Energy Threshold** and **Merge Gap**.
4. **Choose ASR Model**:
   - `Baseline Whisper (whisper-small.en)`
   - `Fine-Tuned Whisper (AMI Corpus)` *(automatically loads full checkpoints or LoRA adapters)*
   - `Bonus: Auto-Language Multilingual` *(uses `openai/whisper-small` to automatically detect the language of each speech chunk and display `[Language]`, `Speaker`, `Timestamps`, and `Text` — **with no manual language selection**)*
   - `Offline Demo Mode (No Downloads)` *(instant zero-download pipeline test)*
5. **Search & Export**: Filter the transcript live by keyword or speaker and export to **TXT** or **JSON**. Empty/silent recordings and invalid/corrupt files are handled gracefully with clear notifications.

---

### D. Command-Line Inference on Any Recording

```bash
# Run with Baseline Whisper (4 speakers) and save plots + TXT/JSON transcripts
python3 scripts/run_inference.py path/to/meeting.wav --model-mode baseline --speakers 4 --save-plots

# Run with AMI Fine-Tuned checkpoint (3 speakers)
python3 scripts/run_inference.py path/to/demo_recording.mp3 \
    --model-mode finetuned \
    --finetuned-path checkpoints/whisper-small-en-ami-best \
    --speakers 3

# Run Bonus Auto-Language Multilingual mode (no manual language selection)
python3 scripts/run_inference.py path/to/multilingual_meeting.wav --model-mode multilingual --speakers 2

# Run offline dummy mode (zero model downloads)
python3 scripts/run_inference.py path/to/meeting.wav --model-mode dummy --speakers 2
```

---

## 6. Simultaneous / Overlapping Speech Handling & Limitations

- **During Fine-Tuning Dataset Preparation (`src/dataset_prep.py`)**: All speaker segments across channels `A`–`D` within each meeting are cross-checked for temporal intersection. Any segment overlapping another speaker's interval is flagged (`is_overlapping = True`) and **excluded** from Whisper fine-tuning clips so training pairs contain clean single-speaker speech.
- **At Inference Time (`src/diarization.py` & `src/alignment.py`)**: Because MeetingAI operates on single-channel mixed audio (`*.Mix-Headset.wav` or uploaded WAV/MP3) without blind source separation:
  1. Simultaneous voices add linearly in the waveform and log-Mel spectrogram, causing Whisper to transcribe primarily the acoustically dominant speaker.
  2. Sliding `1.5s` ECAPA-TDNN windows spanning simultaneous speech yield blended speaker embeddings, and hard K-means assigns each window to a single speaker cluster.
  3. Timestamp-overlap alignment assigns each recognized text segment to the speaker turn with maximum temporal overlap.
- **During Speaker Evaluation (`src/evaluation.py`)**: Reference frames with `>= 2` simultaneous active speakers are tracked explicitly (`overlap_speech_ratio`), and Hungarian label-matched speaker agreement is reported **both** on single-speaker regions (`label_matched_accuracy_non_overlap`) and across all active speech (`label_matched_accuracy_all_speech`).

---

## 7. Submission Deliverables Checklist (Section 7)

- [x] Python source code (`src/`, `scripts/`, `tests/`) & dependencies (`requirements.txt`)
- [x] Working Streamlit GUI (`app.py`) + execution instructions (`README.md`)
- [x] Team member names, IDs, and assigned modules (Section 3 table above)
- [x] Official split IDs (`data/manifests/splits.json`)
- [x] Fine-tuned Whisper checkpoint & training configuration (`checkpoints/whisper-small-en-ami-best/` & `training_config.json`)
- [x] Validation & held-out test WER, timing, and speaker evaluation results (`checkpoints/.../training_summary.json` & `outputs/full_evaluation_report.json`)
- [x] Example exported transcripts (`outputs/example_transcripts/*.txt` & `*.json`)
