"""MeetingAI: Intelligent Meeting Assistant — Streamlit GUI Application.

Features (Sections 3, 6 & 8 Bonus):
  - WAV / MP3 upload (and optional microphone capture) + built-in audio playback
  - Normalized 16 kHz mono Waveform (with VAD regions), Log Spectrogram & MFCC display
  - Speaker count selection (2-4 speakers) & configurable energy-based VAD threshold
  - Model choice: Baseline Whisper (openai/whisper-small.en), Fine-Tuned AMI Whisper,
    Bonus Multilingual Auto-Language Whisper (NO manual language selection), plus
    an Offline Dummy Mode for zero-download UI testing
  - Searchable speaker-labeled, timestamped transcript (with detected language in Bonus mode)
  - One-click TXT and JSON transcript export
  - Graceful handling of empty speech (silent audio) and invalid/corrupt audio files
"""

from __future__ import annotations

import html
import re
import matplotlib.pyplot as plt
import streamlit as st

from src.alignment import OVERLAPPING_SPEECH_LIMITATION, search_transcript
from src.audio_processing import (
    AudioLoadError,
    plot_mfcc,
    plot_spectrogram,
    plot_waveform,
)
from src.config import (
    ASRConfig,
    BASELINE_WHISPER_MODEL,
    DEFAULT_FINETUNED_DIR,
    DiarizationConfig,
    MULTILINGUAL_WHISPER_MODEL,
    VADConfig,
)
from src.pipeline import MeetingAIPipeline, MeetingPipelineResult

SPEAKER_BADGE_COLORS = {
    "Speaker 1": "#2563eb",
    "Speaker 2": "#16a34a",
    "Speaker 3": "#d97706",
    "Speaker 4": "#9333ea",
}


def _highlight_text(text: str, query: str) -> str:
    """HTML-escape transcript text and highlight case-insensitive search matches."""
    escaped = html.escape(text)
    q = query.strip()
    if not q:
        return escaped
    pattern = re.compile(re.escape(html.escape(q)), flags=re.IGNORECASE)
    return pattern.sub(
        lambda m: (
            f"<mark style='background-color:#fde047;color:#111827;"
            f"padding:0 2px;border-radius:3px;'>{m.group(0)}</mark>"
        ),
        escaped,
    )


@st.cache_resource(show_spinner="Loading ASR and Speaker Diarization models...")
def load_cached_pipeline(
    model_mode: str,
    finetuned_path: str,
    energy_threshold: float,
    merge_gap_sec: float,
    num_speakers: int,
) -> MeetingAIPipeline:
    """Instantiate and cache MeetingAIPipeline across Streamlit reruns."""
    vad_cfg = VADConfig(
        energy_threshold=energy_threshold,
        merge_gap_sec=merge_gap_sec,
    )
    asr_cfg = ASRConfig(
        model_mode=model_mode,
        finetuned_model_path=finetuned_path,
    )
    diar_cfg = DiarizationConfig(num_speakers=num_speakers)
    return MeetingAIPipeline(
        vad_config=vad_cfg,
        asr_config=asr_cfg,
        diarization_config=diar_cfg,
    )


def render_app() -> None:
    st.set_page_config(
        page_title="MeetingAI — Intelligent Meeting Assistant",
        page_icon="🎙️",
        layout="wide",
    )

    st.title("🎙️ MeetingAI : Intelligent Meeting Assistant")
    st.caption(
        "Speech Activity Detection • Whisper ASR (Baseline, AMI Fine-Tuned & Auto-Multilingual) "
        "• Frozen ECAPA-TDNN + K-Means Speaker Diarization"
    )

    # -----------------------------------------------------------------------
    # Sidebar Configuration
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("⚙️ Pipeline Settings")

        model_choice_label = st.radio(
            "Speech Recognition Model",
            options=[
                "Baseline Whisper (whisper-small.en)",
                "Fine-Tuned Whisper (AMI Corpus)",
                "Bonus: Auto-Language Multilingual",
                "Offline Demo Mode (No Downloads)",
            ],
            index=0,
            help=(
                "Select Baseline pretrained Whisper, your AMI fine-tuned checkpoint, "
                "Bonus automatic language detection & transcription (zero manual language "
                "selection), or Offline Demo Mode for instant testing."
            ),
        )

        label_to_mode = {
            "Baseline Whisper (whisper-small.en)": "baseline",
            "Fine-Tuned Whisper (AMI Corpus)": "finetuned",
            "Bonus: Auto-Language Multilingual": "multilingual",
            "Offline Demo Mode (No Downloads)": "dummy",
        }
        selected_mode = label_to_mode[model_choice_label]

        finetuned_path = str(DEFAULT_FINETUNED_DIR)
        if selected_mode == "finetuned":
            finetuned_path = st.text_input(
                "Fine-Tuned Checkpoint Path / Hub ID",
                value=str(DEFAULT_FINETUNED_DIR),
                help="Local folder or Hugging Face repo ID containing your fine-tuned Whisper or LoRA adapter.",
            )
        elif selected_mode == "multilingual":
            st.info(
                f"🌐 Auto-Language mode (`{MULTILINGUAL_WHISPER_MODEL}`): "
                "Language is detected automatically from each speech chunk — "
                "no manual language selection required."
            )
        elif selected_mode == "baseline":
            st.caption(f"Checkpoint: `{BASELINE_WHISPER_MODEL}`")

        st.divider()
        st.subheader("👥 Speaker Diarization")
        num_speakers = st.select_slider(
            "Number of Speakers",
            options=[2, 3, 4],
            value=4,
            help="K-means cluster count (2–4 speakers) applied to L2-normalized 1.5s ECAPA-TDNN windows.",
        )

        st.divider()
        st.subheader("🎚️ Energy-Based VAD")
        energy_threshold = st.slider(
            "RMS Energy Threshold",
            min_value=0.001,
            max_value=0.100,
            value=0.002,
            step=0.001,
            format="%.3f",
            help="Short-frame (25 ms window, 10 ms hop) normalized RMS energy threshold (0.002 recommended for full AMI meetings).",
        )
        merge_gap_sec = st.slider(
            "Merge Gap (seconds)",
            min_value=0.10,
            max_value=1.50,
            value=0.40,
            step=0.05,
            help="Nearby speech intervals separated by at most this gap are merged; long intervals are split <= 30s.",
        )

        with st.expander("ℹ️ Simultaneous Speech Limitation"):
            st.write(OVERLAPPING_SPEECH_LIMITATION)

    # -----------------------------------------------------------------------
    # Audio Input Section (Upload WAV / MP3 or Optional Microphone)
    # -----------------------------------------------------------------------
    input_col, action_col = st.columns([3, 1])
    with input_col:
        uploaded_file = st.file_uploader(
            "Upload Meeting Audio (WAV or MP3)",
            type=["wav", "mp3"],
            help="Upload a mixed English (or multilingual) meeting recording in .wav or .mp3 format.",
        )
        mic_recording = None
        if hasattr(st, "audio_input"):
            with st.expander("🎤 Or record a short demo clip via Microphone"):
                mic_recording = st.audio_input("Record meeting audio")

    active_upload = uploaded_file if uploaded_file is not None else mic_recording

    if active_upload is None:
        st.info(
            "👆 Upload a **WAV** or **MP3** meeting recording above to view acoustic features, "
            "run VAD + speaker diarization, and generate a searchable transcript."
        )
        return

    raw_bytes = active_upload.getvalue()
    upload_name = getattr(active_upload, "name", "recording.wav") or "recording.wav"
    audio_mime = "audio/mpeg" if upload_name.lower().endswith(".mp3") else "audio/wav"

    st.subheader(f"🔊 Audio Playback — `{upload_name}`")
    st.audio(raw_bytes, format=audio_mime)

    with action_col:
        st.write("")
        st.write("")
        run_clicked = st.button(
            "🚀 Process Meeting Audio",
            type="primary",
            use_container_width=True,
        )

    # Session state key tied to file identity + settings when Process is clicked
    state_sig = (
        f"{upload_name}:{len(raw_bytes)}:{selected_mode}:{finetuned_path}:"
        f"{num_speakers}:{energy_threshold:.3f}:{merge_gap_sec:.2f}"
    )

    if run_clicked:
        try:
            pipeline = load_cached_pipeline(
                model_mode=selected_mode,
                finetuned_path=finetuned_path,
                energy_threshold=energy_threshold,
                merge_gap_sec=merge_gap_sec,
                num_speakers=num_speakers,
            )
            with st.spinner("Running VAD, Whisper ASR, ECAPA-TDNN Diarization & Alignment..."):
                result = pipeline.process_audio(
                    source=raw_bytes,
                    filename_hint=upload_name,
                    num_speakers=num_speakers,
                )
            st.session_state["meetingai_result"] = result
            st.session_state["meetingai_sig"] = state_sig
            st.session_state["meetingai_filename"] = upload_name
        except AudioLoadError as err:
            st.session_state.pop("meetingai_result", None)
            st.error(f"❌ Invalid Audio File: {err}")
            return
        except FileNotFoundError as err:
            st.session_state.pop("meetingai_result", None)
            st.error(f"❌ Model Checkpoint Not Found: {err}")
            return
        except Exception as err:
            st.session_state.pop("meetingai_result", None)
            st.error(f"❌ Processing Error: {err}")
            return

    result_obj: MeetingPipelineResult | None = st.session_state.get("meetingai_result")
    if result_obj is None:
        st.caption("Click **🚀 Process Meeting Audio** to run analysis and transcription.")
        return

    if st.session_state.get("meetingai_sig") != state_sig:
        st.warning(
            "Settings or uploaded file changed since last run. "
            "Click **🚀 Process Meeting Audio** to refresh results."
        )

    # -----------------------------------------------------------------------
    # Summary Metrics Banner
    # -----------------------------------------------------------------------
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Duration", f"{result_obj.duration_sec:.1f} s")
    m2.metric("VAD Chunks (<=30s)", str(len(result_obj.vad_chunks)))
    unique_spks = len({e.speaker for e in result_obj.transcript})
    m3.metric("Detected Speakers", f"{unique_spks} / {result_obj.num_speakers_requested}")
    m4.metric("Transcript Turns", str(len(result_obj.transcript)))
    m5.metric("Processing Time", f"{result_obj.processing_time_sec:.2f} s")

    # -----------------------------------------------------------------------
    # Acoustic Feature Display (Waveform, Spectrogram, MFCC)
    # -----------------------------------------------------------------------
    st.subheader("📊 Acoustic Feature Analysis (16 kHz Normalized Mono)")
    tab_wave, tab_spec, tab_mfcc = st.tabs(
        ["📈 Waveform & VAD", "🌈 Log-Power Spectrogram", "🎛️ MFCC (13 Coeffs)"]
    )

    with tab_wave:
        fig_w = plot_waveform(
            result_obj.audio,
            sr=result_obj.sample_rate,
            vad_chunks=result_obj.vad_chunks,
        )
        st.pyplot(fig_w, use_container_width=True)
        plt.close(fig_w)

    with tab_spec:
        fig_s = plot_spectrogram(result_obj.audio, sr=result_obj.sample_rate)
        st.pyplot(fig_s, use_container_width=True)
        plt.close(fig_s)

    with tab_mfcc:
        fig_m = plot_mfcc(result_obj.audio, sr=result_obj.sample_rate)
        st.pyplot(fig_m, use_container_width=True)
        plt.close(fig_m)

    # -----------------------------------------------------------------------
    # Searchable Speaker-Attributed Transcript & Export (TXT / JSON)
    # -----------------------------------------------------------------------
    st.subheader("📝 Meeting Transcript")

    if result_obj.is_empty_speech:
        st.warning(
            "⚠️ No speech activity was detected in this audio recording. "
            "If the recording contains quiet speech, try lowering the **RMS Energy Threshold** "
            "in the sidebar and processing again."
        )

    search_col, filter_col, txt_col, json_col = st.columns([3, 2, 1, 1])
    with search_col:
        search_query = st.text_input(
            "🔍 Search Transcript",
            value="",
            placeholder="Search words, phrases, speaker, language, or timestamp...",
        )
    all_speakers_in_transcript = sorted({e.speaker for e in result_obj.transcript})
    with filter_col:
        selected_speakers = st.multiselect(
            "Filter by Speaker",
            options=all_speakers_in_transcript,
            default=all_speakers_in_transcript,
        )

    stem = upload_name.rsplit(".", 1)[0]
    with txt_col:
        st.write("")
        st.download_button(
            label="⬇️ Export TXT",
            data=result_obj.to_txt(),
            file_name=f"{stem}_transcript.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with json_col:
        st.write("")
        st.download_button(
            label="⬇️ Export JSON",
            data=result_obj.to_json(extra_metadata={"source_file": upload_name}),
            file_name=f"{stem}_transcript.json",
            mime="application/json",
            use_container_width=True,
        )

    if not result_obj.is_empty_speech:
        filtered_entries = search_transcript(
            result_obj.transcript,
            query=search_query,
            speaker_filter=selected_speakers if all_speakers_in_transcript else None,
        )
        st.caption(
            f"Showing **{len(filtered_entries)}** of **{len(result_obj.transcript)}** transcript entries."
        )

        if not filtered_entries:
            st.info("No transcript entries match your current search/filter criteria.")
        else:
            show_lang = result_obj.is_multilingual
            for entry in filtered_entries:
                badge_color = SPEAKER_BADGE_COLORS.get(entry.speaker, "#475569")
                highlighted = _highlight_text(entry.text, search_query)
                lang_badge_html = ""
                if show_lang and entry.language_name:
                    lang_esc = html.escape(entry.language_name)
                    lang_badge_html = (
                        f"<span style='background-color:#0f766e;color:white;"
                        f"padding:2px 8px;border-radius:12px;font-size:0.78rem;"
                        f"margin-right:6px;font-weight:600;'>🌐 {lang_esc}</span>"
                    )

                card_html = (
                    f"<div style='padding:10px 14px;margin-bottom:8px;"
                    f"border-left:4px solid {badge_color};background-color:rgba(148,163,184,0.10);"
                    f"border-radius:6px;'>"
                    f"<div style='margin-bottom:4px;'>"
                    f"<span style='background-color:{badge_color};color:white;"
                    f"padding:2px 9px;border-radius:12px;font-size:0.80rem;"
                    f"font-weight:600;margin-right:6px;'>{html.escape(entry.speaker)}</span>"
                    f"{lang_badge_html}"
                    f"<span style='color:#64748b;font-family:monospace;font-size:0.82rem;'>"
                    f"⏱️ {html.escape(entry.timestamp_label)}</span>"
                    f"</div>"
                    f"<div style='font-size:0.98rem;line-height:1.45;'>{highlighted}</div>"
                    f"</div>"
                )
                st.markdown(card_html, unsafe_allow_html=True)


if __name__ == "__main__":
    render_app()
