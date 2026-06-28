# -*- coding: utf-8 -*-
import streamlit as st
import numpy as np
import soundfile as sf
import os
import time
import threading
import queue
from datetime import datetime
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
import av

CHUNK_DIR = os.path.join(os.path.dirname(__file__), "..", "live_chunks")
os.makedirs(CHUNK_DIR, exist_ok=True)

RTC_CONFIGURATION = RTCConfiguration({
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun2.l.google.com:19302"]},
        {
            "urls": ["turn:openrelay.metered.ca:80"],
            "username": "openrelayproject",
            "credential": "openrelayproject"
        },
        {
            "urls": ["turn:openrelay.metered.ca:443"],
            "username": "openrelayproject",
            "credential": "openrelayproject"
        },
        {
            "urls": ["turn:openrelay.metered.ca:443?transport=tcp"],
            "username": "openrelayproject",
            "credential": "openrelayproject"
        }
    ]
})

audio_queue = queue.Queue()


class AudioProcessor:
    def __init__(self):
        self.frames = []
        self.sample_rate = 16000
        self.chunk_duration = 10
        self.chunk_frames = self.sample_rate * self.chunk_duration
        self.accumulated = []
        self.chunk_index = 0
        self.lock = threading.Lock()

    def recv(self, frame: av.AudioFrame) -> av.AudioFrame:
        audio = frame.to_ndarray()

        if audio.ndim > 1:
            audio = audio.mean(axis=0)

        audio = audio.astype(np.float32)
        if audio.max() > 1.0:
            audio = audio / 32768.0

        with self.lock:
            self.accumulated.extend(audio.tolist())

            if len(self.accumulated) >= self.chunk_frames:
                chunk = np.array(self.accumulated[:self.chunk_frames],
                                 dtype=np.float32)
                self.accumulated = self.accumulated[self.chunk_frames:]

                chunk_path = os.path.join(
                    CHUNK_DIR, f"chunk_{self.chunk_index:04d}.wav"
                )
                sf.write(chunk_path, chunk, self.sample_rate)
                audio_queue.put(chunk_path)
                self.chunk_index += 1

        return frame


def transcribe_chunk(chunk_path: str) -> str:
    """Transcribes a single audio chunk using Groq Whisper."""
    import sys
    sys.path.append(os.path.dirname(__file__))
    from transcriber import transcribe

    try:
        result = transcribe(chunk_path)
        return result.get("full_text", "").strip()
    except Exception as e:
        print(f"Transcription error: {e}")
        return ""


def combine_chunks() -> str:
    """Combines all recorded chunks into one audio file."""
    chunk_files = sorted([
        os.path.join(CHUNK_DIR, f)
        for f in os.listdir(CHUNK_DIR)
        if f.endswith(".wav")
    ])

    if not chunk_files:
        return None

    combined = []
    sample_rate = 16000

    for chunk_file in chunk_files:
        data, sr = sf.read(chunk_file)
        combined.extend(data.tolist())

    combined = np.array(combined, dtype=np.float32)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(
        os.path.dirname(__file__), "..",
        f"live_recording_{timestamp}.wav"
    )
    sf.write(output_path, combined, sample_rate)

    for f in chunk_files:
        os.remove(f)

    return output_path


def clear_chunks():
    """Clears all recorded chunks."""
    for f in os.listdir(CHUNK_DIR):
        if f.endswith(".wav"):
            os.remove(os.path.join(CHUNK_DIR, f))


def render_live_meeting():
    """Main render function for the Live Meeting page."""

    st.title("Live Meeting Recorder")
    st.caption("Record your meeting in real time — get instant transcript and full AI analysis on stop.")

    if "live_transcript" not in st.session_state:
        st.session_state["live_transcript"] = ""
    if "live_chunks_processed" not in st.session_state:
        st.session_state["live_chunks_processed"] = 0
    if "recording_start" not in st.session_state:
        st.session_state["recording_start"] = None
    if "live_keywords" not in st.session_state:
        st.session_state["live_keywords"] = []
    if "live_sentiment" not in st.session_state:
        st.session_state["live_sentiment"] = "Neutral"

    col1, col2, col3 = st.columns(3)

    transcript = st.session_state["live_transcript"]
    word_count = len(transcript.split()) if transcript else 0
    duration = 0
    if st.session_state["recording_start"]:
        duration = int(time.time() - st.session_state["recording_start"])

    col1.metric("Words transcribed", word_count)
    col2.metric("Duration", f"{duration // 60}m {duration % 60}s")
    col3.metric("Sentiment", st.session_state["live_sentiment"])

    st.divider()

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Live transcript")

        transcript_box = st.empty()
        transcript_box.text_area(
            "Live transcript",
            value=st.session_state["live_transcript"] or "Waiting for speech...",
            height=300,
            label_visibility="collapsed",
            disabled=True
        )
        st.subheader("Recorder")
        st.caption("Click START to begin recording. Speak clearly into your microphone.")

        processor = AudioProcessor()

        ctx = webrtc_streamer(
            key="live-meeting",
            mode=WebRtcMode.SENDONLY,
            rtc_configuration=RTC_CONFIGURATION,
            audio_receiver_size=1024,
            media_stream_constraints={"audio": True, "video": False},
        )

        if ctx.state.playing:
            if st.session_state["recording_start"] is None:
                st.session_state["recording_start"] = time.time()
                clear_chunks()

            st.markdown("""
                <div style="display:flex;align-items:center;gap:8px;padding:8px 0">
                    <div style="width:12px;height:12px;border-radius:50%;background:#E24B4A;
                    animation:pulse 1s infinite"></div>
                    <span style="font-size:14px;color:#E24B4A;font-weight:500">Recording in progress</span>
                </div>
                <style>
                @keyframes pulse {
                    0%{opacity:1} 50%{opacity:0.3} 100%{opacity:1}
                }
                </style>
            """, unsafe_allow_html=True)

            if ctx.audio_receiver:
                try:
                    audio_frames = ctx.audio_receiver.get_frames(timeout=1)
                    for frame in audio_frames:
                        processor.recv(frame)
                except Exception:
                    pass

            while not audio_queue.empty():
                chunk_path = audio_queue.get()
                text = transcribe_chunk(chunk_path)
                if text:
                    st.session_state["live_transcript"] += " " + text
                    st.session_state["live_chunks_processed"] += 1

                    from textblob import TextBlob
                    blob = TextBlob(st.session_state["live_transcript"])
                    score = blob.sentiment.polarity
                    st.session_state["live_sentiment"] = (
                        "Positive" if score > 0.1
                        else "Negative" if score < -0.1
                        else "Neutral"
                    )

                    transcript_box.text_area(
                        "Live transcript",
                        value=st.session_state["live_transcript"],
                        height=300,
                        label_visibility="collapsed",
                        disabled=True
                    )

            time.sleep(0.5)
            st.rerun()

        else:
            if st.session_state["live_transcript"]:
                st.success("Recording stopped. Click 'Analyse Meeting' to get full report.")

                if st.button("Analyse Meeting", type="primary"):
                    with st.spinner("Combining audio chunks..."):
                        audio_path = combine_chunks()

                    if audio_path:
                        st.session_state["live_audio_path"] = audio_path
                        st.session_state["recording_start"] = None
                        st.success(f"Audio saved. Running full MeetIQ analysis...")
                        st.rerun()
                    else:
                        st.error("No audio recorded. Please try again.")

                if st.button("Clear Recording"):
                    st.session_state["live_transcript"] = ""
                    st.session_state["live_chunks_processed"] = 0
                    st.session_state["recording_start"] = None
                    clear_chunks()
                    st.rerun()

    with col_right:
        st.subheader("Live keywords")

        if st.session_state["live_transcript"]:
            import sys
            sys.path.append(os.path.dirname(__file__))
            from analytics import extract_keywords
            keywords = extract_keywords(st.session_state["live_transcript"])
            for kw in keywords[:8]:
                st.markdown(
                    f'<span style="display:inline-block;background:var(--color-background-secondary);'
                    f'padding:3px 10px;border-radius:10px;font-size:12px;margin:3px">'
                    f'{kw["keyword"]}</span>',
                    unsafe_allow_html=True
                )
        else:
            st.caption("Keywords will appear here as you speak...")

    if "live_audio_path" in st.session_state:
        audio_path = st.session_state.pop("live_audio_path")
        st.divider()
        st.subheader("Full MeetIQ Analysis")

        with st.spinner("Running full pipeline..."):
            import sys
            sys.path.append(os.path.dirname(__file__))
            from transcriber import transcribe
            from extractor import extract_summary
            from analytics import (
                analyse_speaker_sentiment, analyse_talk_time,
                extract_keywords, build_sentiment_chart,
                build_talktime_chart, build_keyword_chart
            )
            from diariser import diarise
            from database import save_meeting

            transcript_data = transcribe(audio_path)
            summary_data    = extract_summary(transcript_data["full_text"])
            segments        = transcript_data.get("segments", [])
            total_duration  = segments[-1]["end"] if segments else 1
            segments        = diarise(audio_path, segments)
            sentiment_data  = analyse_speaker_sentiment(segments)
            talktime_data   = analyse_talk_time(segments, total_duration)
            keywords        = extract_keywords(transcript_data["full_text"])

            meeting_id = save_meeting(
                f"live_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav",
                transcript_data, summary_data, keywords
            )

        st.success(f"Analysis complete — saved to database (ID: {meeting_id})")

        tab1, tab2, tab3 = st.tabs([
            "Summary & Actions", "Sentiment & Talk Time", "Keywords"
        ])

        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Summary")
                st.write(summary_data["summary"])
                st.subheader("Key Decisions")
                for d in summary_data.get("key_decisions", []):
                    st.markdown(f"- {d}")
                st.subheader("Topics")
                st.write(" · ".join(summary_data.get("topics", [])))

            with col2:
                st.subheader("Action Items")
                for item in summary_data.get("action_items", []):
                    with st.container(border=True):
                        st.markdown(f"**Task:** {item['task']}")
                        st.markdown(f"**Owner:** {item['owner']}")
                        st.markdown(f"**Deadline:** {item['deadline']}")

        with tab2:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Sentiment per speaker")
                if sentiment_data:
                    st.plotly_chart(
                        build_sentiment_chart(sentiment_data),
                        use_container_width=True
                    )
            with col2:
                st.subheader("Talk time")
                if talktime_data:
                    st.plotly_chart(
                        build_talktime_chart(talktime_data),
                        use_container_width=True
                    )

        with tab3:
            st.plotly_chart(
                build_keyword_chart(keywords),
                use_container_width=True
            )