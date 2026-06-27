# -*- coding: utf-8 -*-
import streamlit as st
import json
import sys
import os
sys.path.append(os.path.dirname(__file__))

from transcriber import transcribe
from extractor import extract_summary
from analytics import (
    analyse_speaker_sentiment,
    analyse_talk_time,
    extract_keywords,
    build_sentiment_chart,
    build_talktime_chart,
    build_keyword_chart
)
from database import save_meeting, get_all_meetings, search_meetings
from exporter import export_to_docx
from rag import build_index, answer_question
from predictor import predict as predict_completion
from scorer import score_meeting, build_radar_chart, get_grade
from bert_extractor import extract_action_items_bert
from trends import (
    get_meetings_dataframe,
    build_sentiment_trend,
    build_action_item_trend,
    build_duration_chart,
    build_topic_frequency,
    build_keyword_frequency,
    get_summary_stats
)

st.set_page_config(
    page_title="Meeting Summariser",
    page_icon="mic",
    layout="wide"
)

st.sidebar.title("Meeting Summariser")
st.sidebar.caption("AI-powered meeting intelligence")
page = st.sidebar.radio("Navigate", [
    "Process Meeting",
    "Meeting History",
    "Search Meetings",
    "Trends Dashboard"
])

if page == "Process Meeting":
    st.title("Process a Meeting")
    st.caption("Upload audio to get summary, action items, sentiment and keywords.")

    uploaded_file = st.file_uploader("Upload audio file", type=["mp3", "wav", "mp4", "m4a"])

    if uploaded_file:
        with open("temp_audio.mp3", "wb") as f:
            f.write(uploaded_file.read())

        with st.spinner("Transcribing audio..."):
            transcript_data = transcribe("temp_audio.mp3")

        with st.spinner("Analysing meeting..."):
            summary_data = extract_summary(transcript_data["full_text"])

        segments = transcript_data.get("segments", [])
        total_duration = segments[-1]["end"] if segments else 1

        with st.spinner("Detecting speakers..."):
            from diariser import diarise
            segments = diarise("temp_audio.mp3", segments)

        sentiment_data = analyse_speaker_sentiment(segments)
        talktime_data = analyse_talk_time(segments, total_duration)
        keywords = extract_keywords(transcript_data["full_text"])

        with st.spinner("Scoring meeting quality..."):
            meeting_score = score_meeting(
                transcript_data, summary_data,
                sentiment_data, talktime_data, keywords
            )
            st.session_state["meeting_score"] = meeting_score

        with st.spinner("Building RAG index..."):
            index, chunks = build_index(transcript_data)
            st.session_state["rag_index"] = index
            st.session_state["rag_chunks"] = chunks
            st.session_state["rag_summary"] = summary_data
            st.session_state["chat_history"] = []

        meeting_id = save_meeting(
            uploaded_file.name,
            transcript_data,
            summary_data,
            keywords
        )
        st.success(f"Meeting saved to database (ID: {meeting_id})")

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "Summary & Actions",
            "Sentiment & Talk Time",
            "Keywords",
            "Chat with Meeting",
            "Meeting Quality"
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

                sentiment = summary_data.get("sentiment", "Neutral")
                color = "green" if "Positive" in sentiment else "red" if "Negative" in sentiment else "orange"
                st.subheader("Overall Sentiment")
                st.markdown(f":{color}[{sentiment}]")

            with col2:
                st.subheader("Action Items")

                extraction_method = st.radio(
                    "Extraction method",
                    ["LLM (Groq LLaMA)", "Fine-tuned DistilBERT"],
                    horizontal=True
                )

                if extraction_method == "Fine-tuned DistilBERT":
                    with st.spinner("Running BERT extraction..."):
                        bert_items = extract_action_items_bert(
                            transcript_data["full_text"]
                        )
                    if not bert_items:
                        st.info("No action items detected by BERT.")
                    else:
                        for item in bert_items:
                            with st.container(border=True):
                                st.markdown(f"**Task:** {item['sentence']}")
                                st.markdown(f"**Confidence:** {item['confidence']:.0%}")
                                st.caption("Method: Fine-tuned DistilBERT")
                else:
                    for item in summary_data.get("action_items", []):
                        prediction = predict_completion(
                            task=item["task"],
                            owner=item["owner"],
                            deadline=item["deadline"],
                            sentiment=summary_data.get("sentiment", "Neutral")
                        )
                        prob = prediction["probability"]
                        label = prediction["label"]
                        signals = prediction["signals"]
                        color = "green" if prob >= 0.7 else "red" if prob < 0.4 else "orange"

                        with st.container(border=True):
                            st.markdown(f"**Task:** {item['task']}")
                            st.markdown(f"**Owner:** {item['owner']}")
                            st.markdown(f"**Deadline:** {item['deadline']}")
                            st.markdown(f"**Completion probability:** :{color}[{label} - {prob:.0%}]")
                            if signals:
                                st.caption("Signals: " + " · ".join(signals))

            st.divider()
            st.subheader("Download Results")
            col_a, col_b = st.columns(2)

            with col_a:
                st.download_button(
                    label="Download JSON",
                    data=json.dumps(summary_data, indent=2),
                    file_name="meeting_summary.json",
                    mime="application/json"
                )

            with col_b:
                if st.button("Export to Word (.docx)"):
                    with st.spinner("Generating Word document..."):
                        docx_path = export_to_docx(
                            uploaded_file.name,
                            transcript_data,
                            summary_data,
                            keywords
                        )
                    with open(docx_path, "rb") as f:
                        st.download_button(
                            label="Download Word Document",
                            data=f,
                            file_name=os.path.basename(docx_path),
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                        )

        with tab2:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Sentiment per speaker")
                if sentiment_data:
                    st.plotly_chart(
                        build_sentiment_chart(sentiment_data),
                        use_container_width=True
                    )
                    for speaker, data in sentiment_data.items():
                        color = "green" if data["label"] == "Positive" else "red" if data["label"] == "Negative" else "orange"
                        st.markdown(f"**{speaker}**: :{color}[{data['label']}] ({data['average_sentiment']})")

            with col2:
                st.subheader("Talk time distribution")
                if talktime_data:
                    st.plotly_chart(
                        build_talktime_chart(talktime_data),
                        use_container_width=True
                    )
                    for speaker, data in talktime_data.items():
                        st.markdown(f"**{speaker}**: {data['percentage']}% ({data['seconds']}s)")
                        if data["dominant"]:
                            st.warning(f"{speaker} dominated the meeting (>70%)")

        with tab3:
            st.subheader("Top keywords")
            st.plotly_chart(
                build_keyword_chart(keywords),
                use_container_width=True
            )
            st.subheader("Keyword table")
            st.dataframe(
                {"Keyword": [k["keyword"] for k in keywords],
                 "TF-IDF Score": [k["score"] for k in keywords]},
                use_container_width=True
            )

        with tab4:
            st.subheader("Chat with your meeting")
            st.caption("Ask anything about this meeting - powered by RAG + LLaMA")

            if "rag_index" not in st.session_state:
                st.info("Upload and process a meeting first to enable chat.")
            else:
                if "chat_history" not in st.session_state:
                    st.session_state["chat_history"] = []

                for msg in st.session_state["chat_history"]:
                    with st.chat_message(msg["role"]):
                        st.write(msg["content"])

                query = st.chat_input("Ask something about the meeting...")

                if query:
                    with st.chat_message("user"):
                        st.write(query)

                    st.session_state["chat_history"].append({
                        "role": "user", "content": query
                    })

                    with st.chat_message("assistant"):
                        with st.spinner("Searching transcript..."):
                            result = answer_question(
                                query,
                                st.session_state["rag_index"],
                                st.session_state["rag_chunks"],
                                st.session_state["rag_summary"]
                            )
                        answer = result["answer"]
                        st.write(answer)

                        with st.expander("Sources from transcript"):
                            for src in result["sources"]:
                                st.markdown(
                                    f"**[{src['speaker']} at {src['start']}s]** "
                                    f"- score: {src['score']}\n\n{src['text']}"
                                )

                    st.session_state["chat_history"].append({
                        "role": "assistant", "content": answer
                    })

        with tab5:
            st.subheader("Meeting Quality Score")
            st.caption("AI-powered scoring across 5 dimensions with coaching suggestions.")

            score = st.session_state.get("meeting_score", meeting_score)
            scores = score["scores"]
            overall = scores["overall"]
            grade = score["grade"]

            col1, col2, col3 = st.columns(3)
            col1.metric("Overall Score", f"{overall}/100")
            col2.metric("Grade", grade)
            col3.metric("Sentiment Score", f"{scores['sentiment']}/100")

            st.divider()

            col1, col2 = st.columns(2)

            with col1:
                st.plotly_chart(
                    build_radar_chart(scores),
                    use_container_width=True
                )

            with col2:
                st.subheader("Dimension breakdown")
                dimensions = {
                    "Action Density": scores["action_density"],
                    "Time Efficiency": scores["time_efficiency"],
                    "Engagement": scores["engagement"],
                    "Sentiment": scores["sentiment"],
                    "Clarity": scores["clarity"]
                }
                for dim, val in dimensions.items():
                    color = "green" if val >= 70 else "orange" if val >= 50 else "red"
                    st.markdown(f"**{dim}**")
                    st.progress(val / 100)
                    st.markdown(f":{color}[{val}/100]")
                    st.divider()

            st.subheader("AI Coaching Suggestions")
            for i, tip in enumerate(score["coaching"]):
                st.info(f"**Tip {i+1}:** {tip}")

elif page == "Meeting History":
    st.title("Meeting History")
    st.caption("All previously processed meetings stored in the database.")

    meetings = get_all_meetings()

    if not meetings:
        st.info("No meetings processed yet. Go to 'Process Meeting' to get started.")
    else:
        st.metric("Total meetings processed", len(meetings))
        st.divider()

        for m in meetings:
            with st.expander(f"#{m['id']} - {m['filename']} | {m['processed_at']} | {m['sentiment']}"):
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(f"**Summary:** {m['summary']}")
                    st.markdown(f"**Language:** {m['language']}")
                    st.markdown(f"**Duration:** {m['duration_secs']}s")
                    st.markdown(f"**Topics:** {', '.join(m['topics'])}")

                with col2:
                    st.markdown("**Action Items:**")
                    for item in m["action_items"]:
                        st.markdown(
                            f"- {item['task']} -> "
                            f"*{item['owner']}* by *{item['deadline']}*"
                        )
                    st.markdown("**Keywords:**")
                    st.write(", ".join(m["keywords"]))

elif page == "Search Meetings":
    st.title("Search Meetings")
    st.caption("Search across all meeting transcripts, summaries and topics.")

    query = st.text_input("Enter search term",
                          placeholder="e.g. budget, product launch, John...")

    if query:
        results = search_meetings(query)
        if not results:
            st.warning(f"No meetings found for '{query}'")
        else:
            st.success(f"Found {len(results)} meeting(s)")
            for r in results:
                with st.expander(f"#{r['id']} - {r['filename']} | {r['processed_at']}"):
                    st.markdown(f"**Summary:** {r['summary']}")
                    st.markdown(f"**Sentiment:** {r['sentiment']}")
                    st.markdown(f"**Topics:** {', '.join(r['topics'])}")

elif page == "Trends Dashboard":
    st.title("Trends Dashboard")
    st.caption("Patterns and insights across all your processed meetings.")

    df = get_meetings_dataframe()

    if df is None or len(df) == 0:
        st.info("No meetings processed yet. Go to 'Process Meeting' to get started.")
    else:
        stats = get_summary_stats(df)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total meetings", stats["total_meetings"])
        col2.metric("Total action items", stats["total_action_items"])
        col3.metric("At risk items", stats["at_risk_items"])
        col4.metric("Avg duration", f"{stats['avg_duration_mins']} min")

        st.divider()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Most common sentiment", stats["most_common_sentiment"])
        with col2:
            st.metric("Most active day", stats["most_active_day"])

        st.divider()

        st.plotly_chart(build_sentiment_trend(df), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(build_action_item_trend(df), use_container_width=True)
        with col2:
            st.plotly_chart(build_duration_chart(df), use_container_width=True)

        topic_fig = build_topic_frequency(df)
        if topic_fig:
            st.plotly_chart(topic_fig, use_container_width=True)

        keyword_fig = build_keyword_frequency(df)
        if keyword_fig:
            st.plotly_chart(keyword_fig, use_container_width=True)

        st.divider()
        st.subheader("Raw meeting data")
        st.dataframe(
            df[["filename", "processed_at", "sentiment",
                "duration_secs", "action_count", "at_risk_count"]],
            use_container_width=True
        )