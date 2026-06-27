import os
import json
import re
from collections import defaultdict
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
import plotly.graph_objects as go
import plotly.express as px

def analyse_speaker_sentiment(segments: list) -> dict:
    """
    Analyses sentiment per speaker across transcript segments.
    Returns sentiment scores and timeline per speaker.
    """
    speaker_data = defaultdict(list)

    for seg in segments:
        text = seg.get("text", "")
        speaker = seg.get("speaker", "Speaker")
        start = seg.get("start", 0)

        blob = TextBlob(text)
        score = round(blob.sentiment.polarity, 3)

        speaker_data[speaker].append({
            "time": round(start, 1),
            "score": score,
            "text": text
        })

    result = {}
    for speaker, turns in speaker_data.items():
        scores = [t["score"] for t in turns]
        avg = round(sum(scores) / len(scores), 3)
        label = "Positive" if avg > 0.1 else "Negative" if avg < -0.1 else "Neutral"
        result[speaker] = {
            "average_sentiment": avg,
            "label": label,
            "timeline": turns
        }

    return result


def analyse_talk_time(segments: list, total_duration: float) -> dict:
    """
    Calculates talk time percentage per speaker.
    """
    speaker_time = defaultdict(float)

    for seg in segments:
        speaker = seg.get("speaker", "Speaker")
        duration = seg.get("end", 0) - seg.get("start", 0)
        speaker_time[speaker] += duration

    result = {}
    for speaker, time in speaker_time.items():
        pct = round((time / total_duration) * 100, 1) if total_duration > 0 else 0
        result[speaker] = {
            "seconds": round(time, 1),
            "percentage": pct,
            "dominant": pct > 70
        }

    return result


def extract_keywords(full_text: str, top_n: int = 15) -> list:
    """
    Extracts top keywords using TF-IDF on sentence chunks.
    """
    sentences = [s.strip() for s in full_text.split(".") if len(s.strip()) > 10]

    if len(sentences) < 2:
        words = [w.lower() for w in full_text.split()
                 if len(w) > 4 and w.isalpha()]
        freq = defaultdict(int)
        for w in words:
            freq[w] += 1
        sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return [{"keyword": w, "score": round(c/len(words), 4)}
                for w, c in sorted_words[:top_n]]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=top_n,
        ngram_range=(1, 2)
    )
    vectorizer.fit_transform(sentences)
    scores = zip(
        vectorizer.get_feature_names_out(),
        vectorizer.idf_
    )
    sorted_keywords = sorted(scores, key=lambda x: x[1], reverse=True)

    return [{"keyword": kw, "score": round(sc, 4)}
            for kw, sc in sorted_keywords[:top_n]]


def build_sentiment_chart(sentiment_data: dict) -> go.Figure:
    """
    Returns a Plotly bar chart of average sentiment per speaker.
    """
    speakers = list(sentiment_data.keys())
    scores = [sentiment_data[s]["average_sentiment"] for s in speakers]
    colors = ["#1D9E75" if s > 0.1 else "#E24B4A" if s < -0.1
              else "#BA7517" for s in scores]

    fig = go.Figure(go.Bar(
        x=speakers,
        y=scores,
        marker_color=colors,
        text=[f"{s:.2f}" for s in scores],
        textposition="outside"
    ))
    fig.update_layout(
        title="Average sentiment per speaker",
        yaxis_title="Sentiment score (-1 to +1)",
        yaxis=dict(range=[-1, 1]),
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=350
    )
    return fig


def build_talktime_chart(talktime_data: dict) -> go.Figure:
    """
    Returns a Plotly pie chart of talk time distribution.
    """
    speakers = list(talktime_data.keys())
    percentages = [talktime_data[s]["percentage"] for s in speakers]

    fig = px.pie(
        names=speakers,
        values=percentages,
        title="Talk time distribution",
        color_discrete_sequence=["#378ADD", "#1D9E75", "#BA7517", "#D4537E"]
    )
    fig.update_layout(height=350)
    return fig


def build_keyword_chart(keywords: list) -> go.Figure:
    """
    Returns a horizontal bar chart of top keywords.
    """
    kws = [k["keyword"] for k in keywords[:10]]
    scores = [k["score"] for k in keywords[:10]]

    fig = go.Figure(go.Bar(
        x=scores,
        y=kws,
        orientation="h",
        marker_color="#534AB7"
    ))
    fig.update_layout(
        title="Top keywords (TF-IDF)",
        xaxis_title="TF-IDF score",
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=350,
        yaxis=dict(autorange="reversed")
    )
    return fig


if __name__ == "__main__":
    test_segments = [
        {"speaker": "John", "start": 0, "end": 15,
         "text": "We need to finalize the Q3 report by Friday. I am very confident we can do this."},
        {"speaker": "Sarah", "start": 15, "end": 35,
         "text": "I will handle the financial section. The numbers look great this quarter."},
        {"speaker": "John", "start": 35, "end": 50,
         "text": "We also decided to move the product launch to August. I am worried about the timeline."},
        {"speaker": "Sarah", "start": 50, "end": 60,
         "text": "I will inform the marketing team today about the new launch date."},
    ]

    full_text = " ".join([s["text"] for s in test_segments])

    print("--- Sentiment Analysis ---")
    sentiment = analyse_speaker_sentiment(test_segments)
    print(json.dumps(sentiment, indent=2))

    print("\n--- Talk Time ---")
    talktime = analyse_talk_time(test_segments, total_duration=60)
    print(json.dumps(talktime, indent=2))

    print("\n--- Keywords ---")
    keywords = extract_keywords(full_text)
    for k in keywords[:5]:
        print(f"  {k['keyword']}: {k['score']}")