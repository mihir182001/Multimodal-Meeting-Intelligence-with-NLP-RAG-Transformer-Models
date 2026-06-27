# -*- coding: utf-8 -*-
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from database import get_all_meetings


def get_meetings_dataframe():
    """
    Loads all meetings from DB and returns a clean pandas DataFrame.
    """
    meetings = get_all_meetings()
    if not meetings:
        return None

    rows = []
    for m in meetings:
        action_items = m.get("action_items", [])
        at_risk = sum(1 for a in action_items
                      if a.get("owner", "Unknown").lower() == "unknown"
                      or a.get("deadline", "").lower() in ["not specified", ""])

        rows.append({
            "id":              m["id"],
            "filename":        m["filename"],
            "processed_at":    pd.to_datetime(m["processed_at"]),
            "duration_secs":   m["duration_secs"],
            "sentiment":       m["sentiment"],
            "topics":          m["topics"],
            "keywords":        m["keywords"],
            "action_count":    len(action_items),
            "at_risk_count":   at_risk,
            "language":        m.get("language", "unknown"),
        })

    return pd.DataFrame(rows)


def build_sentiment_trend(df):
    """
    Line chart of sentiment over time.
    """
    sentiment_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
    df = df.copy()
    df["sentiment_score"] = df["sentiment"].map(sentiment_map).fillna(0)
    df = df.sort_values("processed_at")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["processed_at"],
        y=df["sentiment_score"],
        mode="lines+markers",
        name="Sentiment",
        line=dict(color="#378ADD", width=2),
        marker=dict(size=8),
        text=df["filename"],
        hovertemplate="<b>%{text}</b><br>Sentiment: %{y}<extra></extra>"
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="#888780", opacity=0.5)
    fig.update_layout(
        title="Meeting sentiment over time",
        yaxis=dict(tickvals=[-1, 0, 1],
                   ticktext=["Negative", "Neutral", "Positive"],
                   range=[-1.5, 1.5]),
        xaxis_title="Date",
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=350
    )
    return fig


def build_action_item_trend(df):
    """
    Bar chart of action items per meeting with at-risk overlay.
    """
    df = df.sort_values("processed_at")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["filename"],
        y=df["action_count"],
        name="Total action items",
        marker_color="#1D9E75"
    ))
    fig.add_trace(go.Bar(
        x=df["filename"],
        y=df["at_risk_count"],
        name="At risk",
        marker_color="#E24B4A"
    ))
    fig.update_layout(
        title="Action items per meeting",
        barmode="overlay",
        xaxis_title="Meeting",
        yaxis_title="Count",
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=350,
        legend=dict(orientation="h", y=1.1)
    )
    return fig


def build_duration_chart(df):
    """
    Bar chart of meeting durations.
    """
    df = df.sort_values("processed_at")
    df["duration_mins"] = (df["duration_secs"] / 60).round(1)

    fig = go.Figure(go.Bar(
        x=df["filename"],
        y=df["duration_mins"],
        marker_color="#534AB7",
        text=df["duration_mins"].astype(str) + " min",
        textposition="outside"
    ))
    fig.update_layout(
        title="Meeting duration over time",
        xaxis_title="Meeting",
        yaxis_title="Duration (minutes)",
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=350
    )
    return fig


def build_topic_frequency(df):
    """
    Bar chart of most recurring topics across all meetings.
    """
    topic_freq = {}
    for topics in df["topics"]:
        for topic in topics:
            topic = topic.lower().strip()
            topic_freq[topic] = topic_freq.get(topic, 0) + 1

    if not topic_freq:
        return None

    sorted_topics = sorted(topic_freq.items(), key=lambda x: x[1], reverse=True)[:10]
    topics, counts = zip(*sorted_topics)

    fig = go.Figure(go.Bar(
        x=counts,
        y=topics,
        orientation="h",
        marker_color="#BA7517"
    ))
    fig.update_layout(
        title="Most recurring topics across all meetings",
        xaxis_title="Frequency",
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=350,
        yaxis=dict(autorange="reversed")
    )
    return fig


def build_keyword_frequency(df):
    """
    Most frequent keywords across all meetings.
    """
    keyword_freq = {}
    for keywords in df["keywords"]:
        for kw in keywords:
            kw = kw.lower().strip()
            keyword_freq[kw] = keyword_freq.get(kw, 0) + 1

    if not keyword_freq:
        return None

    sorted_kws = sorted(keyword_freq.items(), key=lambda x: x[1], reverse=True)[:15]
    kws, counts = zip(*sorted_kws)

    fig = go.Figure(go.Bar(
        x=counts,
        y=kws,
        orientation="h",
        marker_color="#7F77DD"
    ))
    fig.update_layout(
        title="Most frequent keywords across all meetings",
        xaxis_title="Frequency",
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=400,
        yaxis=dict(autorange="reversed")
    )
    return fig


def get_summary_stats(df):
    """
    Returns key summary statistics across all meetings.
    """
    sentiment_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
    avg_sentiment = df["sentiment"].map(sentiment_map).mean()

    return {
        "total_meetings":     len(df),
        "total_duration_hrs": round(df["duration_secs"].sum() / 3600, 2),
        "avg_duration_mins":  round(df["duration_secs"].mean() / 60, 1),
        "total_action_items": int(df["action_count"].sum()),
        "at_risk_items":      int(df["at_risk_count"].sum()),
        "avg_sentiment":      round(avg_sentiment, 2),
        "most_common_sentiment": df["sentiment"].mode()[0] if len(df) > 0 else "N/A",
        "most_active_day":    df["processed_at"].dt.day_name().mode()[0] if len(df) > 0 else "N/A",
    }


if __name__ == "__main__":
    df = get_meetings_dataframe()
    if df is not None:
        stats = get_summary_stats(df)
        print("Summary stats:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
    else:
        print("No meetings in database yet.")