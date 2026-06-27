# -*- coding: utf-8 -*-
import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def score_meeting(transcript_data: dict, summary_data: dict,
                  sentiment_data: dict, talktime_data: dict,
                  keywords: list) -> dict:
    """
    Scores a meeting on 5 dimensions and returns coaching suggestions.
    """

    segments      = transcript_data.get("segments", [])
    full_text     = transcript_data.get("full_text", "")
    action_items  = summary_data.get("action_items", [])
    decisions     = summary_data.get("key_decisions", [])
    overall_sent  = summary_data.get("sentiment", "Neutral")

    # 1. Action density (0-100)
    total_words       = len(full_text.split())
    actions_with_owner    = sum(1 for a in action_items
                                if a.get("owner", "Unknown").lower() != "unknown")
    actions_with_deadline = sum(1 for a in action_items
                                if a.get("deadline", "").lower()
                                not in ["not specified", ""])
    if not action_items:
        action_score = 20
    else:
        action_score = min(100, int(
            (len(action_items) * 20) +
            (actions_with_owner / len(action_items) * 40) +
            (actions_with_deadline / len(action_items) * 40)
        ))

    # 2. Time efficiency (0-100)
    duration = segments[-1]["end"] if segments else 0
    words_per_min = (total_words / duration * 60) if duration > 0 else 0
    if words_per_min > 120:
        efficiency_score = 90
    elif words_per_min > 80:
        efficiency_score = 70
    elif words_per_min > 40:
        efficiency_score = 50
    else:
        efficiency_score = 30

    # 3. Engagement balance (0-100)
    if talktime_data and len(talktime_data) > 1:
        percentages  = [v["percentage"] for v in talktime_data.values()]
        max_pct      = max(percentages)
        balance_score = max(0, int(100 - (max_pct - (100 / len(percentages))) * 2))
    else:
        balance_score = 50

    # 4. Sentiment score (0-100)
    sent_map = {"Positive": 90, "Neutral": 60, "Negative": 30}
    sentiment_score = sent_map.get(overall_sent, 60)

    # 5. Clarity score — use LLM
    clarity_prompt = f"""Rate the clarity of this meeting transcript on a scale of 0-100.
Consider: clear communication, specific language, well-defined topics.
Return ONLY a JSON object like: {{"score": 75, "reason": "one sentence reason"}}

Transcript (first 500 words):
{" ".join(full_text.split()[:500])}"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": clarity_prompt}],
            temperature=0.1
        )
        raw = response.choices[0].message.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        clarity_data  = json.loads(raw)
        clarity_score = int(clarity_data.get("score", 60))
        clarity_reason = clarity_data.get("reason", "")
    except Exception:
        clarity_score  = 60
        clarity_reason = "Could not assess clarity"

    overall_score = int(
        action_score     * 0.30 +
        efficiency_score * 0.20 +
        balance_score    * 0.20 +
        sentiment_score  * 0.15 +
        clarity_score    * 0.15
    )

    scores = {
        "action_density":   action_score,
        "time_efficiency":  efficiency_score,
        "engagement":       balance_score,
        "sentiment":        sentiment_score,
        "clarity":          clarity_score,
        "overall":          overall_score
    }

    coaching = generate_coaching(
        scores, action_items, talktime_data,
        overall_sent, clarity_reason
    )

    return {
        "scores":   scores,
        "coaching": coaching,
        "grade":    get_grade(overall_score)
    }


def get_grade(score: int) -> str:
    if score >= 85:
        return "A"
    elif score >= 70:
        return "B"
    elif score >= 55:
        return "C"
    elif score >= 40:
        return "D"
    else:
        return "F"


def generate_coaching(scores, action_items, talktime_data,
                      sentiment, clarity_reason) -> list:
    """
    Generates specific, actionable coaching suggestions.
    """
    tips = []

    if scores["action_density"] < 50:
        if not action_items:
            tips.append("No action items were identified. End every meeting with at least 3 clear tasks assigned to named owners.")
        else:
            unowned = sum(1 for a in action_items
                          if a.get("owner", "Unknown").lower() == "unknown")
            if unowned > 0:
                tips.append(f"{unowned} action item(s) have no owner. Always assign a specific person to every task before ending the meeting.")
            no_deadline = sum(1 for a in action_items
                              if a.get("deadline", "").lower() in ["not specified", ""])
            if no_deadline > 0:
                tips.append(f"{no_deadline} action item(s) have no deadline. Vague timelines reduce completion rates by up to 40%.")

    if scores["engagement"] < 60:
        if talktime_data:
            dominant = max(talktime_data.items(), key=lambda x: x[1]["percentage"])
            tips.append(f"{dominant[0]} spoke {dominant[1]['percentage']}% of the time. Try structured turn-taking or a round-robin format to improve engagement.")

    if scores["sentiment"] < 50:
        tips.append("The overall meeting sentiment was negative. Consider starting the next meeting with a brief win or positive update to set a constructive tone.")

    if scores["clarity"] < 60:
        tips.append(f"Clarity was low: {clarity_reason}. Use concrete language, avoid jargon, and summarise decisions before moving to the next topic.")

    if scores["time_efficiency"] < 50:
        tips.append("The meeting had low word density — consider whether the meeting duration was appropriate for the content covered.")

    if scores["overall"] >= 80:
        tips.append("Great meeting overall! Keep the structure and make sure action items are followed up before the next session.")

    if not tips:
        tips.append("Meeting was effective. Continue with this format and track action item completion rates over time.")

    return tips


def build_radar_chart(scores: dict):
    """
    Returns a Plotly radar chart of the 5 dimension scores.
    """
    import plotly.graph_objects as go

    dimensions = ["Action Density", "Time Efficiency",
                  "Engagement", "Sentiment", "Clarity"]
    values = [
        scores["action_density"],
        scores["time_efficiency"],
        scores["engagement"],
        scores["sentiment"],
        scores["clarity"]
    ]
    values_closed = values + [values[0]]
    dimensions_closed = dimensions + [dimensions[0]]

    overall = scores["overall"]
    color = "#1D9E75" if overall >= 70 else "#BA7517" if overall >= 50 else "#E24B4A"

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=dimensions_closed,
        fill="toself",
        fillcolor=color,
        opacity=0.3,
        line=dict(color=color, width=2),
        name="Meeting Score"
    ))
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickvals=[20, 40, 60, 80, 100]
            )
        ),
        title=f"Meeting Quality Score: {overall}/100 (Grade {scores.get('overall', '')})",
        height=420,
        paper_bgcolor="white",
        showlegend=False
    )
    return fig


if __name__ == "__main__":
    test_transcript = {
        "full_text": "John said we need to submit the Q3 report by Friday. Sarah will handle the financial section by Wednesday. We decided to move the product launch to August. Sarah will inform the marketing team today.",
        "segments": [
            {"start": 0,  "end": 15, "text": "We need to submit Q3 report by Friday.", "speaker": "John"},
            {"start": 15, "end": 30, "text": "I will handle the financial section by Wednesday.", "speaker": "Sarah"},
            {"start": 30, "end": 45, "text": "We decided to move the product launch to August.", "speaker": "John"},
            {"start": 45, "end": 60, "text": "I will inform the marketing team today.", "speaker": "Sarah"},
        ]
    }
    test_summary = {
        "summary": "Team discussed Q3 report and product launch.",
        "sentiment": "Positive",
        "key_decisions": ["Move product launch to August"],
        "action_items": [
            {"task": "Submit Q3 report", "owner": "John", "deadline": "Friday"},
            {"task": "Handle financial section", "owner": "Sarah", "deadline": "Wednesday"},
            {"task": "Inform marketing team", "owner": "Sarah", "deadline": "Today"},
        ],
        "topics": ["Q3 report", "Product launch"]
    }
    test_sentiment = {
        "John":  {"average_sentiment": 0.3, "label": "Positive", "timeline": []},
        "Sarah": {"average_sentiment": 0.4, "label": "Positive", "timeline": []}
    }
    test_talktime = {
        "John":  {"seconds": 30, "percentage": 50, "dominant": False},
        "Sarah": {"seconds": 30, "percentage": 50, "dominant": False}
    }
    test_keywords = [{"keyword": "report", "score": 0.9}]

    result = score_meeting(
        test_transcript, test_summary,
        test_sentiment, test_talktime, test_keywords
    )

    print(f"Overall score : {result['scores']['overall']}/100")
    print(f"Grade         : {result['grade']}")
    print(f"\nDimension scores:")
    for k, v in result['scores'].items():
        if k != "overall":
            print(f"  {k}: {v}/100")
    print(f"\nCoaching tips:")
    for tip in result['coaching']:
        print(f"  - {tip}")