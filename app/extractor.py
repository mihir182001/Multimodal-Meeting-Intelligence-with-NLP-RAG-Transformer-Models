import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def extract_summary(transcript: str) -> dict:
    print("Extracting summary and action items...")

    prompt = f"""You are an expert meeting analyst. Analyse the transcript below and return ONLY a valid JSON object with no extra text, no markdown, no backticks.

Transcript:
{transcript}

Return this exact JSON structure:
{{
    "summary": "2-3 sentence overview of the meeting",
    "key_decisions": ["decision 1", "decision 2"],
    "action_items": [
        {{"task": "task description", "owner": "person name or Unknown", "deadline": "deadline or Not specified"}}
    ],
    "sentiment": "overall sentiment: Positive / Neutral / Negative",
    "topics": ["topic 1", "topic 2"]
}}"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3
    )

    raw = response.choices[0].message.content.strip()
    raw = raw.replace("```json", "").replace("```", "").strip()

    return json.loads(raw)

if __name__ == "__main__":
    test_transcript = """
    John: We need to finalize the Q3 report by Friday.
    Sarah: I'll handle the financial section by Wednesday.
    John: Great. Also, we decided to move the product launch to August.
    Sarah: I'll inform the marketing team today.
    """

    result = extract_summary(test_transcript)
    print(json.dumps(result, indent=2))