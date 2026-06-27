import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def transcribe(audio_path: str) -> dict:
    print(f"Transcribing: {audio_path}")

    with open(audio_path, "rb") as audio_file:
        result = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3",
            response_format="verbose_json"
        )

    segments = []
    for seg in result.segments:
        segments.append({
            "start": round(seg["start"], 2),
            "end":   round(seg["end"], 2),
            "text":  seg["text"].strip()
        })
        

    return {
        "full_text": result.text.strip(),
        "segments":  segments,
        "language":  result.language
    }

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python app/transcriber.py <audio_file>")
        sys.exit(1)

    output = transcribe(sys.argv[1])
    print(f"\nLanguage detected: {output['language']}")
    print(f"\nFull transcript:\n{output['full_text']}")
    print(f"\nSegments found: {len(output['segments'])}")