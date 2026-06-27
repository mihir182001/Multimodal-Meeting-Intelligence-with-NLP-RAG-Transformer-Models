
import os
import json
import numpy as np
import faiss
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

try:
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    print("Embedder loaded successfully")
except Exception as e:
    print(f"Warning: embedder failed to load: {e}")
    embedder = None


def build_index(transcript_data: dict) -> tuple:
    """
    Splits transcript into chunks, embeds them, builds FAISS index.
    Returns (index, chunks)
    """
    if embedder is None:
        print("Embedder not available - RAG disabled")
        return None, []

    full_text = transcript_data.get("full_text", "")
    segments  = transcript_data.get("segments", [])

    if segments:
        chunks = []
        for seg in segments:
            text    = seg.get("text", "").strip()
            start   = seg.get("start", 0)
            end     = seg.get("end", 0)
            speaker = seg.get("speaker", "Unknown")
            if text:
                chunks.append({
                    "text":    text,
                    "start":   start,
                    "end":     end,
                    "speaker": speaker
                })
    else:
        sentences = [s.strip() for s in full_text.split(".")
                     if len(s.strip()) > 15]
        chunks = [{"text": s, "start": 0, "end": 0, "speaker": "Unknown"}
                  for s in sentences]

    if not chunks:
        return None, []

    try:
        texts      = [c["text"] for c in chunks]
        embeddings = embedder.encode(texts, convert_to_numpy=True)
        embeddings = embeddings.astype(np.float32)

        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        return index, chunks

    except Exception as e:
        print(f"FAISS index build failed: {e}")
        return None, []


def search_chunks(query: str, index, chunks: list, top_k: int = 4) -> list:
    """
    Searches FAISS index for most relevant chunks.
    """
    if embedder is None or index is None:
        return []

    try:
        query_embedding = embedder.encode(
            [query], convert_to_numpy=True
        ).astype(np.float32)
        faiss.normalize_L2(query_embedding)

        scores, indices = index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(chunks):
                results.append({
                    "text":    chunks[idx]["text"],
                    "score":   round(float(score), 4),
                    "start":   chunks[idx]["start"],
                    "speaker": chunks[idx]["speaker"]
                })
        return results

    except Exception as e:
        print(f"Search failed: {e}")
        return []


def answer_question(query: str, index, chunks: list,
                    summary_data: dict) -> dict:
    """
    Retrieves relevant chunks and uses LLM to answer the question.
    """
    if index is None or not chunks:
        return {
            "answer":  "RAG index not available. Please re-upload the audio file.",
            "sources": [],
            "query":   query
        }

    if embedder is None:
        return {
            "answer":  "Embedding model not available. RAG chat is disabled.",
            "sources": [],
            "query":   query
        }

    relevant = search_chunks(query, index, chunks)

    if not relevant:
        return {
            "answer":  "Could not find relevant sections in the transcript.",
            "sources": [],
            "query":   query
        }

    context = "\n".join([
        f"[{r['speaker']} at {r['start']}s]: {r['text']}"
        for r in relevant
    ])

    meeting_summary = summary_data.get("summary", "")

    prompt = f"""You are an expert meeting assistant. Answer the user's question based ONLY on the meeting context below.
If the answer is not in the context, say "I could not find that in the meeting transcript."

Meeting Summary:
{meeting_summary}

Relevant Transcript Sections:
{context}

User Question: {query}

Answer clearly and concisely. Reference the speaker and timestamp when relevant."""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        answer = f"LLM error: {e}"

    return {
        "answer":  answer,
        "sources": relevant,
        "query":   query
    }


if __name__ == "__main__":
    test_transcript = {
        "full_text": "John said we need to finish the Q3 report by Friday. Sarah will handle the financial section by Wednesday. John also mentioned moving the product launch to August. Sarah said she will inform the marketing team today.",
        "segments": [
            {"start": 0,  "end": 15, "text": "We need to finish the Q3 report by Friday.",       "speaker": "John"},
            {"start": 15, "end": 30, "text": "I will handle the financial section by Wednesday.", "speaker": "Sarah"},
            {"start": 30, "end": 45, "text": "We are moving the product launch to August.",       "speaker": "John"},
            {"start": 45, "end": 60, "text": "I will inform the marketing team today.",           "speaker": "Sarah"},
        ]
    }

    test_summary = {
        "summary": "Team discussed Q3 report and product launch timeline."
    }

    print("Building index...")
    index, chunks = build_index(test_transcript)

    if index is None:
        print("RAG not available - embedder failed to load")
    else:
        print(f"Index built with {len(chunks)} chunks")

        questions = [
            "What is the deadline for the Q3 report?",
            "Who is handling the financial section?",
            "When is the product launch?"
        ]

        for q in questions:
            print(f"\nQ: {q}")
            result = answer_question(q, index, chunks, test_summary)
            print(f"A: {result['answer']}")