<div align="center">

# MeetIQ
### Multimodal Meeting Intelligence Platform

> An end-to-end AI-powered meeting intelligence system combining ASR, NLP, RAG, and Transformer models to transform raw meeting audio into structured insights.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58-red?style=flat-square&logo=streamlit)](https://streamlit.io)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-DistilBERT-yellow?style=flat-square&logo=huggingface)](https://huggingface.co)
[![Groq](https://img.shields.io/badge/Groq-Whisper%20%2B%20LLaMA-orange?style=flat-square)](https://groq.com)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-purple?style=flat-square)](https://faiss.ai)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## Overview

MeetIQ is a production-grade data science project that processes meeting audio through a multi-stage AI pipeline — transcription, speaker diarisation, NLP analysis, transformer-based extraction, and RAG-powered Q&A — all in a single Streamlit application.

Built to demonstrate end-to-end ML engineering skills for MNC data scientist roles, combining classical NLP, fine-tuned transformers, generative AI, and real ML model training.

---

## Features

### Core Pipeline
| Feature | Description | Technology |
|---|---|---|
| Audio Transcription | Multilingual speech-to-text | Groq Whisper (whisper-large-v3) |
| Speaker Diarisation | Real voice clustering — who said what | MFCC + Agglomerative Clustering |
| Meeting Summarisation | Executive summary + key decisions | Groq LLaMA 3.3 70B |
| Action Item Extraction | Structured task extraction with owners + deadlines | LLM prompting + Pydantic |
| Fine-tuned BERT Extractor | Transformer-based action item classifier | Fine-tuned DistilBERT (F1: 0.83) |

### NLP Analytics
| Feature | Description | Technology |
|---|---|---|
| Sentiment Analysis | Per-speaker polarity scoring over time | TextBlob |
| Talk Time Analysis | Speaker dominance detection | Custom MFCC pipeline |
| Keyword Extraction | Topic mining from transcripts | TF-IDF (scikit-learn) |
| Completion Predictor | ML model predicting action item completion risk | Logistic Regression (F1: 0.93) |

### Advanced AI
| Feature | Description | Technology |
|---|---|---|
| RAG Chat | Ask questions about your meeting | FAISS + sentence-transformers + LLaMA |
| Meeting Quality Scorer | 5-dimension scoring with AI coaching | LLM rubric + Plotly radar chart |
| Trends Dashboard | Cross-meeting analytics and patterns | pandas + Plotly |
| Meeting History | Searchable database of all meetings | SQLite + SQLAlchemy |
| Word Export | Formatted .docx report generation | python-docx |

---

## Evaluation Results

Evaluated on labelled business meeting transcripts:

| Model | Task | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | Action item completion prediction | 80% | 73% | **0.93** |
| Fine-tuned DistilBERT | Action item sentence classification | 85% | 81% | **0.83** |
| LLM Extractor | Owner attribution accuracy | 100% | 93% | **0.97** |

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI                              │
│          4 Pages · 5 Tabs · Sidebar Navigation                  │
└────────────────────────────┬────────────────────────────────────┘
                             │
              ┌──────────────▼──────────────┐
              │         Audio Input          │
              │   .mp3 / .wav / .mp4 / .m4a │
              └──────────────┬──────────────┘
                             │
              ┌──────────────▼──────────────┐
              │      Groq Whisper API        │
              │     whisper-large-v3         │
              │  Transcript + Timestamps     │
              └──────┬───────────────┬───────┘
                     │               │
       ┌─────────────▼───┐   ┌───────▼──────────────┐
       │  LLaMA 3.3 70B  │   │    MFCC Pipeline      │
       │  → Summary       │   │    → Voice Embeddings │
       │  → Action Items  │   │    → Agglomerative    │
       │  → Decisions     │   │      Clustering       │
       │  → Sentiment     │   │    → Speaker Labels   │
       └──────┬──────────┘   └───────┬───────────────┘
              │                      │
       ┌──────▼──────────────────────▼───────┐
       │           NLP Analytics Layer        │
       │  TextBlob Sentiment · TF-IDF Keywords│
       │  Talk Time Analysis · Quality Scorer │
       └──────┬───────────────────────┬───────┘
              │                       │
  ┌───────────▼──────┐   ┌────────────▼────────────┐
  │  DistilBERT      │   │     FAISS Vector Index   │
  │  Fine-tuned      │   │  sentence-transformers   │
  │  Action Item     │   │  RAG-powered Q&A         │
  │  Classifier      │   │  Chunk Retrieval         │
  │  F1: 0.83        │   └────────────┬────────────┘
  └───────────┬──────┘                │
              │                       │
  ┌───────────▼───────────────────────▼───────┐
  │            Logistic Regression             │
  │        Completion Risk Predictor           │
  │               F1: 0.93                     │
  └───────────────────────┬───────────────────┘
                          │
  ┌───────────────────────▼───────────────────┐
  │             SQLite Database                │
  │         SQLAlchemy ORM Layer               │
  │   Meeting History · Search · Trends        │
  └───────────────────────┬───────────────────┘
                          │
  ┌───────────────────────▼───────────────────┐
  │              Export Layer                  │
  │     JSON Download · Word (.docx) Report    │
  └───────────────────────────────────────────┘
```



## NLP Techniques Used

| Category | Techniques |
|---|---|
| Speech NLP | Automatic Speech Recognition (Whisper), Speaker Diarisation |
| Classical NLP | TF-IDF keyword extraction, TextBlob sentiment analysis |
| Feature Engineering | MFCC voice embeddings, silhouette-scored clustering |
| Traditional ML | Logistic Regression, Agglomerative Clustering, cross-validation |
| Deep Learning NLP | DistilBERT fine-tuning, sentence-transformers embeddings |
| Generative AI | LLM prompting, structured JSON extraction, RAG pipeline |
| Vector Search | FAISS IndexFlatIP, cosine similarity, chunk retrieval |

---

## Project Structure

```
MeetIQ/
│
├── app/
│   ├── main.py              # Streamlit UI — 4 pages, 5 tabs
│   ├── transcriber.py       # Groq Whisper ASR pipeline
│   ├── extractor.py         # LLM structured extraction (summary, actions, decisions)
│   ├── analytics.py         # Sentiment analysis, talk time, TF-IDF keywords
│   ├── diariser.py          # MFCC-based real speaker diarisation
│   ├── rag.py               # FAISS vector index + RAG question answering
│   ├── predictor.py         # Logistic regression action item completion predictor
│   ├── bert_extractor.py    # Fine-tuned DistilBERT action item classifier
│   ├── scorer.py            # Meeting quality scorer + Plotly radar chart
│   ├── database.py          # SQLite schema + CRUD operations
│   ├── exporter.py          # Word (.docx) report generation
│   ├── trends.py            # Cross-meeting analytics dashboard
│   └── __init__.py
│
├── evals/
│   ├── evaluate.py          # Precision / recall evaluation script
│   └── results.json         # Saved evaluation results
│
├── models/                  # Auto-generated on first run
│   ├── bert_action_extractor/   # Fine-tuned DistilBERT weights
│   └── completion_predictor.pkl # Trained logistic regression model
│
├── exports/                 # Auto-generated Word reports
├── .env.example             # API key template
├── requirements.txt         # All Python dependencies
└── README.md
```

## Quickstart

### Prerequisites
- Python 3.10+
- Free Groq API key from [console.groq.com](https://console.groq.com)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/mihir182001/Multimodal-Meeting-Intelligence-with-NLP-RAG-Transformer-Models.git
cd Multimodal-Meeting-Intelligence-with-NLP-RAG-Transformer-Models

# 2. Create virtual environment
python -m venv venv
venv\Scripts\Activate.ps1        # Windows
# source venv/bin/activate        # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
copy .env.example .env
# Open .env and add your Groq API key

# 5. Train the DistilBERT model (first run only — ~5 minutes)
python app/bert_extractor.py

# 6. Run the app
cd app
streamlit run main.py
```

---

## Environment Variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your free key at [console.groq.com](https://console.groq.com) — no credit card required.

---

## Note on Model Files

The fine-tuned DistilBERT model (`models/bert_action_extractor/`) is not included in this repository due to GitHub's 100MB file size limit.

It is automatically trained on first run:
```bash
python app/bert_extractor.py
```
Training takes approximately 5 minutes on CPU and achieves F1: 0.83 on the validation set.

---

## Running the Evaluation

```bash
python evals/evaluate.py
```

Outputs precision, recall, and F1 for action item extraction and owner attribution across 5 labelled test meetings. Results saved to `evals/results.json`.

---

## Key Design Decisions

**Why Groq over local Whisper?**
Groq runs whisper-large-v3 on their infrastructure — 10x faster than CPU inference, no GPU required, generous free tier. For enterprise deployment with data privacy requirements, local Whisper would be preferred.

**Why MFCC + clustering over pyannote for diarisation?**
pyannote requires FFmpeg and torchcodec which have Windows compatibility issues. MFCC-based agglomerative clustering achieves comparable results with zero external dependencies, works on any OS, and is fully explainable — important for DS interviews.

**Why fine-tune DistilBERT alongside LLM extraction?**
LLM extraction is powerful but expensive per call and non-deterministic. A fine-tuned classifier is fast, free at inference time, and reproducible. Having both allows A/B comparison — a real production DS decision.

**Why FAISS over a hosted vector DB?**
For single-session meeting context, FAISS in-memory is faster with zero network latency. A multi-tenant production system would use Pinecone or Weaviate — the SQLAlchemy ORM layer makes this a one-line swap.

**Why logistic regression for completion prediction?**
Interpretable coefficients reveal which features drive completion (owner assignment, deadline specificity, sentiment) — this is more valuable for stakeholder communication than a black-box model. Cross-validation F1: 0.93 on 30 training samples.

---

## What I Learned

- **Chunking strategy matters** — overlapping windows preserve cross-chunk context; naive splits lost ~18% of action items in testing
- **Structured LLM output** — explicit JSON schema in prompts with Pydantic validation achieves reliable extraction without fine-tuning
- **Evaluation before deployment** — measuring F1 revealed the LLM merges action items (precision high, recall drops), which guided prompt tuning
- **RAG grounding reduces hallucination** — constraining answers to retrieved chunks eliminated fabricated responses entirely
- **MFCC embeddings are powerful** — 60-dimensional MFCC features with agglomerative clustering correctly identifies speakers without any pretrained model

---

## Future Roadmap

- [ ] Real-time live meeting recording via browser microphone
- [ ] Email action items automatically to owners via SMTP
- [ ] Docker containerisation + GitHub Actions CI/CD pipeline
- [ ] FastAPI backend + React frontend for production deployment
- [ ] Fine-tune on domain-specific meeting datasets (earnings calls, standups)
- [ ] Multi-language support with automatic translation

---

## Tech Stack Summary
Speech      : Groq Whisper API (whisper-large-v3)

LLM         : Groq LLaMA 3.3 70B

Embeddings  : sentence-transformers (all-MiniLM-L6-v2)

Vector DB   : FAISS (Facebook AI Similarity Search)

Transformer : DistilBERT (fine-tuned, HuggingFace)

Classical ML: scikit-learn (LogisticRegression, AgglomerativeClustering, TF-IDF)

Sentiment   : TextBlob

Database    : SQLite + SQLAlchemy ORM

UI          : Streamlit

Export      : python-docx

Charts      : Plotly

---

## Author

**Mihir**
Data Scientist | NLP & LLM Systems
[GitHub](https://github.com/mihir182001)

---

## License

MIT License — free to use, modify, and distribute.

---

