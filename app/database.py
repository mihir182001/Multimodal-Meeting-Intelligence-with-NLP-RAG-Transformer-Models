import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "..", "meetings.db")

engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
Base = declarative_base()
Session = sessionmaker(bind=engine)


class Meeting(Base):
    __tablename__ = "meetings"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    filename      = Column(String(255))
    processed_at  = Column(DateTime, default=datetime.utcnow)
    duration_secs = Column(Float)
    language      = Column(String(50))
    transcript    = Column(Text)
    summary       = Column(Text)
    key_decisions = Column(Text)
    action_items  = Column(Text)
    sentiment     = Column(String(50))
    topics        = Column(Text)
    keywords      = Column(Text)


def init_db():
    Base.metadata.create_all(engine)


def save_meeting(filename, transcript_data, summary_data, keywords):
    import json
    init_db()
    session = Session()

    segments = transcript_data.get("segments", [])
    duration = segments[-1]["end"] if segments else 0

    meeting = Meeting(
        filename=filename,
        duration_secs=round(duration, 1),
        language=transcript_data.get("language", "unknown"),
        transcript=transcript_data.get("full_text", ""),
        summary=summary_data.get("summary", ""),
        key_decisions=json.dumps(summary_data.get("key_decisions", [])),
        action_items=json.dumps(summary_data.get("action_items", [])),
        sentiment=summary_data.get("sentiment", ""),
        topics=json.dumps(summary_data.get("topics", [])),
        keywords=json.dumps([k["keyword"] for k in keywords[:10]])
    )

    session.add(meeting)
    session.commit()
    meeting_id = meeting.id
    session.close()
    return meeting_id


def get_all_meetings():
    import json
    init_db()
    session = Session()
    meetings = session.query(Meeting).order_by(Meeting.processed_at.desc()).all()

    result = []
    for m in meetings:
        result.append({
            "id": m.id,
            "filename": m.filename,
            "processed_at": m.processed_at.strftime("%Y-%m-%d %H:%M") if m.processed_at else "",
            "duration_secs": m.duration_secs,
            "language": m.language,
            "summary": m.summary,
            "sentiment": m.sentiment,
            "topics": json.loads(m.topics) if m.topics else [],
            "action_items": json.loads(m.action_items) if m.action_items else [],
            "key_decisions": json.loads(m.key_decisions) if m.key_decisions else [],
            "keywords": json.loads(m.keywords) if m.keywords else []
        })

    session.close()
    return result


def search_meetings(query: str):
    import json
    init_db()
    session = Session()
    results = session.query(Meeting).filter(
        Meeting.transcript.contains(query) |
        Meeting.summary.contains(query) |
        Meeting.topics.contains(query)
    ).all()

    result = []
    for m in results:
        result.append({
            "id": m.id,
            "filename": m.filename,
            "processed_at": m.processed_at.strftime("%Y-%m-%d %H:%M") if m.processed_at else "",
            "summary": m.summary,
            "sentiment": m.sentiment,
            "topics": json.loads(m.topics) if m.topics else []
        })

    session.close()
    return result


if __name__ == "__main__":
    init_db()
    print("Database initialised at:", DB_PATH)