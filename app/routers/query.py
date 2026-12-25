import logging
import os
from collections import deque
from threading import Lock
from time import monotonic
from uuid import uuid4
import sqlite3

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.config import settings
from app.database import coverage_dates, execute_sql, has_scorecards, use_sqlite
from app.services.agent import (
    VoiceAnalysisResult,
    analyze,
    analyze_voice,
    sanitize_spoken_summary,
)
from app.examples import EXAMPLES, run_example
from app.schemas import (
    ChatResponse,
    QueryRequest,
    QueryResponse,
    SessionDeleteResponse,
    VoiceQueryRequest,
    VoiceQueryResponse,
)
from app.services.llm_service import llm_service
from app.services.session_store import session_store

logger = logging.getLogger(__name__)

PUBLIC_DEMO = os.getenv("CRICASK_PUBLIC_DEMO", "").lower() == "true"
_requests = deque()
_rate_lock = Lock()


def limit_public_requests():
    if not PUBLIC_DEMO:
        return
    now = monotonic()
    with _rate_lock:
        while _requests and _requests[0] <= now - 60:
            _requests.popleft()
        if len(_requests) >= 20:
            raise HTTPException(429, "The demo is busy. Please try again in a minute.")
        _requests.append(now)


router = APIRouter(prefix="/api/v1", tags=["Cricket Queries"])


@router.get("/examples")
def examples():
    if not use_sqlite:
        return []
    return [{"category": item["category"], "question": item["question"]} for item in EXAMPLES]


@router.post("/ask", response_model=QueryResponse)
def diagnostic_question(request: QueryRequest):
    if PUBLIC_DEMO:
        raise HTTPException(404, "Not found.")
    return ask_question(request)


def ask_question(request: QueryRequest):
    try:
        if use_sqlite:
            for example in (EXAMPLES if has_scorecards() else []):
                if request.question.strip() == example["question"]:
                    return run_example(example)
            return analyze(request.question, request.history)
        sql_query = llm_service.generate_sql(request.question)
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(503, "The cricket database is unavailable.") from exc
    except Exception as exc:
        logger.warning("Analysis failed (%s)", type(exc).__name__)
        raise HTTPException(502, "The analysis could not finish. Please try again.") from exc

    if sql_query.strip().upper().rstrip(";") == "UNSUPPORTED":
        raise HTTPException(422, "This question is outside the available scorecard data. Try a match or tournament total.")

    try:
        raw_data = execute_sql(sql_query)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (sqlite3.Error, SQLAlchemyError) as exc:
        raise HTTPException(502, "The database could not run the generated query.") from exc

    answer = "No matching records were found."
    if raw_data:
        try:
            answer = llm_service.generate_natural_answer(request.question, sql_query, raw_data)
        except Exception as exc:
            raise HTTPException(502, "Gemini could not summarize the results.") from exc

    return QueryResponse(
        natural_language_answer=answer,
        sql_executed=sql_query,
        raw_data=raw_data
    )


@router.post("/chat", response_model=ChatResponse)
def chat(request: QueryRequest):
    limit_public_requests()
    result = ask_question(request)
    return ChatResponse(answer=result.natural_language_answer)


@router.post("/voice-query", response_model=VoiceQueryResponse)
def voice_query(request: VoiceQueryRequest):
    limit_public_requests()
    started = monotonic()
    session_id = request.session_id or str(uuid4())
    turns = session_store.get_turns(session_id)

    try:
        if use_sqlite:
            result = analyze_voice(request.query, turns)
        else:
            sql_query = llm_service.generate_sql(request.query)
            if sql_query.strip().upper().rstrip(";") == "UNSUPPORTED":
                result = VoiceAnalysisResult(
                    status="unavailable",
                    rewritten_query=request.query,
                    spoken_summary=sanitize_spoken_summary(
                        f"My cricket database currently covers historical match data through "
                        f"{settings.DB_CUTOFF_DATE}, so I do not have data for that request."
                    ),
                    raw_rows=[],
                    sql_executed="",
                )
            else:
                raw_data = execute_sql(sql_query)
                answer = "No matching records were found."
                if raw_data:
                    answer = llm_service.generate_natural_answer(request.query, sql_query, raw_data)
                result = VoiceAnalysisResult(
                    status="ok",
                    rewritten_query=request.query,
                    spoken_summary=sanitize_spoken_summary(answer),
                    raw_rows=raw_data,
                    sql_executed=sql_query,
                )
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(503, "The cricket database is unavailable.") from exc
    except Exception as exc:
        logger.warning("Voice analysis failed (%s)", type(exc).__name__)
        raise HTTPException(502, "The analysis could not finish. Please try again.") from exc

    if result.status in ("ok", "clarify"):
        session_store.append_turn(
            session_id=session_id,
            user_query=request.query,
            rewritten_query=result.rewritten_query,
            spoken_summary=result.spoken_summary,
        )

    latency_ms = int((monotonic() - started) * 1000)
    return VoiceQueryResponse(
        session_id=session_id,
        status=result.status,
        rewritten_query=result.rewritten_query,
        spoken_summary=result.spoken_summary,
        raw_rows=result.raw_rows,
        sql_executed=result.sql_executed,
        db_cutoff_date=settings.DB_CUTOFF_DATE,
        latency_ms=latency_ms,
    )


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
def delete_session(session_id: str):
    deleted = session_store.delete_session(session_id)
    return SessionDeleteResponse(session_id=session_id, deleted=deleted)


@router.get("/coverage")
def coverage():
    if not use_sqlite:
        return {"source": "PostgreSQL"}
    try:
        dates = coverage_dates()
        if not has_scorecards():
            stats = execute_sql("""SELECT COUNT(DISTINCT cricsheet_id) AS matches,
                                   MAX(start_date) AS latest FROM match_innings""")[0]
            return {"source": "Cricsheet", **stats, "entries_latest": dates.get("entries"),
                    "deliveries": dates.get("deliveries", {})}
        counts = execute_sql("""
            SELECT (SELECT COUNT(*) FROM matches) AS matches,
                   (SELECT COUNT(*) FROM players) AS players,
                   (SELECT COUNT(*) FROM venues) AS venues,
                   (SELECT MAX(start_date) FROM matches) AS latest
        """)[0]
    except sqlite3.Error as exc:
        raise HTTPException(503, "The cricket database is unavailable.") from exc
    return {
        "source": "OpenCricket",
        "entries_latest": dates.get("entries"),
        "deliveries": dates.get("deliveries", {}),
        **counts,
    }
