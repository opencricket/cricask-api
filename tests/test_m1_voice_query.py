"""Milestone 1 verification suite for CricAsk stateful voice-query API.

Can run directly as a script:
    ./venv/bin/python tests/test_m1_voice_query.py
Or against a live server on port 8000:
    CRICASK_BASE_URL=http://127.0.0.1:8000 ./venv/bin/python tests/test_m1_voice_query.py
"""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx

from app.services.agent import sanitize_spoken_summary
from app.services.session_store import SessionStore


def assert_tts_safe(text: str) -> None:
    assert text and text.strip(), "spoken_summary must be non-empty"
    for forbidden in ("*", "|", "#", "`"):
        assert forbidden not in text, f"Forbidden markdown character {forbidden!r} in spoken_summary: {text!r}"
    assert "\n" not in text, f"Newlines found in spoken_summary: {text!r}"
    assert not re.search(r"\b\d+\.\d{3,}\b", text), f"Unrounded float found in spoken_summary: {text!r}"


def test_session_store_unit() -> None:
    now = [1000.0]
    store = SessionStore(maxsize=10, ttl=60, max_turns=6, timer=lambda: now[0])

    # Cap at last 6 turns
    for i in range(1, 9):
        store.append_turn("s1", f"q{i}", f"rq{i}", f"a{i}")
    turns = store.get_turns("s1")
    assert len(turns) == 6, f"Expected 6 turns, got {len(turns)}"
    assert [t.user_query for t in turns] == [f"q{i}" for i in range(3, 9)]

    # Sliding-window TTL refresh on read
    now[0] += 40.0  # t=1040 (< 1060)
    assert len(store.get_turns("s1")) == 6  # refreshes expiry to 1100
    now[0] += 40.0  # t=1080 (past original 1060, still before refreshed 1100)
    assert len(store.get_turns("s1")) == 6, "Sliding window should keep session alive after access"

    # Expire after full idle TTL
    now[0] += 61.0  # t=1141 (> 1140)
    assert store.get_turns("s1") == [], "Session should expire after idle TTL"

    # Explicit delete
    store.append_turn("s2", "q", "rq", "a")
    assert store.delete_session("s2") is True
    assert store.delete_session("s2") is False
    assert store.get_turns("s2") == []
    print("[PASS] Unit: SessionStore sliding-window TTL, 6-turn cap, and delete")


def test_tts_sanitizer_unit() -> None:
    dirty = (
        "### IPL 2024 Summary\n"
        "- **Virat Kohli** scored 741 runs with an Avg of 61.750000 and SR of 154.69728.\n"
        "| Player | Runs |\n"
        "| --- | --- |\n"
        "| V Kohli | 741 |\n"
    )
    cleaned = sanitize_spoken_summary(dirty)
    assert_tts_safe(cleaned)
    assert "61.75" in cleaned and "154.7" in cleaned
    assert "strike rate" in cleaned and "average" in cleaned
    print(f"[PASS] Unit: sanitize_spoken_summary -> {cleaned}")


def run_api_verification() -> None:
    base_url = os.getenv("CRICASK_BASE_URL", "").rstrip("/")
    if base_url:
        client = httpx.Client(base_url=base_url, timeout=90.0)
        close_client = client.close
        print(f"Running live HTTP checks against {base_url}")
    else:
        from fastapi.testclient import TestClient
        from app.main import app

        client = TestClient(app)
        close_client = client.close
        print("Running in-process FastAPI TestClient checks")

    try:
        # (d.1) Existing GET /api/v1/coverage & GET /api/v1/examples
        cov_resp = client.get("/api/v1/coverage")
        assert cov_resp.status_code == 200, f"/coverage failed: {cov_resp.status_code} {cov_resp.text}"
        cov = cov_resp.json()
        assert cov.get("entries_latest") == "2026-12-21", f"Unexpected entries_latest: {cov}"
        print(f"[PASS] (d) GET /api/v1/coverage -> entries_latest={cov['entries_latest']}, latest={cov.get('latest')}")

        ex_resp = client.get("/api/v1/examples")
        assert ex_resp.status_code == 200 and len(ex_resp.json()) >= 1
        example_question = ex_resp.json()[0]["question"]
        print(f"[PASS] (d) GET /api/v1/examples -> {len(ex_resp.json())} examples")

        # (d.2) Existing POST /api/v1/ask & POST /api/v1/chat
        ask_resp = client.post("/api/v1/ask", json={"question": example_question})
        assert ask_resp.status_code == 200, f"/ask failed: {ask_resp.status_code} {ask_resp.text}"
        ask_data = ask_resp.json()
        assert ask_data["natural_language_answer"] and ask_data["sql_executed"] and ask_data["raw_data"]
        print(f"[PASS] (d) POST /api/v1/ask -> {ask_data['natural_language_answer'][:90]}...")

        chat_resp = client.post("/api/v1/chat", json={"question": example_question})
        assert chat_resp.status_code == 200, f"/chat failed: {chat_resp.status_code} {chat_resp.text}"
        assert chat_resp.json()["answer"]
        print(f"[PASS] (d) POST /api/v1/chat -> {chat_resp.json()['answer'][:90]}...")

        # (a) Initial voice query
        turn1_resp = client.post(
            "/api/v1/voice-query",
            json={"query": "How many runs did Virat Kohli score in IPL 2024?"},
        )
        assert turn1_resp.status_code == 200, f"Turn 1 failed: {turn1_resp.status_code} {turn1_resp.text}"
        t1 = turn1_resp.json()
        assert t1["status"] == "ok", f"Expected status='ok', got: {t1}"
        assert t1["session_id"], "Missing session_id"
        assert t1["db_cutoff_date"] == "2026-12-21", f"Wrong db_cutoff_date: {t1['db_cutoff_date']}"
        assert isinstance(t1["latency_ms"], int) and t1["latency_ms"] >= 0
        assert t1["raw_rows"], f"Expected non-empty raw_rows: {t1}"
        assert t1["sql_executed"], f"Expected non-empty sql_executed: {t1}"
        assert_tts_safe(t1["spoken_summary"])
        assert "741" in t1["spoken_summary"], f"Expected Kohli's 741 IPL 2024 runs in summary: {t1['spoken_summary']}"
        session_id = t1["session_id"]
        print(
            f"[PASS] (a) Turn 1 POST /api/v1/voice-query (latency={t1['latency_ms']}ms, session={session_id[:8]}...)\n"
            f"       rewritten: {t1['rewritten_query']}\n"
            f"       spoken:    {t1['spoken_summary']}"
        )

        # (b) Pronoun follow-up using ONLY session_id
        turn2_resp = client.post(
            "/api/v1/voice-query",
            json={"query": "What was his strike rate?", "session_id": session_id},
        )
        assert turn2_resp.status_code == 200, f"Turn 2 failed: {turn2_resp.status_code} {turn2_resp.text}"
        t2 = turn2_resp.json()
        assert t2["status"] == "ok", f"Expected status='ok' on Turn 2, got: {t2}"
        assert t2["session_id"] == session_id
        assert "kohli" in t2["rewritten_query"].lower(), f"Expected Kohli in rewritten_query: {t2['rewritten_query']}"
        assert "2024" in t2["rewritten_query"], f"Expected 2024 in rewritten_query: {t2['rewritten_query']}"
        assert t2["raw_rows"], f"Expected non-empty raw_rows on Turn 2: {t2}"
        assert t2["sql_executed"], f"Expected non-empty sql_executed on Turn 2: {t2}"
        assert_tts_safe(t2["spoken_summary"])
        assert "154" in t2["spoken_summary"], f"Expected ~154.7 strike rate in summary: {t2['spoken_summary']}"
        print(
            f"[PASS] (b) Turn 2 follow-up (latency={t2['latency_ms']}ms)\n"
            f"       rewritten: {t2['rewritten_query']}\n"
            f"       spoken:    {t2['spoken_summary']}"
        )

        # DELETE /api/v1/sessions/{session_id}
        del1 = client.delete(f"/api/v1/sessions/{session_id}")
        assert del1.status_code == 200 and del1.json() == {"session_id": session_id, "deleted": True}
        del2 = client.delete(f"/api/v1/sessions/{session_id}")
        assert del2.status_code == 200 and del2.json() == {"session_id": session_id, "deleted": False}
        print(f"[PASS] (b) DELETE /api/v1/sessions/{session_id[:8]}... verified")

        # (c) Post-cutoff query returning HTTP 200 with status="unavailable"
        cutoff_resp = client.post(
            "/api/v1/voice-query",
            json={"query": "Who won the cricket match yesterday?"},
        )
        assert cutoff_resp.status_code == 200, f"Post-cutoff failed: {cutoff_resp.status_code} {cutoff_resp.text}"
        c_data = cutoff_resp.json()
        assert c_data["status"] == "unavailable", f"Expected status='unavailable', got: {c_data}"
        assert c_data["db_cutoff_date"] == "2026-12-21"
        assert c_data["raw_rows"] == [], f"Expected empty raw_rows for unavailable query: {c_data}"
        assert c_data["sql_executed"] == "", f"Expected no SQL executed for post-cutoff query: {c_data}"
        assert_tts_safe(c_data["spoken_summary"])
        assert "2026-12-21" in c_data["spoken_summary"] or "december" in c_data["spoken_summary"].lower(), (
            f"Expected cutoff reference in spoken_summary: {c_data['spoken_summary']}"
        )
        print(
            f"[PASS] (c) Post-cutoff guardrail (HTTP 200, status={c_data['status']}, latency={c_data['latency_ms']}ms)\n"
            f"       spoken:    {c_data['spoken_summary']}"
        )
    finally:
        close_client()


if __name__ == "__main__":
    test_session_store_unit()
    test_tts_sanitizer_unit()
    run_api_verification()
    print("\nALL MILESTONE 1 VERIFICATION CHECKS PASSED.")
