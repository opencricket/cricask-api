from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ChatTurn(BaseModel):
    question: str = Field(min_length=1, max_length=3000)
    answer: str = Field(max_length=3000)


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=3000, examples=["Who scored the most runs in IPL 2024?"])
    history: list[ChatTurn] = Field(default_factory=list, max_length=5)


class QueryStep(BaseModel):
    label: str
    sql: str
    rows: list[dict]


class QueryResponse(BaseModel):
    natural_language_answer: str
    sql_executed: str
    raw_data: list[dict]
    steps: list[QueryStep] = Field(default_factory=list)
    result_steps: list[int] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str


class VoiceQueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    query: str = Field(
        min_length=1,
        max_length=3000,
        examples=["How many runs did Virat Kohli score in IPL 2024?"],
    )
    session_id: Optional[str] = Field(default=None, max_length=128)


class VoiceQueryResponse(BaseModel):
    session_id: str
    status: Literal["ok", "clarify", "unavailable"] = "ok"
    rewritten_query: str
    spoken_summary: str
    raw_rows: list[dict] = Field(default_factory=list)
    sql_executed: str = ""
    db_cutoff_date: str
    latency_ms: int


class SessionDeleteResponse(BaseModel):
    session_id: str
    deleted: bool
