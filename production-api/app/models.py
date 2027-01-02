from pydantic import BaseModel, Field
from datetime import datetime, timezone


class ChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=10000,
        description="This is the users message to the agent",
    )

    thread_id: str = Field(
        default="default", description="It identifies the conversation thread"
    )


class ChatResponse(BaseModel):
    response: str
    thread_id: str
    model_used: str
    cached: bool = False
    processing_time_ms: float
    security_notes: list[str] = Field(default_factory=list)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class HealthResponse(BaseModel):
    status: str = "healthy"
    environment: str
    version: str = "1.1.0"
    checks: dict = Field(default_factory=dict)


class MetricsResponse(BaseModel):
    total_requests: int
    total_errors: int
    error_rate: str
    avg_latency_ms: float
    cache_hit_rate: str
    total_input_tokens: int
    total_output_tokens: int


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
    request_id: str | None = None


if __name__ == "__main__":
    # Example use
    cht = ChatRequest(message="Explain RAG", thread_id="thread_001")
    print(cht.message)
    print(cht.thread_id)
