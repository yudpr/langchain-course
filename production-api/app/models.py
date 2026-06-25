from datetime import datetime, timezone

from pydantic import BaseModel, Field

APP_VERSION = "1.1.0"


class ChatRequest(BaseModel):
    """Incoming chat request.

    If request_id is not provided by the client, the server generates one.
    Sending the same request_id twice (e.g. on retry) lets the server
    detect duplicates and return a cached response instead of re-running
    the LLM call — saving cost and improving latency.
    """

    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="The user's message to the agent",
    )
    thread_id: str = Field(default="default", description="Conversation thread ID")
    request_id: str | None = Field(
        default=None,
        description="Client-supplied idempotency key; server generates one if absent",
    )


class ChatResponse(BaseModel):
    """Chat response returned to the client."""

    request_id: str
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
    """Health check response."""

    status: str = "healthy"
    environment: str
    version: str = APP_VERSION
    checks: dict = Field(default_factory=dict)


class MetricsResponse(BaseModel):
    """Metrics endpoint response."""

    total_requests: int
    total_errors: int
    error_rate: float
    avg_latency_ms: float
    cache_hit_rate: float
    total_input_tokens: int
    total_output_tokens: int


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: str | None = None
    request_id: str | None = None