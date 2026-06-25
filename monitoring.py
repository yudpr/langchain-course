import json
import logging
import time
from datetime import datetime, timezone

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langsmith import traceable

load_dotenv()

# === Structured Logging ===


class JSONFormatter(logging.Formatter):
    """Format logs as JSON for log aggregation (Datadog, CloudWatch, etc.)."""

    def format(self, record):
        log_obj = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
        }

        if hasattr(record, "extra_data"):
            log_obj.update(record.extra_data)

        return json.dumps(log_obj)


def setup_logging():
    """Setup structured JSON logging.

    Returns a logger that emits JSON-formatted records to stdout —
    ready to be ingested by log aggregation tools.
    """

    logger = logging.getLogger(__name__)  # resolves to "monitoring"
    logger.setLevel(logging.INFO)

    # Guard against duplicate handlers when setup_logging() is
    # called more than once (e.g. multiple MonitoredLLM instances).
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)

    return logger


# === Monitored LLM ===


class MonitoredLLM:
    """LLM wrapper that logs every call as structured JSON.

    Each invocation emits a log line with:
      - query (truncated)
      - response (truncated)
      - latency_ms
      - success / error status

    This is the monitoring layer from the production requirements
    diagram — it wraps everything above (LLM calls) with observability.
    """

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.logger = setup_logging()

    @traceable(name="monitored_invoke")
    def invoke(self, query: str) -> str:
        """Invoke the LLM with structured logging around the call."""
        t0 = time.perf_counter()
        status = "success"

        try:
            response = self.llm.invoke(query)
            result = response.content
        except Exception as exc:
            result = str(exc)
            status = "error"

        elapsed_ms = (time.perf_counter() - t0) * 1000

        log_fn = self.logger.error if status == "error" else self.logger.info
        log_fn(
            "LLM call completed",
            extra={
                "extra_data": {
                    "query": query[:80],
                    "query_length": len(query),
                    "response": result[:80],
                    "response_length": len(result),
                    "latency_ms": round(elapsed_ms, 1),
                    "status": status,
                }
            },
        )

        if status == "error":
            raise RuntimeError(result)

        return result


# === Demo ===

def demo_monitoring():
    """Demonstrate structured JSON logging for LLM calls.

    Each LLM call produces a JSON log line with query, response,
    latency, and status — mimicking what you'd ship to Datadog,
    CloudWatch, or any log aggregation platform.
    """

    print("=" * 60)
    print("Monitoring Demo — Structured JSON Logging")
    print("=" * 60)
    print("(Each LLM call emits a JSON log line)\n")

    llm = MonitoredLLM()

    queries = [
        "What is Python?",
        "Explain machine learning in one sentence.",
    ]

    for query in queries:
        result = llm.invoke(query)
        print(f"  → {result[:60]}...\n")


def demo_error_logging():
    """Show what an ERROR-level log looks like (vs the normal INFO logs).

    Uses an intentionally-invalid model name to trigger an API error.
    Compare the log level: ERROR for the broken call, INFO for successes.
    """

    print("=" * 60)
    print("Monitoring Demo — Error Logging")
    print("=" * 60)
    print("(1 success + 1 error — compare log levels)\n")

    llm = MonitoredLLM()

    # Success call
    print("✓ Success call:")
    result = llm.invoke("Hello")
    print(f"  → {result[:50]}...\n")

    # Error call — swap in an invalid model to force failure
    print("✗ Error call (invalid model):")
    llm.llm = ChatOpenAI(model="this-model-does-not-exist", temperature=0)
    try:
        llm.invoke("Hello again")
    except Exception as exc:
        print(f"  → Raised: {type(exc).__name__}\n")
        

if __name__ == "__main__":
    demo_monitoring()
    print("\n")
    demo_error_logging()
