import json
import logging
import os
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

# Enable LangSmith tracing for this file only (overrides LANGSMITH_TRACING=false
# in .env without affecting other scripts).  Must be set before the langsmith
# import because LangSmith reads the env var at import time.
os.environ["LANGSMITH_TRACING"] = "true"

# These imports must come after load_dotenv() + os.environ override
# above, because LangSmith reads LANGSMITH_TRACING at import time.
from langchain_openai import ChatOpenAI  # noqa: E402
from langsmith import traceable  # noqa: E402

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
    """LLM wrapper with structured logging + aggregate metrics.

    Each invocation:
      1. Logs a JSON line with query, response, latency, tokens, status
      2. Updates the MetricsCollector for dashboard summaries

    This is the monitoring layer from the production requirements
    diagram — it wraps LLM calls with full observability.
    """

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.logger = setup_logging()
        self.metrics = MetricsCollector()

    @traceable(name="monitored_invoke")
    def invoke(self, query: str) -> str:
        """Invoke the LLM with logging + metrics."""
        t0 = time.perf_counter()
        status = "success"

        try:
            response = self.llm.invoke(query)
            result = response.content
        except Exception as exc:
            result = str(exc)
            status = "error"

        elapsed_ms = (time.perf_counter() - t0) * 1000
        input_tokens = int(len(query.split()) * 1.3)
        output_tokens = int(len(result.split()) * 1.3) if status == "success" else 0

        # Log
        log_fn = self.logger.error if status == "error" else self.logger.info
        log_fn(
            "LLM call completed",
            extra={
                "extra_data": {
                    "query": query[:80],
                    "response": result[:80],
                    "latency_ms": round(elapsed_ms, 1),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "status": status,
                }
            },
        )

        # Metrics
        self.metrics.record_request(
            latency_ms=elapsed_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            error=(status == "error"),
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


# === Metrics Collection ===
#
# Structured logging (above) gives you per-request visibility.
# Metrics give you the aggregate picture: averages, rates, totals.
# Together they form the monitoring layer — logs for debugging
# individual calls, metrics for dashboards and alerting.


class MetricsCollector:
    """Collect and aggregate metrics across multiple LLM calls.

    Similar to what you'd export to Prometheus, Datadog metrics,
    or CloudWatch custom metrics — counters and gauges that feed
    dashboards and alerts.
    """

    def __init__(self):
        self.metrics = {
            "requests_total": 0,
            "errors_total": 0,
            "latency_sum": 0.0,
            "latency_count": 0,
            "tokens_input": 0,
            "tokens_output": 0,
        }

    def record_request(
        self,
        latency_ms: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        error: bool = False,
    ):
        self.metrics["requests_total"] += 1
        self.metrics["latency_sum"] += latency_ms
        self.metrics["latency_count"] += 1
        self.metrics["tokens_input"] += input_tokens
        self.metrics["tokens_output"] += output_tokens

        if error:
            self.metrics["errors_total"] += 1

    def get_summary(self) -> dict:
        m = self.metrics
        avg_latency = m["latency_sum"] / m["latency_count"] if m["latency_count"] > 0 else 0
        error_rate = m["errors_total"] / m["requests_total"] if m["requests_total"] > 0 else 0

        return {
            "total_requests": m["requests_total"],
            "total_errors": m["errors_total"],
            "error_rate": f"{error_rate:.2%}",
            "avg_latency_ms": round(avg_latency, 2),
            "total_input_tokens": m["tokens_input"],
            "total_output_tokens": m["tokens_output"],
        }


def demo_metrics():
    """Demonstrate aggregate metrics across multiple LLM calls.

    After 3 queries, prints a summary dashboard: total requests,
    error rate, average latency, and token counts.

    Uses the same MonitoredLLM as the other demos — logging and
    metrics are unified in one class.
    """

    print("=" * 60)
    print("Monitoring Demo — Aggregate Metrics")
    print("=" * 60)
    print("(3 LLM calls, then a metrics summary)\n")

    llm = MonitoredLLM()

    queries = [
        "What is Python?",
        "Explain machine learning in one sentence.",
        "What is 2 + 2?",
    ]

    for query in queries:
        result = llm.invoke(query)
        print(f"  → {result[:60]}...\n")

    print("Metrics Summary:")
    summary = llm.metrics.get_summary()
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    demo_monitoring()
    print("\n")
    demo_error_logging()
    print("\n")
    demo_metrics()
