import json
import logging
import time

from app.monitoring import get_logger, JSONFormatter, MetricsCollector, RequestTimer


class TestJSONFormatter:
    """Test structured JSON log formatting."""

    def setup_method(self):
        self.formatter = JSONFormatter()

    def test_formats_record_as_json(self):
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="test.py", lineno=1,
            msg="hello world", args=(), exc_info=None,
        )
        output = self.formatter.format(record)
        parsed = json.loads(output)
        assert parsed["level"] == "INFO"
        assert parsed["message"] == "hello world"
        assert parsed["module"] == "test"

    def test_merges_extra_fields(self):
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="test.py", lineno=1,
            msg="request", args=(), exc_info=None,
        )
        record.request_id = "abc-123"
        record.latency_ms = 150.5
        output = self.formatter.format(record)
        parsed = json.loads(output)
        assert parsed["request_id"] == "abc-123"
        assert parsed["latency_ms"] == 150.5

    def test_excludes_standard_log_fields(self):
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="test.py", lineno=1,
            msg="msg", args=(), exc_info=None,
        )
        output = self.formatter.format(record)
        parsed = json.loads(output)
        # Standard fields not in output
        assert "name" not in parsed
        assert "pathname" not in parsed
        assert "lineno" not in parsed


class TestGetLogger:
    """Test logger factory."""

    def test_returns_logger_with_handler(self):
        logger = get_logger("test-logger")
        assert isinstance(logger, logging.Logger)
        assert len(logger.handlers) == 1
        assert isinstance(logger.handlers[0].formatter, JSONFormatter)

    def test_reuses_existing_logger(self):
        logger1 = get_logger("test-logger")
        logger2 = get_logger("test-logger")
        assert logger1 is logger2
        # No duplicate handlers
        assert len(logger1.handlers) == 1


class TestMetricsCollector:
    """Test metrics collection and aggregation."""

    def setup_method(self):
        self.metrics = MetricsCollector()

    def test_record_request_increments_counters(self):
        self.metrics.record_request(latency_ms=100.0, input_tokens=50, output_tokens=30)
        assert self.metrics._requests_total == 1
        assert self.metrics._tokens_input == 50
        assert self.metrics._tokens_output == 30
        assert self.metrics._latency_sum == 100.0

    def test_record_error(self):
        self.metrics.record_request(latency_ms=100.0, error=True)
        self.metrics.record_request(latency_ms=100.0, error=False)
        assert self.metrics._requests_total == 2
        assert self.metrics._errors_total == 1

    def test_record_cache_hit(self):
        self.metrics.record_request(latency_ms=100.0, cache_hit=True)
        self.metrics.record_request(latency_ms=100.0, cache_hit=False)
        assert self.metrics._cache_hits == 1
        assert self.metrics._cache_misses == 1

    def test_summary_rates_are_floats(self):
        self.metrics.record_request(latency_ms=100.0, error=True, cache_hit=True)
        self.metrics.record_request(latency_ms=200.0, error=False, cache_hit=False)
        s = self.metrics.summary
        assert isinstance(s["error_rate"], float)
        assert isinstance(s["cache_hit_rate"], float)
        assert isinstance(s["avg_latency_ms"], float)
        assert s["error_rate"] == 0.5
        assert s["cache_hit_rate"] == 0.5
        assert s["avg_latency_ms"] == 150.0

    def test_summary_empty_state(self):
        s = self.metrics.summary
        assert s["total_requests"] == 0
        assert s["avg_latency_ms"] == 0.0
        assert s["error_rate"] == 0.0


class TestRequestTimer:
    """Test the request timer context manager."""

    def test_measures_elapsed_time(self):
        with RequestTimer() as timer:
            time.sleep(0.01)
        assert timer.elapsed_ms > 0
