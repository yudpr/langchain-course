from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage

from app.agent import ProductionAgent


class TestProductionAgent:
    """Test the agent graph without real LLM calls."""

    def setup_method(self):
        """Build agent then replace LLMs with mocks so tests don't cost API $."""
        self.agent = ProductionAgent()
        self.mock_primary = Mock()
        self.mock_fallback = Mock()
        self.agent.primary_llm = self.mock_primary
        self.agent.fallback_llm = self.mock_fallback

    def test_agent_builds_graph(self):
        assert self.agent.graph is not None

    def test_invoke_returns_response_on_first_attempt(self):
        self.mock_primary.invoke.return_value = AIMessage(
            content="Paris is the capital of France."
        )

        result = self.agent.invoke("What is the capital of France?")
        assert result["response"] == "Paris is the capital of France."
        assert "primary" in result["model_used"]
        assert "attempt 1" in result["model_used"]
        assert result["error"] is None

    @patch("app.agent.time.sleep", return_value=None)
    def test_retry_loop_exhausted_then_fallback(self, mock_sleep):
        """Primary fails all retries → fallback succeeds."""
        self.mock_primary.invoke.side_effect = Exception("API timeout")
        self.mock_fallback.invoke.return_value = AIMessage(
            content="Fallback response."
        )

        result = self.agent.invoke("Hello")
        assert result["response"] == "Fallback response."
        assert result["model_used"] == "fallback"
        assert result["error"] is None
        # Called sleep for each retry except the last
        assert mock_sleep.call_count == self.agent.max_retries - 1

    @patch("app.agent.time.sleep", return_value=None)
    def test_both_models_fail_returns_apology(self, mock_sleep):
        """Primary fails all retries, fallback fails → apology."""
        self.mock_primary.invoke.side_effect = Exception("Primary timeout")
        self.mock_fallback.invoke.side_effect = Exception("Fallback timeout")

        result = self.agent.invoke("Hello")
        assert "sorry" in result["response"].lower()
        assert result["model_used"] == "error_handler"

    @patch("app.agent.time.sleep", return_value=None)
    def test_retries_with_exponential_backoff(self, mock_sleep):
        """Verify backoff delays before fallback."""
        self.mock_primary.invoke.side_effect = Exception("fail")
        self.mock_fallback.invoke.return_value = AIMessage(content="ok")

        self.agent.invoke("test")
        # max_retries=3: attempt 1 fails, sleep(1); attempt 2 fails, sleep(2);
        # attempt 3 fails → fallback
        assert mock_sleep.call_count == 2
        mock_sleep.assert_any_call(1)  # 2^0
        mock_sleep.assert_any_call(2)  # 2^1

    @patch("app.agent.time.sleep", return_value=None)
    def test_succeeds_on_retry(self, mock_sleep):
        """Primary fails first 2 attempts, succeeds on 3rd."""
        self.mock_primary.invoke.side_effect = [
            Exception("fail1"),
            Exception("fail2"),
            AIMessage(content="Finally!"),
        ]

        result = self.agent.invoke("test")
        assert result["response"] == "Finally!"
        assert "primary" in result["model_used"]
        assert "attempt 3" in result["model_used"]
        assert mock_sleep.call_count == 2  # slept after attempt 1, attempt 2
