from unittest.mock import Mock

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

    def test_invoke_returns_response_on_success(self):
        self.mock_primary.invoke.return_value = AIMessage(
            content="Paris is the capital of France."
        )

        result = self.agent.invoke("What is the capital of France?")
        assert result["response"] == "Paris is the capital of France."
        assert result["model_used"] == "primary"
        assert result["error"] is None

    def test_primary_failure_falls_back(self):
        self.mock_primary.invoke.side_effect = Exception("API timeout")
        self.mock_fallback.invoke.return_value = AIMessage(
            content="Fallback response."
        )

        result = self.agent.invoke("Hello")
        assert result["response"] == "Fallback response."
        assert result["model_used"] == "fallback"
        assert result["error"] is None

    def test_both_models_fail_returns_apology(self):
        self.mock_primary.invoke.side_effect = Exception("Primary timeout")
        self.mock_fallback.invoke.side_effect = Exception("Fallback timeout")

        result = self.agent.invoke("Hello")
        assert "sorry" in result["response"].lower()
        assert result["model_used"] == "error_handler"
