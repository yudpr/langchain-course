import time
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langsmith import traceable

from app.config import get_settings


# ---------------------------------------------------------------------------
# Agent State
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """
    State for the production agent.
    Uses Annotated with add_messages reducer for message accumulation.
    """
    messages: Annotated[list[BaseMessage], add_messages]
    error: Optional[str]
    retry_count: int
    model_used: str
    
# ---------------------------------------------------------------------------
# Agent Builder (feature #4 — error handling + retries)
# ---------------------------------------------------------------------------


class ProductionAgent:
    """Production LangGraph agent with exponential backoff and model fallback.

    Primary model is retried up to max_retries times with exponential
    backoff (1s, 2s, 4s, …).  If all attempts fail, a secondary fallback
    model is tried once.  If both fail, a graceful apology is returned
    instead of a 500 error.
    """

    def __init__(self):
        settings = get_settings()

        self.primary_llm = ChatOpenAI(
            model=settings.primary_model,
            temperature=0,
            timeout=30,
            max_retries=0,  # We handle retries ourselves
            api_key=settings.openai_api_key,
        )
        self.fallback_llm = ChatOpenAI(
            model=settings.fallback_model,
            temperature=0,
            timeout=30,
            max_retries=0,
            api_key=settings.openai_api_key,
        )
        self.max_retries = settings.max_retries
        self.graph = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph state machine."""

        def process_message(state: AgentState) -> dict:
            """Try primary model with exponential backoff retries.

            Retries up to self.max_retries times with delays of 1s, 2s, 4s…
            If all attempts fail, the error propagates to the fallback node.
            """
            last_error = ""
            for attempt in range(self.max_retries):
                try:
                    response = self.primary_llm.invoke(state["messages"])
                    return {
                        "messages": [response],
                        "error": None,
                        "model_used": f"primary (attempt {attempt + 1})",
                    }
                except Exception as e:
                    last_error = str(e)
                    if attempt < self.max_retries - 1:
                        time.sleep(2**attempt)  # 1s, 2s, 4s, …

            # All retries exhausted
            return {
                "error": last_error,
                "retry_count": self.max_retries,
                "model_used": "",
            }

        def try_fallback(state: AgentState) -> dict:
            """Fallback to secondary model."""
            try:
                response = self.fallback_llm.invoke(state["messages"])
                return {
                    "messages": [response],
                    "error": None,
                    "model_used": "fallback",
                }
            except Exception as e:
                return {
                    "error": str(e),
                    "model_used": "",
                }

        def handle_error(state: AgentState) -> dict:
            """Return a graceful error message."""
            return {
                "messages": [
                    AIMessage(content=(
                        "I'm sorry, I'm having trouble processing your request "
                        "right now. Please try again in a moment."
                    ))
                ],
                "model_used": "error_handler",
            }

        def route_after_process(state: AgentState) -> str:
            """Decide what to do after primary model (with retries)."""
            if state.get("error") is None:
                return "done"
            return "fallback"

        def route_after_fallback(state: AgentState) -> str:
            """Decide what to do after fallback attempt."""
            if state.get("error") is None:
                return "done"
            return "error"

        # Build the graph
        graph = StateGraph(AgentState)

        graph.add_node("process", process_message)
        graph.add_node("fallback", try_fallback)
        graph.add_node("error", handle_error)

        graph.add_edge(START, "process")
        graph.add_conditional_edges(
            "process",
            route_after_process,
            {"done": END, "fallback": "fallback"},
        )
        graph.add_conditional_edges(
            "fallback",
            route_after_fallback,
            {"done": END, "error": "error"},
        )
        graph.add_edge("error", END)

        return graph.compile()

    @traceable(name="production_agent_invoke")
    def invoke(self, message: str) -> dict:
        """
        Invoke the agent with a user message.
        Returns: {"response": str, "model_used": str, "error": str | None}
        """
        result = self.graph.invoke({
            "messages": [HumanMessage(content=message)],
            "error": None,
            "retry_count": 0,
            "model_used": "",
        })

        return {
            "response": result["messages"][-1].content,
            "model_used": result.get("model_used", "unknown"),
            "error": result.get("error"),
        }


if __name__ == "__main__":
    agent = ProductionAgent()

    queries = [
        "What is LangGraph in one sentence?",
        "What is 2 + 2?",
        "Explain the difference between RAG and fine-tuning in 2 sentences.",
    ]

    for i, query in enumerate(queries, 1):
        result = agent.invoke(query)
        print(f"--- Query {i} ---")
        print(f"Q: {query}")
        print(f"A: {result['response']}")
        print(f"Model: {result['model_used']}")
        print()