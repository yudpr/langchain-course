from typing import Tuple

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langsmith import traceable

load_dotenv()


def _estimate_tokens(text: str) -> int:
    """Rough token count using the word-count heuristic.

    Production code would use ``tiktoken.encoding_for_model(...)`` for an
    exact count, but ``words × 1.3`` is fast, dependency-free, and close
    enough for budget gating.
    """
    return int(len(text.split()) * 1.3)


# Note: there is intentionally no "IndexBudget" class here.  The index
# (embedding) phase doesn't need a runtime gate — the splitter guarantees
# every chunk fits the model's limit by design, and cost is estimated
# upfront from chunk size × corpus size.  The gate pattern only makes
# sense in the query phase, where each request is unpredictable and
# rejecting one has no side effects.
#
# Production scoping — per-user, per-endpoint (e.g., gpt-40, gpt-4o-mini, 
# deepseek-v4-flash endpoints.) budgets:
# ---------------------------------------------------
# TokenBudget in this file is a global, single-tenant budget.  In 
# production you almost always want budgets keyed by (user_id, endpoint) 
# because:
#
# • Different users have different quotas (free vs pro vs enterprise).
# • Different endpoints have wildly different costs — a gpt-4o call can
#   be 10–20× more expensive than gpt-4o-mini.  A single global cap lets
#   a cheap endpoint burn the same quota as an expensive one.
# • Without per-user tracking, one abusive or buggy client exhausts the
#   shared budget and every other user is denied service.
# • Rate limits from the LLM provider are also per-endpoint, so the
#   budget layer should mirror that dimensionality.


class TokenBudget:
    """Track query-phase token usage and enforce a per-request cap."""

    def __init__(self, max_tokens_per_request: int = 4000) -> None:
        self.max_per_request = max_tokens_per_request
        self.usage: dict = {"total_input": 0, "total_output": 0, "requests": 0}

    def check_budget(self, text: str) -> Tuple[bool, int]:
        """Return (within_budget, estimated_tokens) for *text*."""
        tokens = _estimate_tokens(text)
        return tokens <= self.max_per_request, tokens

    def record_usage(self, input_tokens: int, output_tokens: int) -> None:
        """Accumulate token counts after a successful LLM call."""
        self.usage["total_input"] += input_tokens
        self.usage["total_output"] += output_tokens
        self.usage["requests"] += 1

    def get_stats(self) -> dict:
        """Return a snapshot of cumulative usage."""
        total = self.usage["total_input"] + self.usage["total_output"]
        return {
            **self.usage,
            "total_tokens": total,
            "avg_per_request": total / max(self.usage["requests"], 1),
        }


class BudgetedLLM:
    """LLM wrapper that rejects queries over budget before calling the API."""

    def __init__(self, max_tokens: int = 4000) -> None:
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.budget = TokenBudget(max_tokens_per_request=max_tokens)

    @traceable(name="budgeted_invoke")
    def invoke(self, query: str) -> str:
        """Run *query* through the LLM, guarded by the token budget."""
        within_budget, tokens = self.budget.check_budget(query)

        if not within_budget:
            raise ValueError(
                f"Query exceeds token budget: {tokens}"
                f" > {self.budget.max_per_request}"
            )

        response = self.llm.invoke(query)
        result = response.content

        output_tokens = _estimate_tokens(result)
        self.budget.record_usage(tokens, output_tokens)
        return result

    def get_stats(self) -> dict:
        """Proxy to the underlying TokenBudget stats."""
        return self.budget.get_stats()


def demo_token_budgeting() -> None:
    """Query-phase demo: one small query passes, one oversized query is rejected."""

    llm = BudgetedLLM(max_tokens=100)

    queries = [
        "What is AI?",
        "Explain " + "very " * 100 + "complex topic",
    ]

    print("\nToken Budgeting Demo:\n")

    for query in queries:
        try:
            result = llm.invoke(query)
            print(f"✅ {query[:40]}... -> {result[:30]}...")
        except ValueError as exc:
            print(f"❌ {query[:40]}... -> {exc}")

    print(f"\nUsage: {llm.get_stats()}")


if __name__ == "__main__":
    demo_token_budgeting()
