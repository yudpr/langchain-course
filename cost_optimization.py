import hashlib
import json
import time
from typing import Optional, Tuple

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


class ExactMatchCache:
    """Cache LLM responses keyed by normalized query text (MD5 hash).

    Lowercase + strip normalization means "What is Python?" and
    "what is python?" hit the same cache entry. This is the safest
    caching strategy — zero risk of returning a wrong answer because
    there's no fuzzy matching.

    For semantic matching (different words, same meaning), you'd need
    embedding-based similarity — but that trades safety for coverage.
    Most production systems use exact match as the primary cache tier.
    """

    def __init__(self):
        self._store: dict[str, dict] = {}

    @staticmethod
    def _normalize(query: str) -> str:
        return hashlib.md5(query.lower().strip().encode()).hexdigest()

    def get(self, query: str) -> Optional[str]:
        """Return cached response for this exact (normalized) query, or None."""
        key = self._normalize(query)
        entry = self._store.get(key)
        return entry["response"] if entry else None

    def set(self, query: str, response: str) -> None:
        """Cache a query → response pair."""
        key = self._normalize(query)
        self._store[key] = {"query": query, "response": response}

    def stats(self) -> dict:
        return {"cached_queries": len(self._store)}


class CachedLLM:
    """LLM wrapper with exact-match response caching.

    Saves both latency and API cost: a cache hit avoids the LLM call
    entirely (~1-2s → <1ms), while a cache miss costs the same as an
    uncached call plus a trivial dict write.
    """

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.cache = ExactMatchCache()
        self.cache_hits = 0
        self.cache_misses = 0

    @traceable(name="cached_invoke")
    def invoke(self, query: str) -> Tuple[str, bool, float]:
        """Invoke with exact-match caching.

        Returns:
            (response, from_cache, elapsed_seconds)
        """
        t0 = time.perf_counter()

        cached = self.cache.get(query)
        if cached:
            self.cache_hits += 1
            return cached, True, time.perf_counter() - t0

        self.cache_misses += 1
        response = self.llm.invoke(query)
        result = response.content
        self.cache.set(query, result)

        return result, False, time.perf_counter() - t0

    def get_stats(self) -> dict:
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total if total > 0 else 0
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": f"{hit_rate:.1%}",
        }


def demo_caching():
    """Demonstrate exact-match response caching with timing.

    Queries 1 and 3 are byte-identical ("What is Python?").
    Query 4 is normalized to the same key ("what is python?" →
    "what is python?") so it also hits the cache.
    """

    llm = CachedLLM()

    queries = [
        "What is Python?",
        "What is JavaScript?",
        "What is Python?",          # exact match
        "what is python?",          # normalized match (lowercase)
        "What is Rust?",
    ]

    print("\nCaching Demo:\n")

    for query in queries:
        result, from_cache, elapsed = llm.invoke(query)
        source = "CACHE" if from_cache else "LLM  "
        print(f"[{source}] {elapsed*1000:6.1f}ms | {query} -> {result[:40]}...")

    print(f"\nStats: {llm.get_stats()}")


# ---------------------------------------------------------------------------
# Tier 2: topic-based caching (classify → cache by topic + question_type)
# ---------------------------------------------------------------------------
#
# Exact-match caching (Tier 1 above) only helps when the user repeats the
# same question verbatim.  Topic-based caching groups queries that ask the
# same kind of thing about the same subject, even when worded differently:
# "What is Python?" and "Tell me about the Python language" both extract
# topic=Python + type=definition, so the second query hits the cache.
#
# The LLM discovers topics on its own — no hardcoded menu.  "What is
# pizza?" works the same as "What is Python?" without any code change.
# This is safer than embedding-based semantic similarity because the
# classifier explicitly names what the query is about, so there's no
# floating threshold to tune and no risk of confusing "Python" the
# language with "Monty Python" the comedy group.
#
# question_type is a small fixed enum for caching structure; topic is
# open-ended and adapts to any domain.

CLASSIFY_PROMPT = """Extract the topic and question type from this query.

Return ONLY a JSON object. No explanation, no markdown.

question_type must be one of:
  definition  — "What is X?", "Tell me about Y", "Explain Z"
  how_to      — "How do I X?", "Steps to build Y"
  example     — "Show me X code", "Give me an example of Y"
  comparison  — "X vs Y", "How does X compare to Z"

topic: a short label for what the query is about (1-5 words).
Be consistent — use the same topic label for queries about the same
subject even when phrased differently.

Example:
Query: "Tell me about the Python programming language"
{{"topic": "Python", "question_type": "definition"}}

Query: "How do I make sourdough bread?"
{{"topic": "sourdough bread", "question_type": "how_to"}}

Query: {query}"""


def _classify(llm: ChatOpenAI, query: str) -> dict:
    """Classify *query* into {topic, question_type} via a cheap LLM call."""
    # Use replace() instead of str.format() — str.format() crashes if the
    # query itself contains curly braces (e.g. "Compare dict{} vs set{}").
    prompt = CLASSIFY_PROMPT.replace("{query}", query)
    response = llm.invoke(prompt)
    raw = response.content.strip()
    # LLMs sometimes wrap JSON in markdown code fences — strip them
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]  # drop opening ```json line
        raw = raw.rsplit("```", 1)[0]  # drop closing ``` line
    return json.loads(raw)


def _cache_key(topic: str, question_type: str) -> str:
    """Build a deterministic cache key from topic + question_type."""
    normalized_topic = topic.lower().strip()
    return f"{normalized_topic}:{question_type}"


class TopicCache:
    """Cache LLM responses keyed by (topic, question_type).

    Two queries about the same topic asking the same kind of question
    share a cache entry — regardless of wording.  The classification
    step costs one small LLM call, but saves a full generation call
    on cache hits.
    """

    def __init__(self):
        self._store: dict[str, dict] = {}

    def get(self, topic: str, question_type: str) -> Optional[str]:
        """Return cached response for this topic + question_type, or None."""
        key = _cache_key(topic, question_type)
        entry = self._store.get(key)
        return entry["response"] if entry else None

    def set(self, topic: str, question_type: str, response: str) -> None:
        """Cache a response under its topic + question_type key."""
        key = _cache_key(topic, question_type)
        self._store[key] = {
            "topic": topic,
            "question_type": question_type,
            "response": response,
        }

    def stats(self) -> dict:
        return {"cached_topics": len(self._store)}


class TopicCachedLLM:
    """LLM wrapper with topic-based caching (Tier 2).

    Adds a classification step before every call: cheap classifier LLM
    → topic + question_type → cache lookup → (hit: return cached |
    miss: call main LLM and cache).
    """

    def __init__(self):
        # A single model instance handles both classification and generation.
        # In production you might use gpt-4o-mini for the classifier and a
        # stronger model (gpt-4o) for generation — same pattern, two clients.
        self.classifier = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.cache = TopicCache()
        self.hits = 0
        self.misses = 0

    @traceable(name="topic_cached_invoke")
    def invoke(self, query: str) -> Tuple[str, bool, str, str, float]:
        """Invoke with topic-based caching.

        Returns:
            (response, from_cache, topic, question_type, elapsed_seconds)
        """
        t0 = time.perf_counter()

        # Step 1: classify (always — the cost of entry)
        classification = _classify(self.classifier, query)
        topic = classification["topic"]
        question_type = classification["question_type"]

        # Step 2: check cache
        cached = self.cache.get(topic, question_type)
        if cached:
            self.hits += 1
            return cached, True, topic, question_type, time.perf_counter() - t0

        # Step 3: generate and cache
        self.misses += 1
        response = self.llm.invoke(query)
        result = response.content
        self.cache.set(topic, question_type, result)

        return result, False, topic, question_type, time.perf_counter() - t0

    def get_stats(self) -> dict:
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0
        return {
            **self.cache.stats(),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{hit_rate:.1%}",
        }


def demo_topic_caching():
    """Demonstrate topic-based response caching (open-ended topics).

    Queries 1 and 3 are worded differently but extract to the same
    topic + question_type (Python, definition) — cache hit.  Query 4
    is a different question_type (example) so it misses.  Query 5
    shows the classifier adapting to a completely new domain (food)
    without any code change.
    """

    llm = TopicCachedLLM()

    queries = [
        "What is Python?",
        "What is JavaScript?",
        "Tell me about the Python programming language",  # same topic+type as #1
        "Show me a Python code example",                  # same topic, different type
        "What is pizza?",                                 # new domain — still works
    ]

    print("\n" + "=" * 60)
    print("Topic Caching Demo")
    print("=" * 60 + "\n")

    for query in queries:
        result, from_cache, topic, qtype, elapsed = llm.invoke(query)
        source = "CACHE" if from_cache else "LLM  "
        key = _cache_key(topic, qtype)
        print(f"[{source}] {elapsed*1000:6.1f}ms | {key:40s} | {query[:50]}")
        if from_cache:
            print(f"        → {result[:60]}...")

    print(f"\nStats: {llm.get_stats()}")


if __name__ == "__main__":
    # demo_token_budgeting()
    # demo_caching()
    demo_topic_caching()
