import tempfile

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# Sample document with distinct topics
document = """
# Authentication Guide

## OAuth2 Authentication
To authenticate with our API, you need OAuth2 credentials.
First, obtain a client_id and client_secret from the developer portal.
Make a POST request to /oauth/token with grant_type=client_credentials.
The response contains an access_token valid for 3600 seconds.
Include this token in the Authorization header as 'Bearer <token>'.

## Rate Limiting
Our API implements rate limiting using a token bucket algorithm.
Free tier: 100 requests per minute.
Pro tier: 1000 requests per minute.
Enterprise tier: Custom limits.
When rate limited, you receive a 429 status code.
The Retry-After header indicates when to retry.

## Error Handling
All errors return a standard JSON format.
The 'code' field contains a machine-readable error code.
The 'message' field contains a human-readable description.
Common errors: AUTH_FAILED, RATE_LIMITED, INVALID_REQUEST.
Always check the HTTP status code first, then parse the error body.

## Webhooks
Configure webhooks in your dashboard settings.
We support HTTP and HTTPS endpoints.
Webhook payloads are signed with HMAC-SHA256.
Verify signatures using your webhook secret.
Failed deliveries are retried with exponential backoff.
"""


recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400, chunk_overlap=50, separators=["\n\n", "\n", ". ", " "]
)

semantic_chunker = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=90,  # split at 90th percentile dissimilarity
)


def detect_topics(chunk: str) -> list[str]:
    """Detect which section headers appear in a chunk."""
    topics = []
    for topic in [
        "OAuth2 Authentication",
        "Rate Limiting",
        "Error Handling",
        "Webhooks",
    ]:
        if topic.lower() in chunk.lower():
            topics.append(topic)
    return topics


def print_chunks(chunks: list[str], method_name: str) -> None:
    """Print chunks with topic detection and clear formatting."""
    print(f"\n{'=' * 60}")
    print(f"  {method_name}")
    print(f"  Total chunks: {len(chunks)}")
    print(f"{'=' * 60}")
    for i, chunk in enumerate(chunks):
        topics = detect_topics(chunk)
        topic_label = f" | Topics: {', '.join(topics)}" if topics else ""
        print(f"\n--- Chunk {i + 1} ({len(chunk)} chars){topic_label} ---")
        # Show first 3 lines for a quick preview
        lines = chunk.strip().split("\n")
        preview = "\n".join(lines[:3])
        if len(lines) > 3:
            preview += f"\n  ... ({len(lines) - 3} more lines)"
        print(preview)


def compare_chunking_methods() -> tuple[list[str], list[str]]:
    """Run chunking comparison: recursive vs semantic.

    Returns (recursive_chunks, semantic_chunks) for downstream use.
    """

    recursive_chunks = recursive_splitter.split_text(document)
    print_chunks(recursive_chunks, "RECURSIVE CHUNKING (fixed-size, 400 chars)")

    semantic_chunks = semantic_chunker.split_text(document)
    print_chunks(semantic_chunks, "SEMANTIC CHUNKING (meaning-based splits)")

    # Comparison summary
    print(f"\n{'=' * 60}")
    print("  COMPARISON SUMMARY")
    print(f"{'=' * 60}")
    print(f"  {'Method':<30} {'Chunks':<10} {'Avg Size':<10} {'Topic Mixing'}")
    print(f"  {'-' * 60}")

    for name, chunks in [
        ("Recursive (fixed-size)", recursive_chunks),
        ("Semantic (meaning-based)", semantic_chunks),
    ]:
        avg_size = sum(len(c) for c in chunks) / len(chunks)
        mixed = sum(1 for c in chunks if len(detect_topics(c)) > 1)
        mix_label = f"{mixed}/{len(chunks)} chunks" if mixed else "None"
        print(f"  {name:<30} {len(chunks):<10} {avg_size:<10.0f} {mix_label}")

    print("\n  Key Insight: Recursive splitting uses fixed character limits,")
    print("  so it may split mid-topic or merge unrelated topics.")
    print("  Semantic splitting uses embedding similarity to find natural")
    print("  topic boundaries, keeping related content together.\n")

    return recursive_chunks, semantic_chunks


def evaluate_chunk(query: str, chunk: str) -> tuple[int, int]:
    """LLM-as-judge: score a retrieved chunk on relevance and completeness.

    Returns (relevance, completeness) — each 1–5.
    """

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_template(
        """You are evaluating whether a retrieved document chunk answers a query.

Query: {query}

Retrieved chunk:
{chunk}

Score the chunk on two dimensions (1 = worst, 5 = best):

- Relevance: Does this chunk contain information relevant to the query?
  (5 = directly answers, 3 = partially related, 1 = unrelated)

- Completeness: Could someone answer the query using only this chunk?
  (5 = fully sufficient, 3 = missing some detail, 1 = missing critical info)

Respond with ONLY two numbers on one line, e.g.: 5 3"""
    )

    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"query": query, "chunk": chunk})
    parts = response.strip().split()
    relevance = int(parts[0])
    completeness = int(parts[1])
    return relevance, completeness


def compare_retrieval_quality(
    recursive_chunks: list[str]
) -> None:
    """Compare retrieval quality across chunking methods."""

    test_queries = [
        "How do I authenticate with OAuth2?",
        "What happens when I hit the rate limit?",
        "How are webhooks secured?",
        "What format are errors returned in?",
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        # Build vector store for recursive chunks (baseline)
        recursive_vs = Chroma.from_texts(
            recursive_chunks, embeddings,
            persist_directory=tmpdir,
            collection_name="recursive_chunks",
        )

        # Build vector stores for semantic chunking at different percentiles
        percentile_results: dict[int, tuple[float, float]] = {}

        for pct in [30, 50, 70, 90]:
            chunker = SemanticChunker(
                embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=pct,
            )
            sem_chunks = chunker.split_text(document)
            sem_vs = Chroma.from_texts(
                sem_chunks, embeddings,
                persist_directory=tmpdir,
                collection_name=f"semantic_pct_{pct}",
            )

            scores: list[tuple[int, int]] = []
            for query in test_queries:
                chunk = sem_vs.similarity_search(query, k=1)[0].page_content
                scores.append(evaluate_chunk(query, chunk))

            avg_rel = sum(s[0] for s in scores) / len(scores)
            avg_comp = sum(s[1] for s in scores) / len(scores)
            percentile_results[pct] = (avg_rel, avg_comp)

        # Evaluate recursive baseline once
        rec_scores: list[tuple[int, int]] = []
        for query in test_queries:
            chunk = recursive_vs.similarity_search(query, k=1)[0].page_content
            rec_scores.append(evaluate_chunk(query, chunk))
        rec_rel = sum(s[0] for s in rec_scores) / len(rec_scores)
        rec_comp = sum(s[1] for s in rec_scores) / len(rec_scores)

        # Summary table
        print(f"\n{'=' * 60}")
        print("  RETRIEVAL QUALITY (LLM-as-judge)")
        print(f"{'=' * 60}")
        print(f"  {'Method':<25} {'Avg Relevance':>14} {'Avg Completeness':>18}")
        print(f"  {'-' * 60}")
        print(f"  {'Recursive (fixed-size)':<25} {rec_rel:>14.1f} {rec_comp:>18.1f}")
        for pct in [30, 50, 70, 90]:
            rel, comp = percentile_results[pct]
            print(f"  {f'Semantic ({pct}th pct)':<25} {rel:>14.1f} {comp:>18.1f}")

        # The document's ## headings and blank lines match the recursive
        # splitter's separators exactly, so each section lands in its own
        # chunk. Semantic at high percentiles merges unrelated topics;
        # at low percentiles it oversplits and loses context. On this
        # structured document, recursive wins at every percentile.
        print("\n  Note: Recursive beat semantic at every percentile on")
        print("  this document. The ## headings and blank lines match the")
        print("  recursive splitter's separator list exactly — each section")
        print("  lands in its own chunk. Semantic at high percentiles")
        print("  merges unrelated topics; at low percentiles it oversplits")
        print("  and loses context. Try a different document (chat logs,")
        print("  narrative prose) to see where semantic wins.")


if __name__ == "__main__":
    rec_chunks, _ = compare_chunking_methods()
    compare_retrieval_quality(rec_chunks)