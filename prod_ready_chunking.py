from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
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


def smart_chunker(
    text: str,
    use_semantic: bool = True,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    semantic_percentile: int = 90,
    max_chunk_size: int = 2000,
    separators: list[str] | None = None,
) -> list[str]:
    """Semantic-first chunking with recursive re-split for oversized chunks.

    Args:
        text: The document text to split.
        use_semantic: Use SemanticChunker if True, else recursive directly.
        chunk_size: Target chunk size for recursive (fallback or primary).
        chunk_overlap: Character overlap between recursive chunks.
        semantic_percentile: Percentile threshold for semantic breakpoints.
        max_chunk_size: Semantic chunks larger than this are re-split at
            progressively lower percentiles, with recursive as last resort.
        separators: Priority-ordered separators for recursive splitting.
            Defaults to paragraph → line → sentence → word.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    if use_semantic:
        try:
            chunker = SemanticChunker(
                embeddings,
                breakpoint_threshold_type="percentile",
                breakpoint_threshold_amount=semantic_percentile,
            )
            semantic_chunks = chunker.split_text(text)

            # Re-split only oversized chunks with a tighter percentile —
            # the original percentile was too permissive and merged subtopics
            result: list[str] = []
            for chunk in semantic_chunks:
                if len(chunk) > max_chunk_size:
                    sub_chunks = _resplit_semantic(
                        chunk, embeddings,
                        percentile=semantic_percentile - 20,
                        max_size=max_chunk_size,
                    )
                    result.extend(sub_chunks)
                else:
                    result.append(chunk)

            return result

        except Exception as e:
            print(f"Semantic chunking failed ({e}), using recursive fallback")
            return _recursive_split(
                text, chunk_size, chunk_overlap, separators
            )

    return _recursive_split(text, chunk_size, chunk_overlap, separators)


def _resplit_semantic(
    text: str,
    embeddings: OpenAIEmbeddings,
    percentile: int,
    max_size: int,
) -> list[str]:
    """Re-split an oversized chunk at a lower percentile.

    Keeps lowering the percentile until chunks fit under max_size,
    bottoming out at recursive splitting if even the tightest semantic
    threshold can't break it down.
    """
    floor = 10  # don't go below 10th percentile — meaningless splits
    while percentile >= floor:
        chunker = SemanticChunker(
            embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=percentile,
        )
        chunks = chunker.split_text(text)
        if all(len(c) <= max_size for c in chunks):
            return chunks
        percentile -= 20  # try tighter

    # Even 10th percentile couldn't split small enough — fall back
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_size,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " "],
    )
    return splitter.split_text(text)


def _recursive_split(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str],
) -> list[str]:
    """Recursive splitter used as fallback or for re-splitting oversized chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
    )
    return splitter.split_text(text)


if __name__ == "__main__":
    chunks = smart_chunker(document, use_semantic=True)
    print(f"Created {len(chunks)} semantic chunks")