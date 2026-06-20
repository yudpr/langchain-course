import atexit
import logging
import tempfile
import time
from typing import List

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv()

logger = logging.getLogger(__name__)


def _retry_embedding(fn, *args, max_retries=3, **kwargs):
    """Retry an embedding call with exponential backoff on failure."""
    last_exc = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                delay = 2**attempt
                logger.warning(
                    "Embedding call failed (attempt %d/%d), retrying in %ds: %s",
                    attempt + 1,
                    max_retries,
                    delay,
                    exc,
                )
                time.sleep(delay)
    raise last_exc


def hybrid_retrieve(query, retrievers, weights, k=3, rrf_k=60):
    """Combine multiple retrievers using weighted Reciprocal Rank Fusion."""
    doc_scores = {}  # page_content -> (score, doc)

    for retriever, weight in zip(retrievers, weights):
        results = retriever.invoke(query)
        for rank, doc in enumerate(results):
            key = doc.page_content
            rrf_score = weight * (1.0 / (rank + rrf_k))
            if key in doc_scores:
                doc_scores[key] = (doc_scores[key][0] + rrf_score, doc)
            else:
                doc_scores[key] = (rrf_score, doc)

    sorted_docs = sorted(doc_scores.values(), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in sorted_docs[:k]]


# Support documents
documents = [
    Document(
        page_content="Product SKU-7742X is our flagship router. It supports gigabit speeds and advanced QoS features.",
        metadata={"type": "product"},
    ),
    Document(
        page_content="For network connectivity issues, first check the ethernet cable and router status lights.",
        metadata={"type": "troubleshooting"},
    ),
    Document(
        page_content="Error code E_CONN_REFUSED indicates the server rejected the connection. Check firewall settings.",
        metadata={"type": "error"},
    ),
    Document(
        page_content="The authentication process requires valid credentials. Use OAuth2 for secure API access.",
        metadata={"type": "auth"},
    ),
    Document(
        page_content="Router configuration guide: Access the admin panel at 192.168.1.1 to modify settings.",
        metadata={"type": "config"},
    ),
    Document(
        page_content="WCAG 2.1 compliance requires all images to have alt text and sufficient color contrast.",
        metadata={"type": "compliance"},
    ),
]


class HybridRetriever:
    """Production hybrid retriever with BM25 + Vector search."""

    def __init__(
        self,
        documents: List[Document],
        bm25_weight: float = 0.5,
        k: int = 4,
    ):
        self.k = k
        self.bm25_weight = bm25_weight
        self.vector_weight = 1 - bm25_weight
        self._cleaned_up = False

        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

        # Temp dir to avoid duplicate documents on re-runs
        self._tmpdir = tempfile.TemporaryDirectory()
        atexit.register(self.cleanup)

        logger.info("Creating vector store with %d documents...", len(documents))
        self.vectorstore = _retry_embedding(
            Chroma.from_documents,
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self._tmpdir.name,
        )
        self.vector_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": k},
        )

        # Create BM25 retriever
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = k

        # Store full documents for later BM25 rebuilds (preserves metadata)
        self._all_docs = list(documents)

    def search(self, query: str) -> List[Document]:
        """Run hybrid search using weighted RRF."""
        logger.info("Hybrid search: '%s'", query[:80])
        return hybrid_retrieve(
            query,
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[self.bm25_weight, self.vector_weight],
            k=self.k,
        )

    def add_documents(self, documents: List[Document]):
        """Add new documents to both retrievers."""
        logger.info("Adding %d documents...", len(documents))

        # Add to vector store (may call embedding API)
        _retry_embedding(self.vectorstore.add_documents, documents)

        # Recreate BM25 (it does not support incremental adds)
        self._all_docs.extend(documents)
        self.bm25_retriever = BM25Retriever.from_documents(self._all_docs)
        self.bm25_retriever.k = self.k

    def cleanup(self):
        """Remove the temporary vector store directory (idempotent)."""
        if not self._cleaned_up:
            self._cleaned_up = True
            self._tmpdir.cleanup()
            logger.info("Vector store temp dir cleaned up.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # Silence noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)

    retriever = HybridRetriever(documents, bm25_weight=0.5, k=4)

    try:
        query = "SKU-7742X specifications"
        results = retriever.search(query)

        sep = "─" * 50
        print(f"\n{sep}\nQuery: '{query}'\n{sep}", flush=True)
        for i, doc in enumerate(results):
            print(f"  {i + 1}. [{doc.metadata['type']}] {doc.page_content[:90]}")
        print(f"\n{sep}", flush=True)
    finally:
        retriever.cleanup()
