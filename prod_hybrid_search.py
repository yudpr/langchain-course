from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document

import tempfile

from dotenv import load_dotenv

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

load_dotenv()

# Create embeddings model (shared across retrievers)
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# BM25 works on raw text — no vector store needed
bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 3  # Return top 3


def search_query(query, name, retriever):
    """Search a query and show results."""
    results = retriever.invoke(query)

    print(f"\n{name} — Query: '{query}'")
    for i, doc in enumerate(results[:3]):
        preview = doc.page_content[:80] + "..."
        print(f"  {i+1}. {preview}")

    return results


# Test queries designed to challenge vector search
test_queries = [
    "SKU-7742X specifications",    # Exact product code
    "E_CONN_REFUSED error",         # Error code lookup
    "How do I authenticate?",       # Semantic question
    "WCAG compliance",              # Acronym match
    "router configuration",         # General semantic
]


if __name__ == "__main__":
    print(f"Loaded {len(documents)} documents")
    print("BM25 retriever ready")

    with tempfile.TemporaryDirectory() as tmpdir:
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=tmpdir,
        )
        vector_retriever = vectorstore.as_retriever(
            search_kwargs={"k": 3},
        )
        print("Vector retriever ready")

        # Combine BM25 (keyword) with vector (semantic)
        ensemble_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, vector_retriever],
            weights=[0.5, 0.5],  # Equal weight to both
        )
        print("Hybrid retriever ready")

        # Compare all three: vector-only, BM25-only, and hybrid
        for query in test_queries:
            print("\n" + "=" * 60)
            search_query(query, "Vector", vector_retriever)
            search_query(query, "BM25", bm25_retriever)
            search_query(query, "Hybrid", ensemble_retriever)