import tempfile
import time

import numpy as np
from dotenv import load_dotenv
from langchain_openai.embeddings import OpenAIEmbeddings

load_dotenv()

embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")


def basic_embeddings():

    # single text
    text = "What is Machine Learning?"
    single_embedding = embeddings_model.embed_query(text)
    print(f"Vector dimensions: {len(single_embedding)}")
    print(f"First 5 values: {single_embedding[:5]}")
    print(f"Vector norm: {np.linalg.norm(single_embedding):.4f}")


def batch_embeddings():
    texts = [
        "What is Machine Learning?",
        "Explain the concept of overfitting in ML.",
        "How does a neural network work?",
    ]

    batch_embedding = embeddings_model.embed_documents(texts)
    for i, emb in enumerate(batch_embedding):
        print(f"Text {i+1} - Vector dimensions: {len(emb)}")
        print(f"Text {i+1} - First 5 values: {emb[:5]}")
        print(f"Text {i+1} - Vector norm: {np.linalg.norm(emb):.4f}")


def similarity_search():

    # Documents

    docs = [
        "Python is a programming language",
        "JavaScript is used for web development",
        "Machine learning enables AI applications",
        "Deep learning uses neural networks",
        "Cats are popular pets",
    ]

    query = "What programming languages exist?"

    # embed documents and query
    doc_vectors = embeddings_model.embed_documents(docs)
    query_vector = embeddings_model.embed_query(query)

    # compute cosine similarities
    # note: division is redundant since OpenAI vectors are normalized (norm ≈ 1.0)
    # but included here to show the full cosine formula
    def cosine_similarity(vec1, vec2):
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    similarities = [cosine_similarity(query_vector, doc_vec) for doc_vec in doc_vectors]

    # rank documents by similarity
    ranked_docs = sorted(zip(docs, similarities), key=lambda x: x[1], reverse=True)

    print(f"Query: {query}\n")
    print("Ranked by similarity:")
    for doc, score in ranked_docs:
        print(f"  {score:.4f}: {doc}")



# Caching ---
def embedding_caching():
    """Demonstrate CacheBackedEmbeddings — caches text→vector mappings locally.

    When to use:
        - Re-indexing large doc sets during development (avoids re-embedding
          unchanged documents on every run, saving API cost)
        - Document deduplication — same content under multiple IDs
        - Iterating on chunking strategy without re-embedding everything

    When NOT to use:
        - RAG query-time pipelines — queries are new text every time, the
          cache never hits. Vector DBs (pgvector, Chroma) are the source
          of truth for stored embeddings, not a local cache.

    Think of this as an API-cost optimization for repetitive embedding work,
    not as a substitute for storing vectors in a database.
    """
    from langchain_classic.embeddings.cache import CacheBackedEmbeddings

    from langchain_classic.storage import LocalFileStore

    with tempfile.TemporaryDirectory() as tempdir:
        store = LocalFileStore(root_path=tempdir)

        cached_embeddings = CacheBackedEmbeddings.from_bytes_store(
            underlying_embeddings=embeddings_model,
            document_embedding_cache=store,
            namespace="exercise",
        )

        text = "What is Reinforcement Learning?"

        # First call - hits API
        print("First call (API):")
        t0 = time.perf_counter()
        vectors1 = cached_embeddings.embed_documents([text])
        api_time = time.perf_counter() - t0
        print(f"  Embedded {len(vectors1)} documents in {api_time*1000:.1f}ms")

        # Second call - from cache
        print("\nSecond call (Cache):")
        t0 = time.perf_counter()
        vectors2 = cached_embeddings.embed_documents([text])
        cache_time = time.perf_counter() - t0
        print(f"  Embedded {len(vectors2)} documents in {cache_time*1000:.1f}ms")

        # Verify same results + show speedup
        print(f"\nSame vectors: {np.allclose(vectors1[0], vectors2[0])}")
        if cache_time > 0:
            print(f"Cache speedup: {api_time / cache_time:.1f}x faster")



if __name__ == "__main__":
    # basic_embeddings()
    # print("\n" + "=" * 60 + "\n")
    # batch_embeddings()
    # print("\n" + "=" * 60 + "\n")
    # similarity_search()
    embedding_caching()