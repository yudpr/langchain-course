import tempfile

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv()

embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")

# Sample documents
SAMPLE_DOCS = [
    Document(
        page_content="LangChain is a framework for developing applications powered by language models.",
        metadata={"source": "langchain_docs", "topic": "overview"},
    ),
    Document(
        page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs.",
        metadata={"source": "langgraph_docs", "topic": "overview"},
    ),
    Document(
        page_content="Vector stores are databases optimized for storing and searching embeddings.",
        metadata={"source": "vector_guide", "topic": "database"},
    ),
    Document(
        page_content="RAG combines retrieval with generation for more accurate LLM responses.",
        metadata={"source": "rag_guide", "topic": "architecture"},
    ),
    Document(
        page_content="Embeddings convert text into numerical vectors for semantic similarity.",
        metadata={"source": "embeddings_guide", "topic": "fundamentals"},
    ),
    Document(
        page_content="Chroma is an open-source embedding database for AI applications.",
        metadata={"source": "chroma_docs", "topic": "database"},
    ),
    Document(
        page_content="FAISS is a library for efficient similarity search developed by Facebook.",
        metadata={"source": "faiss_docs", "topic": "database"},
    ),
    Document(
        page_content="Pinecone is a managed vector database service for production workloads.",
        metadata={"source": "pinecone_docs", "topic": "database"},
    ),
]


def index_and_search():
    """Basic ChromaDB usage: index plain dicts and query with raw distances."""
    chroma_client = chromadb.Client()

    collection_name = "test_collection"
    collection = chroma_client.get_or_create_collection(collection_name)

    documents = [
        {"id": "doc1", "content": "Hello, world!"},
        {"id": "doc2", "content": "How are you today?"},
        {"id": "doc3", "content": "Goodbye, see you later!"},
    ]

    for doc in documents:
        collection.upsert(ids=doc["id"], documents=[doc["content"]])
        print(f"Inserted {doc['id']} into collection.")

    query = "how are you today?"

    print(f"Send query: {query}")
    answer = collection.query(
        query_texts=[query],
        n_results=3,
    )

    for i, (doc_id, content, distance) in enumerate(
        zip(answer["ids"][0], answer["documents"][0], answer["distances"][0])
    ):
        similarity = 1 / (1 + distance)
        print(
            f"Result {i+1}: id={doc_id} | content='{content}' | "
            f"distance={distance:.4f} | similarity={similarity:.4f}"
        )


def similarity_search_with_scores():
    """LangChain Chroma wrapper: index Document objects and search with scores."""
    with tempfile.TemporaryDirectory() as tmpdir:
        vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS,
            embedding=embeddings_model,
            persist_directory=tmpdir,
        )

        query = "Explain vector stores."
        results_with_scores = vectorstore.similarity_search_with_score(query, k=3)

        print(f"Top 3 results with scores for query '{query}':")
        for i, (doc, score) in enumerate(results_with_scores):
            similarity = 1 / (1 + score)
            print(
                f"Result {i+1}: {doc.page_content} "
                f"(Similarity: {similarity:.4f}, Source: {doc.metadata['source']})"
            )


def metadata_filtering():
    """Search with and without metadata filtering to compare results."""
    with tempfile.TemporaryDirectory() as tmpdir:
        vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS,
            embedding=embeddings_model,
            persist_directory=tmpdir
        )

        query = "What databases are available?"

        # without metadata filtering
        results = vectorstore.similarity_search_with_score(query, k=5)
        print(f"Results without metadata filtering for query '{query}':")
        for i, (doc, score) in enumerate(results):
            similarity = 1 / (1 + score)
            print(
                f"Result {i+1}: {doc.page_content} "
                f"(Similarity: {similarity:.4f}, Source: {doc.metadata['source']})"
            )

        # with metadata filtering
        filter_criteria = {"topic": "database"}
        filtered_results = vectorstore.similarity_search_with_score(
            query, k=5, filter=filter_criteria
        )
        print(f"\nResults with metadata filtering for query '{query}':")
        for i, (doc, score) in enumerate(filtered_results):
            similarity = 1 / (1 + score)
            print(
                f"Result {i+1}: {doc.page_content} "
                f"(Similarity: {similarity:.4f}, Source: {doc.metadata['source']})"
            )

if __name__ == "__main__":
    # index_and_search()
    # similarity_search_with_scores()
    metadata_filtering()
