import logging
import tempfile

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    MultiQueryRetriever,
    ParentDocumentRetriever,
)
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.stores import InMemoryStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

def demo_parent_document_retriever() -> None:
    """Parent Document Retriever: small chunks for search, large for context."""

    print("=" * 60)
    print("  PARENT DOCUMENT RETRIEVER")
    print("  Small chunks for precise search, large chunks for context")
    print("=" * 60)

    # Long document to demonstrate parent/child splitting
    long_doc = Document(
        page_content="""
# Complete Guide to Building AI Agents

## Chapter 1: Introduction to AI Agents

AI agents are autonomous systems that can perceive their environment, make decisions, and take actions to achieve goals. Unlike simple chatbots, agents can use tools, maintain state, and execute multi-step plans.

The key components of an AI agent include:
- A language model for reasoning
- Tools for interacting with external systems
- Memory for maintaining context
- A planning mechanism for complex tasks

## Chapter 2: Agent Frameworks

Several frameworks exist for building AI agents:

LangChain provides the foundational abstractions for chains and simple agents. It excels at straightforward tool-calling patterns and integrates with many LLM providers.

LangGraph extends LangChain for complex, stateful agents. It introduces graph-based state management, enabling cycles, human-in-the-loop workflows, and persistent execution.

CrewAI focuses on multi-agent collaboration, allowing teams of specialized agents to work together on complex tasks.

## Chapter 3: Production Considerations

Deploying agents to production requires careful attention to:
- Error handling and fallbacks
- Token usage optimization
- Observability and tracing
- Security and access control
- State persistence and recovery

LangSmith provides observability for LangChain/LangGraph applications, offering tracing, evaluation, and monitoring capabilities.
        """,
        metadata={"source": "ai_agents_guide.md"},
    )

    # Splitters: parent for final context, child for precise embedding search
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100
    )
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200, chunk_overlap=20
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        # Storage
        vectorstore = Chroma(
            collection_name="parent_child_demo",
            embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
            persist_directory=tmpdir,
        )
        store = InMemoryStore()

        # Create retriever
        retriever = ParentDocumentRetriever(
            vectorstore=vectorstore,
            docstore=store,
            child_splitter=child_splitter,
            parent_splitter=parent_splitter,
        )

        # Add document
        retriever.add_documents([long_doc])

        # Search
        query = "What is LangGraph used for?"

        print(f"\nQuery: {query}")

        # Child chunk retrieval (what embedding search matches)
        child_docs = vectorstore.similarity_search(query, k=1)
        if child_docs:
            print("\n--- Child Chunk (what search found) ---")
            print(f"Length: {len(child_docs[0].page_content)} chars")
            print(f"Content: {child_docs[0].page_content}")

        # Parent retrieval (returns full parent context)
        parent_docs = retriever.invoke(query)
        if parent_docs:
            print("\n--- Parent Chunk (what's returned) ---")
            print(f"Length: {len(parent_docs[0].page_content)} chars")
            preview = parent_docs[0].page_content[:300]
            print(f"Content preview: {preview}...")
        else:
            print("No parent documents retrieved.")


# Sample knowledge base for demos
TECH_DOCS = [
    Document(
        page_content="Python is a high-level programming language known for its simplicity and readability. It supports multiple programming paradigms including procedural, object-oriented, and functional programming. Python is widely used in web development, data science, artificial intelligence, and automation.",
        metadata={
            "topic": "programming",
            "language": "python",
            "difficulty": "beginner",
        },
    ),
    Document(
        page_content="JavaScript is the language of the web. It runs in browsers and on servers with Node.js. Modern frameworks like React, Vue, and Angular make building interactive web applications efficient. JavaScript supports asynchronous programming with Promises and async/await.",
        metadata={
            "topic": "programming",
            "language": "javascript",
            "difficulty": "intermediate",
        },
    ),
    Document(
        page_content="Machine learning is a subset of AI that enables systems to learn from data. Supervised learning uses labeled data, while unsupervised learning finds patterns in unlabeled data. Popular ML frameworks include TensorFlow, PyTorch, and scikit-learn.",
        metadata={
            "topic": "ai",
            "subtopic": "machine_learning",
            "difficulty": "advanced",
        },
    ),
    Document(
        page_content="LangChain is a framework for building LLM applications. It provides tools for prompts, chains, agents, and memory. LangChain supports multiple LLM providers including OpenAI, Anthropic, and local models.",
        metadata={
            "topic": "ai",
            "subtopic": "llm_frameworks",
            "difficulty": "intermediate",
        },
    ),
    Document(
        page_content="LangGraph is a library for building stateful, multi-actor applications with LLMs. Key features include state management, cycles and loops, human-in-the-loop workflows, and persistence. LangGraph extends LangChain for complex agent architectures.",
        metadata={
            "topic": "ai",
            "subtopic": "llm_frameworks",
            "difficulty": "advanced",
        },
    ),
    Document(
        page_content="Docker is a platform for containerizing applications. Containers package code and dependencies together for consistent deployment. Docker Compose orchestrates multi-container applications. Kubernetes scales Docker containers in production.",
        metadata={
            "topic": "devops",
            "subtopic": "containers",
            "difficulty": "intermediate",
        },
    ),
    Document(
        page_content="PostgreSQL is an advanced open-source relational database. It supports JSON data types, full-text search, and extensions like pgvector for vector similarity search. PostgreSQL is ACID compliant and highly extensible.",
        metadata={
            "topic": "database",
            "type": "relational",
            "difficulty": "intermediate",
        },
    ),
    Document(
        page_content="Vector databases like Pinecone, Chroma, and Qdrant are optimized for storing and searching embeddings. They enable semantic similarity search for RAG applications. Most support metadata filtering and hybrid search combining keywords with vectors.",
        metadata={"topic": "database", "type": "vector", "difficulty": "intermediate"},
    ),
]


INFO_BURIED = [
    Document(
        page_content="""ACME AI SOLUTIONS - COMPANY HISTORY AND TECHNOLOGY STACK

Founded in 2018 by three Stanford graduates, ACME AI Solutions began as a
small consulting firm helping enterprises adopt machine learning. Our first
office was a converted garage in Palo Alto, and we had just two laptops and
a dream. The early days were challenging - we survived on instant ramen and
the occasional pizza from the client meetings.

In 2019, we secured our first major contract with a Fortune 500 retailer,
helping them build a recommendation engine. This led to rapid growth and we
moved to a proper office space in San Francisco. By 2020, we had grown to
50 employees and opened offices in Austin and Seattle.

Our current technology stack has evolved significantly over the years. For
backend services, we use Python and FastAPI. Our data pipeline runs on
Apache Spark and Airflow. For frontend, we've standardized on React and
TypeScript.

LangChain is a framework for building LLM applications. It provides tools
for prompts, chains, agents, and memory. LangChain supports multiple LLM
providers including OpenAI, Anthropic, and local models like Llama.

The company culture at ACME emphasizes work-life balance. We offer unlimited
PTO, which most employees use for an average of 25 days per year. Our
engineering teams follow agile methodology with two-week sprints.

Our revenue has grown consistently, from $2M in 2019 to $45M in 2023. We
project $70M for 2024, driven by our new enterprise AI platform. The company
went through Series B funding in 2022, raising $80M at a $500M valuation.

Employee benefits include comprehensive health insurance through Aetna, a
401(k) with 4% matching, and a generous equity package.""",
        metadata={"source": "acme_company_overview.pdf"},
    ),
    Document(
        page_content="""ACME AI PLATFORM - TECHNICAL DOCUMENTATION v2.4

Chapter 1: System Architecture Overview

The ACME AI Platform is built on a microservices architecture deployed on
AWS EKS (Elastic Kubernetes Service). Each microservice is containerized
using Docker and orchestrated by Kubernetes. We use Istio as our service
mesh for traffic management and observability.

Our database layer consists of PostgreSQL for transactional data, Redis
for caching, and Pinecone for vector storage. All databases are deployed
in high-availability configurations with automatic failover.

Chapter 2: Authentication and Authorization

User authentication is handled through Auth0, supporting both SSO via SAML
2.0 and OAuth 2.0 flows. We implement role-based access control (RBAC) with
four default roles: Admin, Developer, Analyst, and Viewer.

Chapter 3: AI Framework Integration

LangGraph is a library for building stateful, multi-actor applications with
LLMs. Key features include state management, cycles and loops, human-in-the-
loop workflows, and persistence. LangGraph extends LangChain for complex
agent architectures.

Chapter 4: Monitoring and Logging

We use DataDog for application performance monitoring (APM) and log
aggregation. All services emit structured JSON logs that are collected and
indexed for searching. Alert thresholds are configured for latency (p99 >
500ms), error rates (> 1%), and resource utilization (CPU > 80%).

Chapter 5: Disaster Recovery

Our disaster recovery plan includes daily database backups stored in S3
with cross-region replication. RTO is 4 hours, and RPO is 1 hour.""",
        metadata={"source": "technical_docs_v2.4.pdf"},
    ),
]


def create_base_vectorstore() -> Chroma:
    """Create a Chroma vectorstore pre-loaded with TECH_DOCS."""
    with tempfile.TemporaryDirectory() as tmpdir:
        return Chroma.from_documents(
            documents=INFO_BURIED,
            embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
            persist_directory=tmpdir,
        )


def demo_contextual_compression() -> None:
    """Contextual Compression: LLM strips irrelevant content from retrieved chunks.

    Compression runs at query time only (not at indexing). The LLM is called
    once per retrieved chunk to extract relevant sentences before they reach
    the answer generator — trading extra LLM calls upfront for a smaller,
    less noisy final prompt.

    Worth it when:
    - Chunks are large and contain mixed/irrelevant content
    - You need high precision (focused retrieval)
    - The token savings on the answer LLM outweigh the compression cost

    In this file: INFO_BURIED makes compression visibly useful (the LLM
    strips company history fluff, keeping only framework facts), while
    TECH_DOCS would show no benefit — chunks are already focused so the
    compressor returns them nearly unchanged.
    """

    print("=" * 60)
    print("  CONTEXTUAL COMPRESSION RETRIEVER")
    print("  Extracts only query-relevant content from documents")
    print("=" * 60)

    vectorstore = create_base_vectorstore()
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    query = "What frameworks exist for building LLM applications?"

    print(f"\nQuery: {query}")

    # Without compression — returns full document chunks
    base_docs = vectorstore.as_retriever(search_kwargs={"k": 2}).invoke(query)
    print("\n--- WITHOUT Compression (full chunks) ---")
    for doc in base_docs:
        print(f"  Length: {len(doc.page_content)} chars")
        print(f"  Content: {doc.page_content[:150]}...\n")

    # --- Default compression ---
    # Built-in prompt: "extract any part of the context AS IS relevant
    # to answer the question. DO NOT edit the extracted parts."
    compressor = LLMChainExtractor.from_llm(llm)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
    )
    compressed_docs = compression_retriever.invoke(query)
    print("--- WITH Compression (default prompt) ---")
    for doc in compressed_docs:
        print(f"  Length: {len(doc.page_content)} chars")
        print(f"  Content: {doc.page_content}\n")

    # --- Custom compression ---
    # Override the prompt to be more aggressive: return only the single
    # most relevant sentence, not all relevant parts
    custom_prompt = PromptTemplate.from_template(
        """Given the question and context, return ONLY the one sentence
from the context that best answers the question. Return just the
sentence with no additional text.

Question: {question}
Context: {context}
Best sentence:"""
    )
    custom_compressor = LLMChainExtractor.from_llm(llm, prompt=custom_prompt)
    custom_retriever = ContextualCompressionRetriever(
        base_compressor=custom_compressor,
        base_retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
    )
    custom_docs = custom_retriever.invoke(query)
    print("--- WITH Compression (custom prompt: one sentence only) ---")
    for doc in custom_docs:
        print(f"  Length: {len(doc.page_content)} chars")
        print(f"  Content: {doc.page_content}\n")

# Enable logging to see multi-query generation
logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")
logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

def demo_multi_query_retriever() -> None:
    """Multi-Query Retriever generates multiple query perspectives.

    The LLM rewrites the query 3 different ways, retrieves documents
    for each variation, and de-duplicates the union — improving recall
    when the original query doesn't match the indexed vocabulary.
    """

    print("=" * 60)
    print("  MULTI-QUERY RETRIEVER")
    print("  Generates multiple perspectives on your question")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        vectorstore = Chroma.from_documents(
            documents=TECH_DOCS,
            embedding=OpenAIEmbeddings(model="text-embedding-3-small"),
            persist_directory=tmpdir,
        )
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

        # Create multi-query retriever
        retriever = MultiQueryRetriever.from_llm(
            retriever=vectorstore.as_retriever(search_kwargs={"k": 2}), llm=llm
        )

        query = "What tools can I use to build AI applications?"

        print(f"\n  Original Query: {query}")
        print("  The retriever will generate multiple query variations...\n")

        # Retrieve documents
        docs = retriever.invoke(query)

        print(f"  Retrieved {len(docs)} unique documents:")
        for i, doc in enumerate(docs):
            topic = doc.metadata.get("topic", "N/A")
            content = doc.page_content[:100]
            print(f"\n  {i+1}. [{topic}] {content}...")


if __name__ == "__main__":
    # demo_parent_document_retriever()
    # demo_contextual_compression()
    demo_multi_query_retriever()
