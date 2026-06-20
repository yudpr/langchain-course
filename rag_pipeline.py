import tempfile

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

load_dotenv()

embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")
llm = init_chat_model(model="gpt-4o-mini", temperature=0.2)

# Sample knowledge base
KNOWLEDGE_BASE = """# LangChain Framework

LangChain is a framework for developing applications powered by language models. It was created by Harrison Chase in October 2022.

## Core Components

1. **Models**: LangChain supports various LLM providers including OpenAI, Anthropic, and local models.

2. **Prompts**: Templates for structuring inputs to language models.

3. **Chains**: Sequences of calls to models and other components.

4. **Agents**: Systems that use LLMs to determine which actions to take.

5. **Memory**: Components for persisting state between chain/agent calls.

## LangGraph

LangGraph is a library for building stateful, multi-actor applications. Key features:
- State management
- Cycles and loops
- Human-in-the-loop
- Persistence

## Pricing

LangChain itself is open source and free. LangSmith (the observability platform) has a free tier and paid plans starting at $39/month.

## Getting Started

Install with: pip install langchain langchain-openai
Create your first chain in under 10 lines of code.
"""


def build_index(persist_directory: str):
    """Split the knowledge base into chunks and index them in a Chroma vector store."""

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    doc = Document(
        page_content=KNOWLEDGE_BASE, metadata={"source": "langchain_knowledge_base.md"}
    )

    chunks = splitter.split_documents([doc])

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        persist_directory=persist_directory,
    )
    return vector_store


def compare_splitters():
    """Compare RecursiveCharacterTextSplitter vs MarkdownHeaderTextSplitter."""

    doc = Document(
        page_content=KNOWLEDGE_BASE, metadata={"source": "langchain_knowledge_base.md"}
    )

    # Approach 1: RecursiveCharacterTextSplitter
    recursive = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    recursive_chunks = recursive.split_documents([doc])

    print("=== RecursiveCharacterTextSplitter (chunk_size=500) ===")
    for i, chunk in enumerate(recursive_chunks):
        print(
            f"Chunk {i+1} ({len(chunk.page_content)} chars): "
            f"metadata={chunk.metadata}"
        )
        print(f"  Preview: {chunk.page_content[:120]}...\n")

    # Approach 2: MarkdownHeaderTextSplitter
    markdown = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
    )
    markdown_chunks = markdown.split_text(KNOWLEDGE_BASE)

    print("=== MarkdownHeaderTextSplitter ===")
    for i, chunk in enumerate(markdown_chunks):
        print(
            f"Chunk {i+1} ({len(chunk.page_content)} chars): "
            f"metadata={chunk.metadata}"
        )
        print(f"  Preview: {chunk.page_content[:120]}...\n")


if __name__ == "__main__":
    compare_splitters()
