import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

load_dotenv()

def connect_to_supabase():
    """Connect to Supabase pgvector"""

    # Use Supabase connection pooler when available; falls back to local.
    # The pooler (pooler.supabase.com) multiplexes short-lived script
    # connections and avoids WSL2 IPv6 issues with direct connections.
    SUPABASE_DATABASE_URL = os.getenv("SUPABASE_DATABASE_URL")
    DATABASE_URL = SUPABASE_DATABASE_URL or os.getenv(
        "DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/postgres"
    )

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Note: Supabase has pgvector pre-installed
    vectorstore = PGVector(
        embeddings=embeddings,
        collection_name="production_docs",
        connection=DATABASE_URL,
        use_jsonb=True,
    )

    return vectorstore


def verify_connection(vectorstore):
    """Verify the connection works"""
    from langchain_core.documents import Document

    # Add a test document
    test_doc = Document(
        page_content="This is a test document to verify Supabase connection.",
        metadata={"test": True},
    )

    try:
        ids = vectorstore.add_documents([test_doc])
        print(f"✅ Added test document: {ids[0]}")

        # Search for it
        results = vectorstore.similarity_search("test document", k=1)
        if results:
            print(f"✅ Search works: {results[0].page_content[:50]}...")

        # Clean up
        vectorstore.delete(ids)
        vectorstore.delete_collection()
        print("✅ Cleanup complete")

        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


if __name__ == "__main__":
    store = connect_to_supabase()
    verify_connection(store)
