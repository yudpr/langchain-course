import chromadb


def index_and_search():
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

    answer = collection.query(
        query_texts=[query],
        n_results=3,
    )

    print(f"Get query result: {answer}")


if __name__ == "__main__":
    index_and_search()
