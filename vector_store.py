import chromadb
from sentence_transformers import SentenceTransformer

from config import COLLECTION_NAME, EMBED_MODEL_NAME


class VectorStore:
    def __init__(self, embedder):
        self._embedder = embedder
        self._client = chromadb.EphemeralClient()
        self._next_id = 0
        self._make_collection()

    def _make_collection(self):
        self._collection = self._client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def add_texts(self, chunks: list, source: str) -> int:
        """Add text chunks to the vector database."""

        if not chunks:
            return 0

        embeddings = self._embedder.encode(chunks).tolist()

        ids = []
        for _ in chunks:
            ids.append(str(self._next_id))
            self._next_id += 1

        self._collection.add(
            documents=chunks,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{"source": source} for _ in chunks],
        )

        return len(chunks)

    def search(self, query: str, k: int = 4) -> list:
        """Search for the most similar chunks."""

        if self.count() == 0:
            return []

        query_embedding = self._embedder.encode(query).tolist()

        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        matches = []

        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        for document, metadata, distance in zip(
            documents, metadatas, distances
        ):
            matches.append(
                {
                    "document": document,
                    "source": metadata.get("source", "unknown"),
                    "similarity": 1 - distance,
                }
            )

        return matches

    def count(self) -> int:
        """Return number of stored chunks."""
        return self._collection.count()

    def reset(self):
        """Delete and recreate the collection."""

        try:
            self._client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

        self._next_id = 0
        self._make_collection()


# ---------------------- SELF TEST ---------------------- #

if __name__ == "__main__":
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    store = VectorStore(embedder)

    store.add_texts(
        [
            "Refunds are processed within 5 business days.",
            "Our office is open Monday to Friday.",
            "You can reset your password from the settings page.",
        ],
        source="faq.txt",
    )

    print(f"Stored chunks: {store.count()}\n")

    results = store.search(
        "How long does getting money back take?",
        k=2,
    )

    print("Top Results:\n")

    for m in results:
        print(f"Similarity : {m['similarity']:.3f}")
        print(f"Source     : {m['source']}")
        print(f"Document   : {m['document']}")
        print("-" * 50)