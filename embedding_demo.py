import os
import requests
from langchain_classic.embeddings import CacheBackedEmbeddings, JinaEmbeddings
from langchain_classic.storage import LocalFileStore
from dotenv import load_dotenv
import numpy as np

load_dotenv()

session = requests.Session()
embeddings = JinaEmbeddings(
    session=session, jina_api_key=os.getenv("JINA_API_KEY")  # type: ignore
)


def basic_embeddings():

    # single text
    text = "What is Machine Learning?"
    single_embedding = embeddings.embed_query(text)
    print(f"Vector dimensions: {len(single_embedding)}")
    print(f"First 5 values: {single_embedding[:5]}")
    print(f"Vector norm: {np.linalg.norm(single_embedding):.4f}")


# Caching
def embedding_caching():
    store = LocalFileStore(root_path="./chromadb")

    cached_embeddings = CacheBackedEmbeddings.from_bytes_store(
        underlying_embeddings=embeddings,
        document_embedding_cache=store,
        namespace="exercise",
    )

    text = "What is Reinforcement Learning?"

    # First call - hits API
    print("First call (API):")
    vectors1 = cached_embeddings.embed_documents([text])
    print(f"  Embedded {len(vectors1)} documents")

    # Second call - from cache
    print("\nSecond call (Cache):")
    vectors2 = cached_embeddings.embed_documents([text])
    print(f"  Embedded {len(vectors2)} documents")

    # Verify same results
    print(f"\nSame vectors: {np.allclose(vectors1[0], vectors2[0])}")


if __name__ == "__main__":
    # basic_embeddings()
    embedding_caching()
