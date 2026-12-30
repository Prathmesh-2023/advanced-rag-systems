import os
import requests

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import JinaEmbeddings
from langchain_chroma import Chroma

# Load environment variables
load_dotenv()

# --------------------------------------------------
# Sample Document
# --------------------------------------------------

document = """
# Authentication Guide

## OAuth2 Authentication
To authenticate with our API, you need OAuth2 credentials.
First, obtain a client_id and client_secret from the developer portal.
Make a POST request to /oauth/token with grant_type=client_credentials.
The response contains an access_token valid for 3600 seconds.
Include this token in the Authorization header as 'Bearer <token>'.

## Rate Limiting
Our API implements rate limiting using a token bucket algorithm.
Free tier: 100 requests per minute.
Pro tier: 1000 requests per minute.
Enterprise tier: Custom limits.
When rate limited, you receive a 429 status code.
The Retry-After header indicates when to retry.

## Error Handling
All errors return a standard JSON format.
The 'code' field contains a machine-readable error code.
The 'message' field contains a human-readable description.
Common errors: AUTH_FAILED, RATE_LIMITED, INVALID_REQUEST.
Always check the HTTP status code first, then parse the error body.

## Webhooks
Configure webhooks in your dashboard settings.
We support HTTP and HTTPS endpoints.
Webhook payloads are signed with HMAC-SHA256.
Verify signatures using your webhook secret.
Failed deliveries are retried with exponential backoff.
"""

# --------------------------------------------------
# 1. Jina Embeddings
# --------------------------------------------------

api_key = os.getenv("JINA_API_KEY")

if not api_key:
    raise ValueError("JINA_API_KEY not found. Check your .env file.")

session = requests.Session()

try:

    embeddings = JinaEmbeddings(
        session=session, jina_api_key=api_key, model_name="jina-embeddings-v2-base-en"  # type: ignore
    )

    # --------------------------------------------------
    # 2. Recursive Character Text Splitter
    # --------------------------------------------------

    recursive_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=50, separators=["\n\n", "\n", " ", ""]
    )

    recursive_chunks = recursive_splitter.split_text(document)

    print("\n========== RECURSIVE CHUNKING ==========")
    print(f"Total chunks: {len(recursive_chunks)}")

    for i, chunk in enumerate(recursive_chunks, start=1):
        print(f"\n--- Chunk {i} ({len(chunk)} characters) ---")
        print(chunk)

    # --------------------------------------------------
    # 3. Semantic Chunker
    # --------------------------------------------------

    semantic_chunker = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=70,
        min_chunk_size=100,
    )

    semantic_chunks = semantic_chunker.split_text(document)

    # Remove empty chunks
    semantic_chunks = [chunk for chunk in semantic_chunks if chunk.strip()]

    print("\n========== SEMANTIC CHUNKING ==========")
    print(f"Total chunks: {len(semantic_chunks)}")

    for i, chunk in enumerate(semantic_chunks, start=1):
        print(f"\n--- Chunk {i} ({len(chunk)} characters) ---")
        print(chunk)

    # --------------------------------------------------
    # 4. Chunking Comparison
    # --------------------------------------------------

    print("\n========== CHUNKING COMPARISON ==========")

    print(f"Recursive chunks: {len(recursive_chunks)}")
    print(f"Semantic chunks: {len(semantic_chunks)}")

    if recursive_chunks:
        print(
            "Recursive average length:",
            f"{sum(map(len, recursive_chunks)) / len(recursive_chunks):.2f}",
        )

    if semantic_chunks:
        print(
            "Semantic average length:",
            f"{sum(map(len, semantic_chunks)) / len(semantic_chunks):.2f}",
        )

    # --------------------------------------------------
    # 5. Create Separate Chroma Vector Stores
    # --------------------------------------------------

    recursive_vectorstore = Chroma.from_texts(
        texts=recursive_chunks, embedding=embeddings, collection_name="recursive_chunks"
    )

    semantic_vectorstore = Chroma.from_texts(
        texts=semantic_chunks, embedding=embeddings, collection_name="semantic_chunks"
    )

    print("\n========== COLLECTION COUNTS ==========")

    print("Recursive collection:", recursive_vectorstore._collection.count())

    print("Semantic collection:", semantic_vectorstore._collection.count())

    # --------------------------------------------------
    # 6. Test Queries
    # --------------------------------------------------

    test_queries = [
        "How do I authenticate with OAuth2?",
        "What happens when I hit the rate limit?",
        "How are webhooks secured?",
        "What format are errors returned in?",
    ]

    # --------------------------------------------------
    # 7. Retrieval Function
    # --------------------------------------------------

    def test_retrieval(query, vectorstore, name):

        results = vectorstore.similarity_search_with_score(query=query, k=3)

        print(f'\n{name} - Query: "{query}"')

        if not results:
            print("No documents retrieved!")
            return []

        retrieved_chunks = []

        for i, (doc, score) in enumerate(results, start=1):

            print(f"\nResult {i}")
            print(f"Distance: {score:.4f}")
            print(f"Content:\n{doc.page_content}")

            retrieved_chunks.append(doc.page_content)

        return retrieved_chunks

    # --------------------------------------------------
    # 8. Compare Retrieval Results
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("RETRIEVAL COMPARISON")
    print("=" * 60)

    for query in test_queries:

        print("\n" + "=" * 60)

        recursive_result = test_retrieval(query, recursive_vectorstore, "RECURSIVE")

        semantic_result = test_retrieval(query, semantic_vectorstore, "SEMANTIC")

    print("\nExperiment completed successfully!")

finally:
    # Close session only after all API requests finish
    session.close()
