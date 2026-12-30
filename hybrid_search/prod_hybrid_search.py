from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

documents = [
    Document(
        page_content="Product SKU-7742X is our flagship router. It supports "
        "gigabit speeds and advanced QoS features.",
        metadata={"type": "product"},
    ),
    Document(
        page_content="For network connectivity issues, first check the "
        "ethernet cable and router status lights.",
        metadata={"type": "troubleshooting"},
    ),
    Document(
        page_content="Error code E_CONN_REFUSED indicates the server "
        "rejected the connection. Check firewall settings.",
        metadata={"type": "error"},
    ),
    Document(
        page_content="The authentication process requires valid credentials. "
        "Use OAuth2 for secure API access.",
        metadata={"type": "auth"},
    ),
    Document(
        page_content="Router configuration guide: Access the admin panel "
        "at 192.168.1.1 to modify settings.",
        metadata={"type": "config"},
    ),
    Document(
        page_content="WCAG 2.1 compliance requires all images to have "
        "alt text and sufficient color contrast.",
        metadata={"type": "compliance"},
    ),
]

print(f"Loaded {len(documents)} documents")

# Create Vector Store
vectorStore = Chroma.from_documents(
    documents=documents, collection_name="hybrid_test", persist_directory="./chromadb"
)

# Vector Retriever
vector_Retriever = vectorStore.as_retriever(search_kwargs={"k": 3})

print("Vector Retriever ready")

# BM25 Retriever
bm25_Retriever = BM25Retriever.from_documents(documents, k=3)

print("BM25 Retriever ready")

# Combine using EnsembleRetriever
ensembleRetriever = EnsembleRetriever(
    retrievers=[bm25_Retriever, vector_Retriever], weights=[0.5, 0.5]
)

print("Hybrid retriever ready")


def test_query(query, name, retriever):
    """Test a query and show results"""

    results = retriever.invoke(query)

    print(f'\n{name} - Query: "{query}"')

    for i, doc in enumerate(results[:3]):
        preview = doc.page_content[:80] + "..."
        print(f"  {i+1}. {preview}")

    return results


# Test queries
test_queries = [
    "SKU-7742X specifications",
    "E_CONN_REFUSED error",
    "How do I authenticate?",
    "WCAG compliance",
    "router configuration",
]

for query in test_queries:

    print("=" * 60)

    # Vector Search
    vector_results = test_query(query, "VECTOR", vector_Retriever)

    # BM25 Search
    bm25_results = test_query(query, "BM25", bm25_Retriever)

    # Hybrid Search
    hybrid_results = test_query(query, "HYBRID", ensembleRetriever)
