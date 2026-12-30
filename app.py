from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import shutil
import os
from dotenv import load_dotenv

load_dotenv()

path = os.path.join(os.path.expanduser("~"), ".cache", "chroma")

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


def chroma_basics():

    # create vector store from documents initiall
    # vectorStore = Chroma.from_documents(
    #     documents=SAMPLE_DOCS,
    #     collection_name="documents",
    #     persist_directory="./chromadb",
    # )

    # if vector Store exits then ->
    vectorStore = Chroma(collection_name="documents", persist_directory="./chromadb")

    print(f"Vector store created: {vectorStore._collection.count()} documents")

    query = "What is Langchain?"

    results = vectorStore.similarity_search(query, k=2)

    print(f"Top 2 results for '{query}':")

    for i, doc in enumerate(results):
        print(f"Result {i+1}: {doc.page_content} ")


def similarity_search_with_scores():
    vectorStore = Chroma(collection_name="documents", persist_directory="./chromadb")

    query = "MonaLisa."
    result_with_scores = vectorStore.similarity_search_with_score(query, k=3)

    print(f"Top 3 results for '{query}': ")

    for i, (doc, score) in enumerate(result_with_scores):
        print(
            f"\nResult {i+1}: {doc.page_content}"
            f"(Distance: {score:.4f}, Source: {doc.metadata['source']})"
        )


def metadata_filtering():
    vectorStore = Chroma(collection_name="documents", persist_directory="./chromadb")

    query = "What databases are available"

    # WIthout metadata filtering
    results = vectorStore.similarity_search(query, k=5)
    print(f"Results without metadata filtering for query '{query}': ")

    for i, doc in enumerate(results):
        print(f"Result {i+1}: {doc.page_content}")

    # with metadata filtering
    filter_criteria = {"topic": "database"}
    filtered_results = vectorStore.similarity_search(
        query=query, k=5, filter=filter_criteria
    )
    print(f"\nResults with metadata filtering for query '{query}': ")
    for i, doc in enumerate(filtered_results):
        print(f"Results {i+1}: {doc.page_content}")


if __name__ == "__main__":
    # chroma_basics()
    # similarity_search_with_scores()
    metadata_filtering()
