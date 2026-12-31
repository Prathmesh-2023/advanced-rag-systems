import os
import requests
from typing import Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv
from langchain_postgres import PGVector
from langchain_groq import ChatGroq
from langchain_community.embeddings import JinaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

load_dotenv()


@dataclass
class Config:
    # Database use pooler URL in production
    database_url: str = field(
        default_factory=lambda: (
            os.getenv("SUPABASE_DATABASE_URL")
            or os.getenv("DATABASE_URL")
            or "postgresql://postgres:postgres@localhost:5432/postgres"
        )
    )

    collection_name: str = "production_documents"

    # Model setting
    session: requests.Session = field(default_factory=requests.Session)
    api_key = os.getenv("JINA_API_KEY")

    embeddings = JinaEmbeddings(
        session=session,
        model_name="jina-embeddings-v2-base-en",
        jina_api_key=api_key,  # type: ignore
    )

    chat_model: str = "openai/gpt-oss-120b"
    temperature: float = 0.0

    # Search settings
    default_k: int = 5
    min_similarity: float = 0.5


class RAGService:
    """Production-ready RAG service with pgvector"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self._vectorStore = None
        self._chain = None

    @property
    def vectorStore(self) -> PGVector:
        """Lazy initialization of vectorstore"""
        if self._vectorStore is None:
            self._vectorStore = PGVector(
                embeddings=self.config.embeddings,
                collection_name=self.config.collection_name,
                connection=self.config.database_url,
                use_jsonb=True,
            )

        return self._vectorStore

    @property
    def chain(self):
        """Lazy initialization of RAG Chain"""
        if self._chain is None:
            self._chain = self._create_chain()
        return self._chain

    def _create_chain(self):
        """Create the RAG chain"""
        retriever = self.vectorStore.as_retriever(
            search_kwargs={"k": self.config.default_k}
        )

        llm = ChatGroq(
            model=self.config.chat_model, temperature=self.config.temperature
        )

        prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant. Answer the question based on the provided context.

Context:
{context}

Question: {question}

Answer concisely and accurately. If the context doesn't contain relevant information,
say "I don't have enough information to answer that question."
            """)

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        return (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Add documents to the vectorstore"""
        return self.vectorStore.add_documents(documents)
