"""
tools/pinecone_tool.py
───────────────────────
Pinecone vector store initialization and management.
Handles index creation, upsert, and retriever creation.
"""

from pinecone import Pinecone, ServerlessSpec
from langchain_community.vectorstores import Pinecone as LangchainPinecone
from langchain.schema import Document
from typing import List

from config.settings import settings
from embeddings.hf_embeddings import get_embedding_model


def get_pinecone_client() -> Pinecone:
    """Initialize and return a Pinecone client."""
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    return pc


def create_index_if_not_exists(pc: Pinecone):
    """Create Pinecone index if it doesn't already exist."""
    existing_indexes = [idx.name for idx in pc.list_indexes()]

    if settings.PINECONE_INDEX_NAME not in existing_indexes:
        print(f"[Pinecone] Creating index: {settings.PINECONE_INDEX_NAME}")
        pc.create_index(
            name=settings.PINECONE_INDEX_NAME,
            dimension=settings.VECTOR_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region=settings.PINECONE_ENVIRONMENT,
            ),
        )
        print(f"[Pinecone] Index created ✓")
    else:
        print(f"[Pinecone] Index '{settings.PINECONE_INDEX_NAME}' already exists ✓")


def upsert_documents(documents: List[Document]) -> LangchainPinecone:
    """
    Embed documents using HuggingFace and upsert into Pinecone.
    Returns the LangChain Pinecone vectorstore object.
    """
    embedding_model = get_embedding_model()
    pc = get_pinecone_client()
    create_index_if_not_exists(pc)

    print(f"[Pinecone] Upserting {len(documents)} documents...")
    vectorstore = LangchainPinecone.from_documents(
        documents=documents,
        embedding=embedding_model,
        index_name=settings.PINECONE_INDEX_NAME,
    )
    print(f"[Pinecone] Upsert complete ✓")
    return vectorstore


def get_vectorstore() -> LangchainPinecone:
    """
    Connect to an existing Pinecone index and return the vectorstore.
    Use this after ingestion is already done.
    """
    embedding_model = get_embedding_model()
    vectorstore = LangchainPinecone.from_existing_index(
        index_name=settings.PINECONE_INDEX_NAME,
        embedding=embedding_model,
    )
    print(f"[Pinecone] Connected to existing index ✓")
    return vectorstore


def get_retriever(vectorstore: LangchainPinecone):
    """Return a LangChain retriever from the vectorstore."""
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.TOP_K_RESULTS},
    )
