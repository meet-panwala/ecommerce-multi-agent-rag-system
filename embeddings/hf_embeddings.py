"""
embeddings/hf_embeddings.py
────────────────────────────
Wraps HuggingFace sentence-transformers as a LangChain-compatible
embedding model. Used by ingestion and retrieval agents.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from config.settings import settings


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Returns a LangChain HuggingFaceEmbeddings instance.
    Model: sentence-transformers/all-MiniLM-L6-v2
    Output dim: 384  |  Runs locally, no API call needed.
    """
    embeddings = HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},       # change to "cuda" if GPU available
        encode_kwargs={"normalize_embeddings": True},
    )
    print(f"[Embeddings] Loaded model: {settings.EMBEDDING_MODEL_NAME}")
    return embeddings
