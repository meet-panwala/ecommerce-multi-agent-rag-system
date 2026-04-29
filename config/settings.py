"""
config/settings.py
──────────────────
Centralized configuration loader using python-dotenv.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # ── Pinecone ──────────────────────────────────────────────
    PINECONE_API_KEY: str        = os.getenv("PINECONE_API_KEY", "")
    PINECONE_ENVIRONMENT: str    = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
    PINECONE_INDEX_NAME: str     = os.getenv("PINECONE_INDEX_NAME", "ecommerce-rag-index")

    # ── Groq ──────────────────────────────────────────────────
    GROQ_API_KEY: str            = os.getenv("GROQ_API_KEY", "")
    LLM_MODEL_NAME: str          = os.getenv("LLM_MODEL_NAME", "llama3-8b-8192")

    # ── HuggingFace (embeddings only) ─────────────────────────
    HUGGINGFACE_API_TOKEN: str   = os.getenv("HUGGINGFACE_API_TOKEN", "")
    EMBEDDING_MODEL_NAME: str    = os.getenv("EMBEDDING_MODEL_NAME",
                                             "sentence-transformers/all-MiniLM-L6-v2")

    # ── Dataset ───────────────────────────────────────────────
    CSV_FILE_PATH: str           = os.getenv("CSV_FILE_PATH", "data/Ecommerce Purchases.csv")
    JSON_FILE_PATH: str          = os.getenv("JSON_FILE_PATH", "data/edata.json")
    # ── RAG ───────────────────────────────────────────────────
    CHUNK_SIZE: int              = int(os.getenv("CHUNK_SIZE", 300))
    CHUNK_OVERLAP: int           = int(os.getenv("CHUNK_OVERLAP", 50))
    TOP_K_RESULTS: int           = int(os.getenv("TOP_K_RESULTS", 5))

    # ── App ───────────────────────────────────────────────────
    APP_TITLE: str               = os.getenv("APP_TITLE", "Ecommerce Multi-Agent RAG")
    DEBUG: bool                  = os.getenv("DEBUG", "False").lower() == "true"
    VECTOR_DIMENSION: int        = 384

    def validate(self):
        missing = []
        if not self.PINECONE_API_KEY:
            missing.append("PINECONE_API_KEY")
        if not self.GROQ_API_KEY:
            missing.append("GROQ_API_KEY")
        if missing:
            raise EnvironmentError(
                f"Missing required environment variables: {', '.join(missing)}\n"
                f"Please fill in your .env file."
            )


settings = Settings()
