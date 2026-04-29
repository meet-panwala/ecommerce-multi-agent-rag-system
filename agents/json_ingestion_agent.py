"""
agents/json_ingestion_agent.py
──────────────────────────────
JSON Ingestion Agent

Loads JSON → Converts to Documents → Embeds → Stores in Pinecone
"""

from utils.json_helper import load_json, json_to_documents
from tools.pinecone_tool import upsert_documents


class JSONIngestionAgent:
    """
    JSON Ingestion Agent — reads JSON and populates Pinecone vector store.
    """

    def __init__(self):
        self.name = "JSONIngestionAgent"

    def run(self) -> str:
        print(f"\n{'='*50}")
        print(f"  [{self.name}] Starting JSON data ingestion")
        print(f"{'='*50}\n")

        # Step 1: Load JSON
        data = load_json()

        print(f"Loaded {len(data)} records from JSON")

        # Step 2: Convert → Documents
        documents = json_to_documents(data)

        print(f"Converted to {len(documents)} documents")

        # Step 3: Embed + Upsert into Pinecone
        vectorstore = upsert_documents(documents)

        summary = (
            f"[{self.name}] ✓ JSON ingestion complete!\n"
            f"  Total records ingested : {len(documents)}\n"
            f"  Embedding model        : sentence-transformers/all-MiniLM-L6-v2\n"
            f"  Vector DB              : Pinecone\n"
        )

        print(summary)
        return summary