"""
ingest.py
──────────
One-time script to ingest the CSV dataset into Pinecone.
Run this BEFORE starting the main app.

Usage:
    python ingest.py
"""

from config.settings import settings
from agents.ingestion_agent import IngestionAgent

if __name__ == "__main__":
    # Validate environment variables first
    settings.validate()

    agent = IngestionAgent()
    agent.run()

    print("\n✅ Done! You can now run:  streamlit run app.py")
