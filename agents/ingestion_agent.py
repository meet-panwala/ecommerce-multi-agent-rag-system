
from utils.helpers import load_csv, dataframe_to_documents
from tools.pinecone_tool import upsert_documents


class IngestionAgent:
    """
    Ingestion Agent — reads CSV and populates Pinecone vector store.
    """

    def __init__(self):
        self.name = "IngestionAgent"

    def run(self) -> str:
        print(f"\n{'='*50}")
        print(f"  [{self.name}] Starting data ingestion pipeline")
        print(f"{'='*50}\n")

        df = load_csv()

        documents = dataframe_to_documents(df)

        vectorstore = upsert_documents(documents)

        summary = (
            f"[{self.name}] ✓ Ingestion complete!\n"
            f"  Total records ingested : {len(documents)}\n"
            f"  Embedding model        : sentence-transformers/all-MiniLM-L6-v2\n"
            f"  Vector DB              : Pinecone\n"
        )
        print(summary)
        return summary
