"""
utils/helpers.py
─────────────────
Shared helper utilities used across agents.
"""

import pandas as pd
from typing import List
from langchain.schema import Document
from config.settings import settings


def load_csv() -> pd.DataFrame:
    """Load the ecommerce purchases CSV into a DataFrame."""
    df = pd.read_csv(settings.CSV_FILE_PATH)
    print(f"[Helpers] Loaded CSV → {len(df)} rows, {len(df.columns)} columns")
    return df


def dataframe_to_documents(df: pd.DataFrame) -> List[Document]:
    """
    Convert each CSV row into a LangChain Document.

    Each document's page_content is a human-readable text summary
    of one purchase record. Metadata stores structured fields for
    precise filtering inside agents.
    """
    documents = []

    for _, row in df.iterrows():
        content = (
            f"Customer purchased from {row.get('Company', 'Unknown Company')}. "
            f"Purchase Price: ${row.get('Purchase Price', 'N/A')}. "
            f"Payment via {row.get('CC Provider', 'Unknown')} card "
            f"(expires {row.get('CC Exp Date', 'N/A')}). "
            f"Browser: {row.get('Browser Info', 'N/A')}. "
            f"Language: {row.get('Language', 'N/A')}. "
            f"Job: {row.get('Job', 'N/A')}. "
            f"Time of purchase: {row.get('AM or PM', 'N/A')}. "
            f"IP Address: {row.get('IP Address', 'N/A')}. "
            f"Location Lot: {row.get('Lot', 'N/A')}."
        )

        metadata = {
            "company":        str(row.get("Company", "")),
            "purchase_price": str(row.get("Purchase Price", "")),
            "cc_provider":    str(row.get("CC Provider", "")),
            "cc_exp_date":    str(row.get("CC Exp Date", "")),
            "language":       str(row.get("Language", "")),
            "job":            str(row.get("Job", "")),
            "am_or_pm":       str(row.get("AM or PM", "")),
            "ip_address":     str(row.get("IP Address", "")),
            "browser":        str(row.get("Browser Info", ""))[:80],  # truncate long strings
        }

        documents.append(Document(page_content=content, metadata=metadata))

    print(f"[Helpers] Converted {len(documents)} rows → LangChain Documents")
    return documents


def format_retrieved_docs(docs: List[Document]) -> str:
    """Pretty-print retrieved documents as context for the LLM."""
    formatted = []
    for i, doc in enumerate(docs, 1):
        formatted.append(f"[Record {i}]\n{doc.page_content}\n")
    return "\n".join(formatted)
