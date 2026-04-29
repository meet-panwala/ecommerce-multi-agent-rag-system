"""
tools/csv_tool.py
──────────────────
Direct CSV analytics tools used by the Customer Insight Agent
and Fraud Detection Agent when they need aggregated stats
(rather than semantic search).
"""

import pandas as pd
from config.settings import settings


def get_top_companies(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    """Return top N companies by number of purchases."""
    return (
        df["Company"]
        .value_counts()
        .head(top_n)
        .reset_index()
        .rename(columns={"Company": "company", "count": "purchases"})
    )


def get_avg_purchase_by_language(df: pd.DataFrame) -> pd.DataFrame:
    """Average purchase price grouped by language."""
    return (
        df.groupby("Language")["Purchase Price"]
        .mean()
        .round(2)
        .reset_index()
        .sort_values("Purchase Price", ascending=False)
    )


def get_purchase_time_distribution(df: pd.DataFrame) -> dict:
    """Count purchases by AM vs PM."""
    counts = df["AM or PM"].value_counts().to_dict()
    return counts


def get_cc_provider_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Distribution of credit card providers."""
    return (
        df["CC Provider"]
        .value_counts()
        .reset_index()
        .rename(columns={"CC Provider": "provider", "count": "count"})
    )


def detect_suspicious_transactions(df: pd.DataFrame, threshold: float = 1500.0) -> pd.DataFrame:
    """
    Basic rule-based fraud signals:
    - Purchase price above threshold
    - Expired CC (year < 2024)
    """
    df = df.copy()
    df["cc_year"] = pd.to_numeric(
        df["CC Exp Date"].str.split("/").str[-1], errors="coerce"
    )
    suspicious = df[
        (df["Purchase Price"] > threshold) |
        (df["cc_year"] < 24)
    ].copy()

    suspicious["flag_reason"] = suspicious.apply(
        lambda row: (
            "High Value Transaction" if row["Purchase Price"] > threshold
            else "Expired Credit Card"
        ),
        axis=1,
    )
    return suspicious[["Email", "Company", "Purchase Price",
                        "CC Provider", "CC Exp Date", "IP Address", "flag_reason"]]


def get_job_purchase_analysis(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Average purchase price by job title."""
    return (
        df.groupby("Job")["Purchase Price"]
        .agg(["mean", "count"])
        .round(2)
        .reset_index()
        .rename(columns={"mean": "avg_price", "count": "total_purchases"})
        .sort_values("avg_price", ascending=False)
        .head(top_n)
    )


def find_by_cc_provider(df: pd.DataFrame, provider: str) -> pd.DataFrame:
    """Find all records by credit card provider."""
    return df[df["CC Provider"].str.lower() == provider.lower()]


def find_by_language(df: pd.DataFrame, language: str) -> pd.DataFrame:
    """Find all records by language."""
    return df[df["Language"].str.lower() == language.lower()]


def find_by_company(df: pd.DataFrame, company: str) -> pd.DataFrame:
    """Find all records by company name."""
    return df[df["Company"].str.lower().str.contains(company.lower())]


def find_by_price_range(df: pd.DataFrame, min_price: float, max_price: float) -> pd.DataFrame:
    """Find all records within a price range."""
    return df[
        (df["Purchase Price"] >= min_price) &
        (df["Purchase Price"] <= max_price)
    ]


def find_by_job(df: pd.DataFrame, job: str) -> pd.DataFrame:
    """Find all records by job title."""
    return df[df["Job"].str.lower().str.contains(job.lower())]