
import pandas as pd
from agents.retrieval_agent        import RetrievalAgent
from agents.fraud_detection_agent  import FraudDetectionAgent
from agents.customer_insight_agent import CustomerInsightAgent
from tools.csv_tool import (
    find_by_cc_provider,
    find_by_language,
    find_by_company,
    find_by_price_range,
    find_by_job,
)
from utils.helpers import load_csv


FRAUD_KEYWORDS   = ["fraud", "suspicious", "expired", "risk",
                    "flag", "chargeback", "anomaly"]

INSIGHT_KEYWORDS = ["insight", "trend", "top", "average", "avg",
                    "distribution", "spending", "popular",
                    "most", "least", "compare", "analysis"]

FILTER_KEYWORDS  = ["find", "show", "get", "list", "fetch",
                    "search", "give me", "who used", "which customer",
                    "all customers", "users who"]


class OrchestratorAgent:
    def __init__(self):
        self.name              = "OrchestratorAgent"
        self.retrieval_agent   = RetrievalAgent()
        self.fraud_agent       = FraudDetectionAgent()
        self.insight_agent     = CustomerInsightAgent()
        print(f"[{self.name}] All agents initialized ✓")

    def _route(self, query: str) -> str:
        q = query.lower()
        if any(kw in q for kw in FRAUD_KEYWORDS):
            return "fraud"
        elif any(kw in q for kw in FILTER_KEYWORDS):
            return "filter"
        elif any(kw in q for kw in INSIGHT_KEYWORDS):
            return "insight"
        else:
            return "retrieval"

    def _handle_filter(self, query: str) -> dict:
        """
        Directly filter ALL 10,000 records from CSV
        based on keywords detected in the query.
        Returns matching records — never misses any.
        """
        q   = query.lower()
        df  = load_csv()
        result_df = pd.DataFrame()
        method    = ""

        for provider in ["visa", "mastercard", "amex",
                         "american express", "discover", "diners club"]:
            if provider in q:
                result_df = find_by_cc_provider(df, provider)
                method = f"CC Provider = {provider.title()}"
                break

        if result_df.empty:
            for lang in ["en", "de", "fr", "es", "zh", "ja",
                         "english", "german", "french", "spanish"]:
                if lang in q:
                    result_df = find_by_language(df, lang)
                    method = f"Language = {lang}"
                    break

        if result_df.empty:
            import re
            numbers = re.findall(r'\d+', query)
            if len(numbers) >= 2:
                result_df = find_by_price_range(
                    df, float(numbers[0]), float(numbers[1])
                )
                method = f"Price between ${numbers[0]} and ${numbers[1]}"
            elif len(numbers) == 1 and any(
                kw in q for kw in ["above", "over", "more than", "greater"]
            ):
                result_df = df[df["Purchase Price"] > float(numbers[0])]
                method = f"Price above ${numbers[0]}"
            elif len(numbers) == 1 and any(
                kw in q for kw in ["below", "under", "less than"]
            ):
                result_df = df[df["Purchase Price"] < float(numbers[0])]
                method = f"Price below ${numbers[0]}"

        if result_df.empty:
            for job in ["engineer", "doctor", "teacher", "manager",
                        "developer", "designer", "lawyer", "nurse"]:
                if job in q:
                    result_df = find_by_job(df, job)
                    method = f"Job contains '{job}'"
                    break

        # ── Company ───────────────────────────────────────────
        if result_df.empty:
            words = [w for w in query.split() if len(w) > 3]
            for word in words:
                matches = find_by_company(df, word)
                if not matches.empty:
                    result_df = matches
                    method = f"Company contains '{word}'"
                    break

        if result_df.empty:
            print(f"[{self.name}] No CSV filter matched → falling back to RAG")
            return None

        total = len(result_df)
        print(f"[{self.name}] CSV filter '{method}' → {total} records found")

        return {
            "method":       method,
            "total_found":  total,
            "records":      result_df.head(50),   # show max 50 rows
            "summary":      f"Found {total} records where {method}.",
        }

    def run(self, query: str) -> dict:
        route = self._route(query)
        print(f"\n[{self.name}] '{query[:60]}' → {route}")

        if route == "fraud":
            result = self.fraud_agent.run()
            return {"agent_used": "FraudDetectionAgent",
                    "query": query, "result": result}

        elif route == "filter":
            filter_result = self._handle_filter(query)
            if filter_result:
                return {"agent_used": "CSVFilterAgent",
                        "query": query, "result": filter_result}
            # fallback to retrieval if filter found nothing
            result = self.retrieval_agent.query(query)
            return {"agent_used": "RetrievalAgent",
                    "query": query, "result": result}

        elif route == "insight":
            result = self.insight_agent.answer_question(query)
            return {"agent_used": "CustomerInsightAgent",
                    "query": query, "result": result}

        else:
            result = self.retrieval_agent.query(query)
            return {"agent_used": "RetrievalAgent",
                    "query": query, "result": result}

    def get_all_analytics(self) -> dict:
        return self.insight_agent.get_full_analytics()