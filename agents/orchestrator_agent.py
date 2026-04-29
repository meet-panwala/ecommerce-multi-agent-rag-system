"""
agents/orchestrator_agent.py
──────────────────────────────
AGENT 5 — Orchestrator Agent  (Master Controller)

Responsibility:
  - Acts as the brain of the multi-agent system
  - Routes incoming queries to the correct specialized agent
  - Combines responses when multiple agents are needed
  - Provides a single unified interface for the Streamlit UI

Routing Logic:
  ┌──────────────────────────────────────────────────────┐
  │  Query contains "fraud" / "suspicious" / "expired"   │──► FraudDetectionAgent
  │  Query contains "insight" / "trend" / "top" / "avg"  │──► CustomerInsightAgent
  │  All other queries                                    │──► RetrievalAgent (RAG Q&A)
  └──────────────────────────────────────────────────────┘
"""

from agents.retrieval_agent       import RetrievalAgent
from agents.fraud_detection_agent import FraudDetectionAgent
from agents.customer_insight_agent import CustomerInsightAgent


# Keyword routing maps
FRAUD_KEYWORDS   = ["fraud", "suspicious", "expired", "risk", "flag", "chargeback", "anomaly"]
INSIGHT_KEYWORDS = ["insight", "trend", "top", "average", "avg", "distribution",
                    "spending", "popular", "most", "least", "compare", "analysis"]


class OrchestratorAgent:
    """
    Master Orchestrator — routes queries to specialized agents.
    This is the single entry point for the entire system.
    """

    def __init__(self):
        self.name              = "OrchestratorAgent"
        self.retrieval_agent   = RetrievalAgent()
        self.fraud_agent       = FraudDetectionAgent()
        self.insight_agent     = CustomerInsightAgent()

        print(f"[{self.name}] All agents initialized ✓")

    def _route(self, query: str) -> str:
        """Determine which agent should handle the query."""
        q = query.lower()

        if any(kw in q for kw in FRAUD_KEYWORDS):
            return "fraud"
        elif any(kw in q for kw in INSIGHT_KEYWORDS):
            return "insight"
        else:
            return "retrieval"

    def run(self, query: str) -> dict:
        """
        Main entry point for any user query.

        Args:
            query: Natural language question or command

        Returns:
            {
                "agent_used": str,
                "query": str,
                "result": dict  (agent-specific output)
            }
        """
        route = self._route(query)
        print(f"\n[{self.name}] Routing '{query[:60]}...' → {route} agent")

        if route == "fraud":
            result = self.fraud_agent.run()
            return {"agent_used": "FraudDetectionAgent", "query": query, "result": result}

        elif route == "insight":
            result = self.insight_agent.answer_question(query)
            return {"agent_used": "CustomerInsightAgent", "query": query, "result": result}

        else:
            result = self.retrieval_agent.query(query)
            return {"agent_used": "RetrievalAgent", "query": query, "result": result}

    def get_all_analytics(self) -> dict:
        """Shortcut to get full analytics dashboard data."""
        return self.insight_agent.get_full_analytics()
