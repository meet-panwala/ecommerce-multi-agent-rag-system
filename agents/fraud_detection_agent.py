
import pandas as pd
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

from tools.csv_tool import detect_suspicious_transactions
from agents.retrieval_agent import RetrievalAgent
from utils.helpers import load_csv
from config.settings import settings

FRAUD_PROMPT_TEMPLATE = """
You are a financial fraud analyst reviewing ecommerce transaction records.
Based on the following suspicious records and context, write a brief fraud analysis report.

Suspicious Records:
{suspicious_records}

Retrieved Context (similar past patterns):
{rag_context}

Provide:
1. Summary of suspicious patterns found
2. Top risk indicators
3. Recommended actions

Report:
"""


class FraudDetectionAgent:
    def __init__(self, price_threshold: float = 1500.0):
        self.name            = "FraudDetectionAgent"
        self.price_threshold = price_threshold
        self.retrieval_agent = RetrievalAgent()
        self._llm            = None

    def _get_llm(self):
        if self._llm is None:
            print(f"[{self.name}] Loading Groq LLM -> {settings.LLM_MODEL_NAME}")
            self._llm = ChatGroq(
                model=settings.LLM_MODEL_NAME,
                api_key=settings.GROQ_API_KEY,
                temperature=0.2,
                max_tokens=600,
            )
        return self._llm

    def run(self) -> dict:
        print(f"\n[{self.name}] Running fraud detection...")
        df            = load_csv()
        suspicious_df = detect_suspicious_transactions(df, self.price_threshold)
        print(f"[{self.name}] Rule-based: {len(suspicious_df)} suspicious records found")

        rag_result  = self.retrieval_agent.raw_search(
            "high value transactions expired credit card suspicious activity"
        )
        rag_context = "\n".join([doc.page_content for doc in rag_result])

        suspicious_text = suspicious_df.head(10).to_string(index=False)
        prompt = PromptTemplate(
            template=FRAUD_PROMPT_TEMPLATE,
            input_variables=["suspicious_records", "rag_context"],
        )
        chain  = prompt | self._get_llm()
        report = chain.invoke({
            "suspicious_records": suspicious_text,
            "rag_context":        rag_context,
        })
        print(f"[{self.name}] Fraud report generated ✓")

        return {
            "suspicious_count":   len(suspicious_df),
            "suspicious_records": suspicious_df,
            "llm_report":         report.content if hasattr(report, "content") else str(report),
        }
