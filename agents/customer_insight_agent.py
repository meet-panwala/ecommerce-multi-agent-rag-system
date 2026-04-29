import pandas as pd
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

from tools.csv_tool import (
    get_top_companies,
    get_avg_purchase_by_language,
    get_purchase_time_distribution,
    get_cc_provider_distribution,
    get_job_purchase_analysis,
)
from agents.retrieval_agent import RetrievalAgent
from utils.helpers import load_csv
from config.settings import settings

INSIGHT_PROMPT_TEMPLATE = """
You are an expert ecommerce business analyst.
Using the analytics data and retrieved customer records below, answer the business question.

Analytics Summary:
{analytics_summary}

Relevant Customer Records (from semantic search):
{rag_context}

Business Question: {question}

Provide a clear, concise, data-backed answer:
"""


class CustomerInsightAgent:
    def __init__(self):
        self.name            = "CustomerInsightAgent"
        self.retrieval_agent = RetrievalAgent()
        self._llm            = None

    def _get_llm(self):
        if self._llm is None:
            print(f"[{self.name}] Loading Groq LLM -> {settings.LLM_MODEL_NAME}")
            self._llm = ChatGroq(
                model=settings.LLM_MODEL_NAME,
                api_key=settings.GROQ_API_KEY,
                temperature=0.4,
                max_tokens=512,
            )
        return self._llm

    def get_full_analytics(self) -> dict:
        df = load_csv()
        return {
            "top_companies":            get_top_companies(df),
            "avg_price_by_language":    get_avg_purchase_by_language(df),
            "time_distribution":        get_purchase_time_distribution(df),
            "cc_provider_distribution": get_cc_provider_distribution(df),
            "job_purchase_analysis":    get_job_purchase_analysis(df),
        }

    def answer_question(self, question: str) -> dict:
        print(f"\n[{self.name}] Answering: {question}")
        analytics = self.get_full_analytics()

        analytics_text = (
            f"Top Companies:\n{analytics['top_companies'].to_string(index=False)}\n\n"
            f"Avg Price by Language:\n{analytics['avg_price_by_language'].to_string(index=False)}\n\n"
            f"AM vs PM Distribution: {analytics['time_distribution']}\n\n"
            f"CC Providers:\n{analytics['cc_provider_distribution'].to_string(index=False)}\n\n"
            f"Top Jobs by Spend:\n{analytics['job_purchase_analysis'].to_string(index=False)}"
        )

        rag_docs = self.retrieval_agent.raw_search(question)
        rag_text = "\n".join([doc.page_content for doc in rag_docs])

        prompt = PromptTemplate(
            template=INSIGHT_PROMPT_TEMPLATE,
            input_variables=["analytics_summary", "rag_context", "question"],
        )
        response = (prompt | self._get_llm()).invoke({
            "analytics_summary": analytics_text,
            "rag_context":       rag_text,
            "question":          question,
        })

        return {
            "question":  question,
            "answer":    response.content if hasattr(response, "content") else str(response),
            "analytics": analytics,
        }
