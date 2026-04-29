from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from tools.pinecone_tool import get_vectorstore, get_retriever
from config.settings import settings

RETRIEVAL_PROMPT_TEMPLATE = """
You are an intelligent ecommerce data analyst.
Use the following purchase records retrieved from the database to answer the question.
If you don't know the answer from the context, say "I don't have enough data for that."

Context:
{context}

Question: {question}

Answer:
"""


class RetrievalAgent:
    def __init__(self):
        self.name         = "RetrievalAgent"
        self._vectorstore = None
        self._retriever   = None
        self._chain       = None

    def _setup(self):
        if self._chain is None:
            print(f"[{self.name}] Initializing retrieval chain...")
            self._vectorstore = get_vectorstore()
            self._retriever   = get_retriever(self._vectorstore)

            print(f"[{self.name}] Loading Groq LLM -> {settings.LLM_MODEL_NAME}")
            llm = ChatGroq(
                model=settings.LLM_MODEL_NAME,
                api_key=settings.GROQ_API_KEY,
                temperature=0.3,
                max_tokens=512,
            )

            prompt = PromptTemplate(
                template=RETRIEVAL_PROMPT_TEMPLATE,
                input_variables=["context", "question"],
            )

            self._chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=self._retriever,
                chain_type_kwargs={"prompt": prompt},
                return_source_documents=True,
            )
            print(f"[{self.name}] Chain ready ✓")

    def query(self, question: str) -> dict:
        self._setup()
        print(f"\n[{self.name}] Query: {question}")
        result = self._chain.invoke({"query": question})
        return {
            "question":       question,
            "answer":         result.get("result", "No answer generated."),
            "source_records": result.get("source_documents", []),
        }

    def raw_search(self, query: str):
        self._setup()
        return self._retriever.get_relevant_documents(query)
