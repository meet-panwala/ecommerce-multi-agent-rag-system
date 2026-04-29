# 🛒 Ecommerce Multi-Agent RAG System
> B.Tech Final Year Project | LangChain · HuggingFace · Pinecone · Mistral-7B · Streamlit

---

## 🏗️ Project Architecture

```
ecommerce-multi-agent-rag/
│
├── data/
│   └── Ecommerce Purchases.csv       ← Your dataset goes here
│
├── agents/
│   ├── ingestion_agent.py            ← Agent 1: Load CSV → Pinecone
│   ├── retrieval_agent.py            ← Agent 2: Semantic Q&A via RAG
│   ├── fraud_detection_agent.py      ← Agent 3: Rule + LLM fraud analysis
│   ├── customer_insight_agent.py     ← Agent 4: Business analytics + insights
│   └── orchestrator_agent.py         ← Agent 5: Master router (brain)
│
├── tools/
│   ├── pinecone_tool.py              ← Pinecone index + retriever management
│   └── csv_tool.py                   ← Pandas-based analytics tools
│
├── embeddings/
│   └── hf_embeddings.py              ← HuggingFace MiniLM-L6-v2 embeddings
│
├── config/
│   └── settings.py                   ← Centralized .env config loader
│
├── utils/
│   └── helpers.py                    ← CSV loader, doc converter, formatters
│
├── app.py                            ← Streamlit UI dashboard
├── ingest.py                         ← One-time data ingestion script
├── requirements.txt
└── .env                              ← API keys (never commit this!)
```

---

## 🤖 Agent Overview

| # | Agent | Role | Tech |
|---|-------|------|------|
| 1 | **IngestionAgent** | Load CSV → embed → upsert Pinecone | LangChain + HuggingFace |
| 2 | **RetrievalAgent** | Semantic search + LLM Q&A | Pinecone + Mistral-7B |
| 3 | **FraudDetectionAgent** | Flag suspicious transactions | Rule-based + RAG + LLM |
| 4 | **CustomerInsightAgent** | Business analytics + trends | Pandas + RAG + LLM |
| 5 | **OrchestratorAgent** | Routes queries to right agent | Keyword routing logic |

---

## ⚙️ Setup Instructions

### 1. Clone & Install
```bash
git clone <your-repo-url>
cd ecommerce-multi-agent-rag
pip install -r requirements.txt
```

### 2. Configure Environment
Fill in your `.env` file:
```
PINECONE_API_KEY=your_key_here
HUGGINGFACE_API_TOKEN=your_token_here
```

> Get Pinecone API key → https://app.pinecone.io  
> Get HuggingFace token → https://huggingface.co/settings/tokens

### 3. Add Your Dataset
Place your CSV file at:
```
data/Ecommerce Purchases.csv
```

### 4. Run Data Ingestion (ONE TIME ONLY)
```bash
python ingest.py
```
This embeds all records and uploads to Pinecone. Takes 2–5 min depending on dataset size.

### 5. Launch the App
```bash
streamlit run app.py
```

---

## 💬 Example Queries

| Query | Agent Triggered |
|-------|----------------|
| "Which language group spends the most?" | CustomerInsightAgent |
| "Show me fraud and suspicious transactions" | FraudDetectionAgent |
| "Find customers who used Visa card" | RetrievalAgent |
| "Top 5 companies by purchases" | CustomerInsightAgent |
| "What browser do most customers use?" | RetrievalAgent |
| "Are there any expired credit card purchases?" | FraudDetectionAgent |

---

## 🧠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Framework | LangChain 0.2.x |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (384-dim) |
| Vector DB | Pinecone (Serverless) |
| LLM | Mistral-7B-Instruct (HuggingFace Hub) |
| Dashboard | Streamlit |
| Data | Pandas |

---

## 📌 Notes for DataSpell / VS Code

- Open the **root folder** `ecommerce-multi-agent-rag/` as your project root
- Set Python interpreter to your virtual environment
- Run `ingest.py` once via terminal before launching the app
- All modules use relative imports — always run from project root

---

## 🎓 B.Tech Project Credits
Built as a Final Year Project demonstrating:
- Multi-Agent AI System Design
- Retrieval-Augmented Generation (RAG)
- Vector Database Integration
- LLM-powered Business Intelligence
