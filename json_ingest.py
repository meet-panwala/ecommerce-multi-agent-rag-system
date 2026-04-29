
from config.settings import settings
from agents.json_ingestion_agent import JSONIngestionAgent

if __name__ == "__main__":
    settings.validate()

    agent = JSONIngestionAgent()
    agent.run()

    print("\n✅ JSON ingestion done! Now run: streamlit run app.py")