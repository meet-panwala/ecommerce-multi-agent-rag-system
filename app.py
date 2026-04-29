"""
app.py
───────
Streamlit UI — Multi-Agent RAG Dashboard for Ecommerce Purchases

Features:
  🔍  Natural Language Q&A  (RetrievalAgent)
  🚨  Fraud Detection Report (FraudDetectionAgent)
  📊  Customer Insights      (CustomerInsightAgent)
  🤖  Orchestrator auto-routes all queries

Usage:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd

from config.settings import settings
#from agents.orchestrator_agent import OrchestratorAgent
from agents.orchestrator_agent_new import OrchestratorAgent

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title=settings.APP_TITLE,
    page_icon="🛒",
    layout="wide",
)

# ── Header ────────────────────────────────────────────────────
st.title("🛒 Ecommerce Multi-Agent RAG System")
st.caption("Powered by LangChain · Pinecone · llama")
st.divider()


# ── Init Orchestrator (cached) ────────────────────────────────
@st.cache_resource
def load_orchestrator():
    settings.validate()
    return OrchestratorAgent()


orchestrator = load_orchestrator()

#
# # ── Sidebar ───────────────────────────────────────────────────
# with st.sidebar:
#     st.header("🤖 Agent System")
#     st.markdown("""
#     **Agents available:**
#     | Agent | Trigger Keywords |
#     |---|---|
#     | 🔍 Retrieval | Any Q&A |
#     | 🚨 Fraud | fraud, suspicious, expired |
#     | 📊 Insights | trend, top, average, compare |
#     | 🧠 Orchestrator | routes all queries |
#     """)
#     st.divider()
#     st.info("Run `python ingest.py` first before querying.")


# ── Tabs ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["💬 Ask Anything", "🚨 Fraud Detection", "📊 Analytics Dashboard"])


# ─── Tab 1: Natural Language Q&A ──────────────────────────────
with tab1:
    st.subheader("💬 Ask Anything About Your Ecommerce Data")
    st.markdown("The Orchestrator automatically routes your query to the best agent.")

    query = st.text_input(
        "Your Question",
        placeholder="e.g. Which language group spends the most on average?",
    )

    if st.button("🔍 Ask", key="ask_btn") and query:
        with st.spinner("Agents working..."):
            response = orchestrator.run(query)

        st.success(f"**Agent Used:** {response['agent_used']}")
        result = response["result"]

        if response["agent_used"] == "CSVFilterAgent":
            st.metric("✅ Total Records Found", result["total_found"])
            st.markdown(f"**Filter applied:** `{result['method']}`")
            st.markdown(f"_{result['summary']}_")
            if result["total_found"] > 50:
                st.warning("Showing first 50 records only.")
            st.dataframe(result["records"], use_container_width=True)

        elif response["agent_used"] == "RetrievalAgent":
            st.markdown("### Answer")
            st.write(result.get("answer", "No answer generated."))

            with st.expander("📄 Source Records Retrieved"):
                for i, doc in enumerate(result.get("source_records", []), 1):
                    st.markdown(f"**Record {i}:** {doc.page_content}")

        elif response["agent_used"] == "CustomerInsightAgent":
            st.markdown("### Insight")
            st.write(result.get("answer", ""))

        elif response["agent_used"] == "FraudDetectionAgent":
            st.markdown("### Fraud Report")
            st.write(result.get("llm_report", ""))
            st.dataframe(result.get("suspicious_records", pd.DataFrame()))


# ─── Tab 2: Fraud Detection ────────────────────────────────────
# ─── Tab 2: Fraud Detection ────────────────────────────────────
with tab2:
    st.subheader("🚨 Fraud Detection Agent")
    st.markdown("Combines **rule-based signals** + **semantic search** to flag risky transactions.")

    st.divider()

    # ── Settings row ──────────────────────────────────────────
    st.markdown("#### ⚙️ Detection Settings")
    col1, col2, col3 = st.columns(3)

    price_threshold = col1.number_input(
        "💰 Price Threshold ($)",
        min_value=100,
        max_value=10000,
        value=1500,
        step=100,
        help="Purchases above this amount will be flagged as high value"
    )

    st.divider()

    # ── Run button ────────────────────────────────────────────
    if st.button("🚨 Run Fraud Detection", key="fraud_btn", type="primary"):
        from agents.fraud_detection_agent import FraudDetectionAgent

        with st.spinner("🔍 Scanning transactions for suspicious activity..."):
            agent  = FraudDetectionAgent(price_threshold=price_threshold)
            result = agent.run()

        # ── Metrics row ───────────────────────────────────────
        st.markdown("#### 📊 Detection Summary")
        m1, m2, m3, m4 = st.columns(4)

        suspicious_df = result["suspicious_records"]

        m1.metric(
            label="🚨 Total Flagged",
            value=result["suspicious_count"]
        )
        m2.metric(
            label="💳 Expired Cards",
            value=len(suspicious_df[suspicious_df["flag_reason"] == "Expired Credit Card"])
        )
        m3.metric(
            label="💰 High Value",
            value=len(suspicious_df[suspicious_df["flag_reason"] == "High Value Transaction"])
        )
        m4.metric(
            label="📈 Flag Rate",
            value=f"{(result['suspicious_count'] / 10000 * 100):.1f}%"
        )

        st.divider()

        # ── LLM Report ────────────────────────────────────────
        st.markdown("#### 📋 AI Fraud Analysis Report")
        st.info(result["llm_report"])

        st.divider()

        # ── Flagged Transactions Table ────────────────────────
        st.markdown("#### 🔴 Flagged Transactions")

        # Filter by flag type
        filter_col1, filter_col2 = st.columns([2, 3])
        flag_filter = filter_col1.selectbox(
            "Filter by reason",
            options=["All", "High Value Transaction", "Expired Credit Card"]
        )

        if flag_filter != "All":
            display_df = suspicious_df[suspicious_df["flag_reason"] == flag_filter]
        else:
            display_df = suspicious_df

        st.markdown(f"Showing **{len(display_df)}** flagged records:")
        st.dataframe(
            display_df,
            use_container_width=True,
            column_config={
                "Purchase Price": st.column_config.NumberColumn(
                    "Purchase Price",
                    format="$%.2f"
                ),
                "flag_reason": st.column_config.TextColumn(
                    "Flag Reason",
                    width="medium"
                )
            }
        )

        # ── Download button ───────────────────────────────────
        csv_export = display_df.to_csv(index=False)
        st.download_button(
            label="⬇️ Download Flagged Records as CSV",
            data=csv_export,
            file_name="flagged_transactions.csv",
            mime="text/csv"
        )

# ─── Tab 3: Analytics Dashboard ────────────────────────────────
with tab3:
    st.subheader("📊 Customer Insights Dashboard")

    if st.button("📈 Load Analytics", key="analytics_btn"):
        with st.spinner("Computing analytics..."):
            analytics = orchestrator.get_all_analytics()

        # Row 1
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**🏢 Top Companies by Purchases**")
            st.bar_chart(
                analytics["top_companies"].set_index("company"),
                use_container_width=True,
            )

        with col2:
            st.markdown("**🌐 Avg Purchase Price by Language**")
            st.bar_chart(
                analytics["avg_price_by_language"].set_index("Language"),
                use_container_width=True,
            )

        # Row 2
        col3, col4 = st.columns(2)

        with col3:
            st.markdown("**⏰ AM vs PM Purchase Distribution**")
            time_data = pd.DataFrame(
                analytics["time_distribution"].items(),
                columns=["Time", "Count"],
            ).set_index("Time")
            st.bar_chart(time_data)

        with col4:
            st.markdown("**💳 Credit Card Provider Distribution**")
            st.dataframe(
                analytics["cc_provider_distribution"],
                use_container_width=True,
            )

        # Row 3
        st.markdown("**👔 Top Jobs by Average Spend**")
        st.dataframe(
            analytics["job_purchase_analysis"],
            use_container_width=True,
        )
