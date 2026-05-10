import streamlit as st
import pandas as pd
import plotly.express as px
from processor import DataProcessor
from ai_engine import AIEngine
import traceback

# --- Page Configuration ---
st.set_page_config(
    page_title="InsightAI | Smart Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Premium Look ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: radial-gradient(circle at top left, #0e1117, #161b22);
    }
    
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3em;
        background-color: #262730;
        color: white;
        border: 1px solid #3b82f6;
        transition: all 0.3s ease;
        font-weight: 600;
    }
    
    .stButton>button:hover {
        border-color: #60a5fa;
        color: #60a5fa;
        box-shadow: 0 0 15px rgba(59, 130, 246, 0.4);
        transform: translateY(-2px);
    }
    
    .insight-card {
        background: linear-gradient(145deg, #1f2937, #111827);
        padding: 24px;
        border-radius: 12px;
        border-left: 6px solid #3b82f6;
        margin-bottom: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    
    .header-text {
        background: linear-gradient(to right, #60a5fa, #a855f7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 3rem;
        margin-bottom: 0;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }

    .stTabs [aria-selected="true"] {
        background-color: #1f2937;
        border-bottom: 2px solid #3b82f6;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.markdown("<h1 style='color: #60a5fa;'>🚀 InsightAI</h1>", unsafe_allow_html=True)
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    
    st.markdown("### 💡 No Data?")
    if st.button("Load Sample Dataset (Iris)"):
        # Create a sample iris dataframe
        from sklearn.datasets import load_iris
        iris = load_iris()
        df_sample = pd.DataFrame(data=iris.data, columns=iris.feature_names)
        df_sample['target'] = iris.target
        df_sample['species'] = df_sample['target'].apply(lambda x: iris.target_names[x])
        st.session_state.sample_df = df_sample
        st.success("Sample data loaded!")
    
    st.markdown("### ⚙️ Configuration")
    provider = st.selectbox("LLM Provider", ["Gemini", "OpenAI"], index=0)
    
    if st.button("🗑 Clear Chat History"):
        st.session_state.chat_history = []
        st.success("History cleared!")
        st.rerun()
    
    st.markdown("---")
    st.caption("Powered by Google Gemini & OpenAI")

# --- Initialize AI Engine ---
if 'ai' not in st.session_state:
    try:
        st.session_state.ai = AIEngine()
    except Exception as e:
        st.error(f"AI Engine initialization failed: {e}")

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# --- Main App Logic ---
st.markdown("<p class='header-text'>Smart Data Analyst</p>", unsafe_allow_html=True)
st.markdown("<p style='font-size: 1.2rem; color: #9ca3af;'>Transform your data into insights with AI-driven analysis.</p>", unsafe_allow_html=True)

if uploaded_file or 'sample_df' in st.session_state:
    # Use cache to avoid reloading data on every rerun
    @st.cache_data
    def load_df(file):
        if file:
            return DataProcessor.load_data(file)
        return st.session_state.sample_df
    
    df = load_df(uploaded_file)
    
    if df is not None:
        # --- Data Tabs ---
        tab1, tab2, tab3 = st.tabs(["🔍 Explorer", "🛠 Cleaner", "🤖 AI Analyst"])
        
        with tab1:
            st.subheader("📊 Dataset Overview")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Rows", df.shape[0])
            m2.metric("Columns", df.shape[1])
            m3.metric("Missing Cells", df.isna().sum().sum())
            m4.metric("Memory Usage", f"{df.memory_usage().sum() / 1024:.1f} KB")
            
            st.dataframe(df.head(20), use_container_width=True)
            
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("### Data Types")
                st.write(df.dtypes)
            with col_b:
                st.markdown("### Quick Statistics")
                st.write(df.describe())

        with tab2:
            st.subheader("🧹 Data Preprocessing")
            st.info("AI-powered automated cleaning handles missing values and optimizes your dataset.")
            
            if st.button("✨ Run Intelligent Clean"):
                with st.spinner("Processing data..."):
                    df = DataProcessor.auto_preprocess(df)
                    st.success("Data cleaned successfully!")
                    st.dataframe(df.head(10), use_container_width=True)
                    
                    # Download feature
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Cleaned Data",
                        data=csv,
                        file_name='cleaned_data.csv',
                        mime='text/csv',
                    )

        with tab3:
            st.subheader("💬 AI Chat Interface")
            
            # Display chat history if needed (optional)
            
            query = st.text_input("Ask a question about your data...", placeholder="e.g., 'Compare sales by region' or 'Find correlations between age and price'")
            
            if query:
                with st.chat_message("user"):
                    st.write(query)
                
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing data and generating response..."):
                        try:
                            df_info = DataProcessor.get_df_info(df)
                            code = st.session_state.ai.get_query_code(df_info, query)
                            
                            # Execute code
                            local_vars = {'df': df, 'px': px, 'pd': pd}
                            exec(code, globals(), local_vars)
                            
                            if 'answer' in local_vars:
                                st.markdown(f"{local_vars['answer']}")
                            
                            if 'fig' in local_vars:
                                st.plotly_chart(local_vars['fig'], use_container_width=True, theme="streamlit")
                                
                            st.session_state.chat_history.append({"query": query, "code": code})
                            
                        except Exception as e:
                            st.error(f"Analysis failed: {e}")
                            with st.expander("Show Technical Details"):
                                st.code(traceback.format_exc())
            
            st.markdown("---")
            st.subheader("🪄 Strategic Insights")
            if st.button("📊 Generate Executive Summary"):
                with st.spinner("Synthesizing insights..."):
                    summary = DataProcessor.get_df_info(df)
                    insights = st.session_state.ai.get_insights(summary)
                    st.markdown(f"<div class='insight-card'>{insights}</div>", unsafe_allow_html=True)

else:
    # Landing page state
    st.markdown("<br><br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=150)
        st.markdown("### Ready to unlock your data's potential?")
        st.write("Upload a dataset in the sidebar to begin your journey.")
