import time
import streamlit as st
import requests

# We can import RAGService directly for local execution
try:
    from app.services.rag_service import RAGService
    LOCAL_RAG_AVAILABLE = True
except ImportError:
    LOCAL_RAG_AVAILABLE = False

st.set_page_config(
    page_title="NIT Durgapur - ECE Campus Oracle",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium dark-themed, glassmorphic look
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Dark mode background */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Header styling */
    .header-container {
        text-align: center;
        padding: 2rem 0;
        background: rgba(255, 255, 255, 0.03);
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        margin-bottom: 2rem;
        border-radius: 12px;
    }
    
    .header-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .header-subtitle {
        font-size: 1.1rem;
        color: #94a3b8;
        font-weight: 300;
    }
    
    /* Glassmorphic boxes */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
    }
    
    /* Chat messages bubble design */
    .chat-bubble {
        padding: 1rem 1.25rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        max-width: 80%;
        line-height: 1.5;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        animation: fadeIn 0.3s ease-out;
    }
    
    .user-bubble {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: #ffffff;
        margin-left: auto;
        border-bottom-right-radius: 4px;
    }
    
    .bot-bubble {
        background: rgba(255, 255, 255, 0.07);
        color: #f1f5f9;
        margin-right: auto;
        border-bottom-left-radius: 4px;
        border-left: 3px solid #00f2fe;
    }
    
    .avatar-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.25rem;
    }
    
    .user-avatar-label {
        color: #93c5fd;
        text-align: right;
    }
    
    .bot-avatar-label {
        color: #00f2fe;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0b0f19 !important;
        border-right: 1px solid rgba(255,255,255,0.05);
    }
    
    /* Custom buttons */
    .stButton>button {
        background: linear-gradient(90deg, #00f2fe 0%, #4facfe 100%) !important;
        color: #0f172a !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 5px 15px rgba(0, 242, 254, 0.4) !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar contents
st.sidebar.markdown(
    """
    <div style='text-align: center; padding: 1rem 0;'>
        <h2 style='color: #00f2fe; margin-bottom: 0.5rem;'>⚙️ Configuration</h2>
        <p style='color: #64748b; font-size: 0.9rem;'>Hybrid Ensemble RAG Oracle</p>
    </div>
    """,
    unsafe_allow_html=True
)

# Configuration settings toggles
execution_mode = st.sidebar.selectbox(
    "Execution Mode",
    ["Local Library (Direct)", "REST API Endpoint"],
    index=0 if LOCAL_RAG_AVAILABLE else 1
)

api_url = st.sidebar.text_input("FastAPI Backend URL", value="http://127.0.0.1:8000/query")

# Display Active Config details in Sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔍 Model Information")
st.sidebar.info(
    "📚 **Vector Store**: FAISS (Local Index)\n\n"
    "🧬 **Embeddings**: BAAI/bge-small-en-v1.5\n\n"
    "🧠 **LLM**: GPT-4o-Mini\n\n"
    "🚀 **Ensemble Routing**: Active\n\n"
    "⚡ **MMR Search**: Enabled"
)

# Initialize Local RAG Service
@st.cache_resource
def load_local_rag():
    if LOCAL_RAG_AVAILABLE:
        try:
            return RAGService()
        except Exception as e:
            st.error(f"Error initializing local RAG service: {e}")
            return None
    return None

rag_service = load_local_rag()

# Header Section
st.markdown(
    """
    <div class="header-container">
        <div class="header-title">🎓 Campus Administration Oracle v2.0</div>
        <div class="header-subtitle">Intelligent Q&A Assistant for ECE Department, NIT Durgapur</div>
    </div>
    """,
    unsafe_allow_html=True
)

# Main layout: Left for Chat, Right for Debug Inspector
col_chat, col_debug = st.columns([3, 2])

# Initialize session state for messages and debug metadata
if "messages" not in st.session_state:
    st.session_state.messages = []
if "debug_info" not in st.session_state:
    st.session_state.debug_info = {}

with col_chat:
    st.markdown("<h3 style='color: #00f2fe; margin-bottom: 1rem;'>💬 Discussion Chat</h3>", unsafe_allow_html=True)
    
    # Message container with scroll style
    chat_container = st.container()
    
    with chat_container:
        for msg in st.session_state.messages:
            role_class = "user-bubble" if msg["role"] == "user" else "bot-bubble"
            avatar_label = "Student" if msg["role"] == "user" else "Oracle"
            avatar_class = "user-avatar-label" if msg["role"] == "user" else "bot-avatar-label"
            
            st.markdown(
                f"""
                <div class="chat-bubble {role_class}">
                    <div class="avatar-label {avatar_class}">{avatar_label}</div>
                    <div>{msg["content"]}</div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
    # Chat input
    user_query = st.chat_input("Ask about syllabus, hostels, policies, or faculty...")
    
    if user_query:
        # Append user message
        st.session_state.messages.append({"role": "user", "content": user_query})
        
        # Force re-render of user bubble
        st.rerun()

# Processing the query (runs only if user has input something and last message is from user)
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    query = st.session_state.messages[-1]["content"]
    
    with col_chat:
        with st.spinner("Oracle is consulting the rulebooks..."):
            start_time = time.perf_counter()
            answer = "Sorry, I could not process your query."
            source = "fallback"
            score = 0.0
            cached = False
            
            if execution_mode == "Local Library (Direct)" and rag_service:
                try:
                    res = rag_service.answer_question(query)
                    answer = res["answer"]
                    source = res.get("source", "rag")
                    score = res.get("score", 0.0)
                    cached = res.get("cached", False)
                except Exception as e:
                    answer = f"Error in local RAG execution: {e}"
            else:
                # Call REST API
                try:
                    payload = {"query": query}
                    r = requests.post(api_url, json=payload, timeout=20)
                    if r.status_code == 200:
                        res = r.json()
                        answer = res["answer"]
                        source = res.get("source", "rag")
                        score = res.get("score", 0.0)
                        cached = res.get("cached", False)
                    else:
                        answer = f"Error from REST API: {r.status_code} {r.text}"
                except Exception as e:
                    answer = f"Failed to connect to backend: {e}"
                    
            latency = (time.perf_counter() - start_time) * 1000
            
            # Save debug information
            st.session_state.debug_info = {
                "query": query,
                "latency_ms": round(latency, 2),
                "source": source,
                "score": round(score, 4) if score else 0.0,
                "cached": cached,
                # If local, we can extract retrieved chunks for debug view
                "chunks": []
            }
            
            # Retrieve chunks for debug panel if using local RAG
            if execution_mode == "Local Library (Direct)" and rag_service:
                try:
                    # Run search to show what was retrieved
                    q_embedding = rag_service.embeddings.embed_query(query)
                    hits = rag_service.vector_store.search(q_embedding, k=st.session_state.get("top_k_select", 3))
                    st.session_state.debug_info["chunks"] = hits
                except Exception:
                    pass
            
            # Append bot response
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.rerun()

# Right Side - Debug Inspector
with col_debug:
    st.markdown("<h3 style='color: #00f2fe; margin-bottom: 1rem;'>🔬 Debug Inspector</h3>", unsafe_allow_html=True)
    
    if st.session_state.debug_info:
        info = st.session_state.debug_info
        
        # Display general stats
        st.markdown(
            f"""
            <div class="glass-card">
                <h4 style='color: #00f2fe; margin-top: 0;'>🚀 Performance Analytics</h4>
                <table style='width: 100%; font-size: 0.95rem; border-collapse: collapse;'>
                    <tr><td style='padding: 6px 0; color: #94a3b8;'>Latency</td><td style='text-align: right; font-weight: bold;'>{info.get("latency_ms", 0)} ms</td></tr>
                    <tr><td style='padding: 6px 0; color: #94a3b8;'>Source Class</td><td style='text-align: right; font-weight: bold; color: #38bdf8;'>{info.get("source", "N/A")}</td></tr>
                    <tr><td style='padding: 6px 0; color: #94a3b8;'>Cosine Match</td><td style='text-align: right; font-weight: bold;'>{info.get("score", 0.0)}</td></tr>
                    <tr><td style='padding: 6px 0; color: #94a3b8;'>Semantic Cache Hit</td><td style='text-align: right; font-weight: bold;'>{"✅ Yes" if info.get("cached") else "❌ No"}</td></tr>
                </table>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        # Display retrieved chunks
        if info.get("chunks"):
            st.markdown("<h4 style='color: #00f2fe;'>📄 Retrieved KB Chunks</h4>", unsafe_allow_html=True)
            for idx, chunk in enumerate(info["chunks"]):
                title = chunk.get("title", "Unknown")
                page = chunk.get("page", 0)
                category = chunk.get("category", "unknown")
                score = chunk.get("score", 1.0)
                sim_score = round(max(0.0, min(1.0, 1.0 - score)), 4)
                
                with st.expander(f"Chunk #{idx+1} | {title} (Page {page}) - Sim: {sim_score}"):
                    st.markdown(f"**Category:** `{category}` | **Department:** `{chunk.get('department')}`")
                    st.text_area("Chunk Content", value=chunk.get("text", ""), height=150, key=f"chunk_txt_{idx}")
        elif info.get("cached"):
            st.info("Answer served directly from semantic cache. Vector store was not queried.")
        else:
            st.warning("No retrieval chunk details available (using REST endpoint or fallback response).")
    else:
        st.markdown(
            """
            <div class="glass-card" style='text-align: center; color: #64748b; padding: 3rem 1.5rem;'>
                🕵️‍♂️ Ask a question in the chat to populate the Debug Inspector with performance metrics and retrieval logs.
            </div>
            """,
            unsafe_allow_html=True
        )

# Footer/About
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748b; font-size: 0.85rem; padding-bottom: 2rem;'>"
    "Hybrid Ensemble Retrieval Framework © 2026. Department of ECE, National Institute of Technology Durgapur."
    "</div>",
    unsafe_allow_html=True
)
