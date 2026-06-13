import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
import os

# ── Page Config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="centered",
)

# ── Custom CSS for a polished dark-themed chat UI ────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .chat-header {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
    }
    .chat-header h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .chat-header p {
        color: #9ca3af;
        font-size: 0.95rem;
    }

    /* Status badge */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        margin-bottom: 1rem;
    }
    .status-ready {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .status-loading {
        background: rgba(251, 191, 36, 0.15);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.3);
    }

    /* Chat message bubbles */
    .stChatMessage {
        border-radius: 12px !important;
        margin-bottom: 0.5rem !important;
    }

    /* Input area */
    .stChatInput > div {
        border-radius: 12px !important;
    }

    /* Divider */
    .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.3), transparent);
        margin: 0.5rem 0 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ── Load & cache the RAG pipeline ────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_rag_pipeline():
    """Load PDF, create embeddings, build vector store, and init LLM."""
    pdf_path = os.path.join(
        os.path.dirname(__file__),
        "evs_MODULE 5.pdf"
    )

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    docs = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)

    llm = OllamaLLM(model="llama3")

    return vectorstore, llm


# ── Header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class="chat-header">
    <h1>🤖 RAG Chatbot</h1>
    <p>Ask questions about the uploaded PDF — powered by LLaMA 3 & FAISS</p>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)

# ── Load pipeline with a visible spinner ─────────────────────────────────
with st.spinner("⏳ Loading PDF and building vector store..."):
    vectorstore, llm = load_rag_pipeline()

st.markdown(
    '<div style="text-align:center;">'
    '<span class="status-badge status-ready">● Ready</span>'
    '</div>',
    unsafe_allow_html=True,
)

# ── Session state for chat history ───────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Render chat history ──────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
        st.markdown(msg["content"])

# ── Chat input ───────────────────────────────────────────────────────────
if question := st.chat_input("Ask a question about the PDF..."):

    # Display user message
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Retrieve context & generate answer
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            results = vectorstore.similarity_search(question, k=2)

            context = "\n".join(
                [doc.page_content for doc in results]
            )

            prompt = f"""
            Answer only from the provided context.

            Context:
            {context}

            Question:
            {question}
            """

            response = llm.invoke(prompt)

        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ About")
    st.markdown(
        "This chatbot uses **Retrieval-Augmented Generation** to answer "
        "questions strictly from the loaded PDF."
    )
    st.markdown("---")
    st.markdown("**Stack**")
    st.markdown("- 📄 PyPDFLoader")
    st.markdown("- 🧩 FAISS vector store")
    st.markdown("- 🧠 LLaMA 3 via Ollama")
    st.markdown("- 🔗 LangChain")
    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun() 