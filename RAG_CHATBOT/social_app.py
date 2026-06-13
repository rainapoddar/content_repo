import streamlit as st
import os
import io
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.documents import Document

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(
    page_title="Social Media Content Generator Bot",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------
# PREMIUM CUSTOM CSS
# --------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    /* Global Typography & Background */
    .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
    }

    /* Main Title Styles */
    .app-title {
        background: linear-gradient(135deg, #FF416C 0%, #FF4B2B 50%, #8A2387 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .app-subtitle {
        color: #8E9aaf;
        font-size: 1.1rem;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 400;
    }

    /* Cards and Containers */
    .premium-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
    }
    
    .script-box {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        font-family: 'Courier New', Courier, monospace;
        font-size: 1rem;
        line-height: 1.6;
        color: #c9d1d9;
        margin-top: 15px;
        white-space: pre-wrap;
    }

    /* Custom Badge for Platform / Tone */
    .meta-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 8px;
    }
    .badge-platform {
        background: rgba(59, 130, 246, 0.2);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.4);
    }
    .badge-tone {
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.4);
    }
    .badge-rag {
        background: rgba(139, 92, 246, 0.2);
        color: #a78bfa;
        border: 1px solid rgba(139, 92, 246, 0.4);
    }

    /* Hashtag pills */
    .hashtag-pill {
        display: inline-block;
        background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
        color: #f3f4f6;
        border: 1px solid #374151;
        border-radius: 8px;
        padding: 6px 14px;
        margin: 4px;
        font-size: 0.9rem;
        font-weight: 500;
        cursor: pointer;
        transition: all 0.2s ease;
    }
    .hashtag-pill:hover {
        transform: translateY(-2px);
        border-color: #ff4b2b;
        color: #ff4b2b;
    }

    /* Status indicator */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 16px;
        border-radius: 99px;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 15px;
    }
    .status-ok {
        background: rgba(16, 185, 129, 0.15);
        color: #10b981;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .status-warn {
        background: rgba(245, 158, 11, 0.15);
        color: #f59e0b;
        border: 1px solid rgba(245, 158, 11, 0.3);
    }

    /* Dividers */
    .premium-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(255, 75, 43, 0.4), transparent);
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------
# HELPERS: PDF & TXT PARSING
# --------------------------------
def parse_pdf(uploaded_file):
    text = ""
    try:
        with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
    return text

def parse_txt(uploaded_file):
    try:
        return uploaded_file.read().decode("utf-8", errors="ignore")
    except Exception as e:
        st.error(f"Error reading TXT: {e}")
        return ""

# --------------------------------
# CORE RAG PIPELINE
# --------------------------------
@st.cache_resource(show_spinner=False)
def load_embeddings_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_base_vector_store(embeddings):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    faiss_path = os.path.join(base_dir, "faiss_index")
    
    if os.path.exists(faiss_path):
        try:
            return FAISS.load_local(faiss_path, embeddings, allow_dangerous_deserialization=True)
        except Exception as e:
            st.sidebar.warning(f"Could not load pre-built index: {e}. Building a temporary one...")
            
    # Fallback to local indexing of templates if directory exists
    templates_dir = os.path.join(base_dir, "templates")
    default_template_path = os.path.join(templates_dir, "viral_hooks_and_templates.txt")
    
    if os.path.exists(default_template_path):
        try:
            with open(default_template_path, "r", encoding="utf-8") as f:
                content = f.read()
            splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
            chunks = splitter.split_text(content)
            docs = [Document(page_content=ch, metadata={"source": "viral_hooks_and_templates.txt"}) for ch in chunks]
            return FAISS.from_documents(docs, embeddings)
        except Exception as ex:
            st.sidebar.error(f"Error building fallback index: {ex}")
            
    return None

# --------------------------------
# SIDEBAR CONTROLS
# --------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Engine Settings")
    
    # Model Selection
    model_name = st.text_input("Ollama Model Name", value="llama3", help="Specify the Ollama model installed on your machine (e.g., llama3, llama3.2, mistral, deepseek-r1).")
    
    st.markdown("---")
    st.markdown("### 🎯 Script Customization")
    
    # Platform Selection
    platform = st.selectbox(
        "Platform Target",
        ["TikTok", "Instagram Reels", "YouTube Shorts", "YouTube Long Video", "LinkedIn Post", "Twitter/X Thread"]
    )
    
    # Tone Selection
    tone = st.selectbox(
        "Content Tone",
        ["Casual / Relatable", "Professional / Educational", "Energetic / Exciting", "Humorous / Sarcastic", "Inspirational / Storytelling", "Direct / Urgent"]
    )
    
    st.markdown("---")
    st.markdown("### 📚 Brand Voice & Reference Guides (RAG)")
    
    # Custom File Uploader
    uploaded_files = st.file_uploader(
        "Upload reference PDFs or Brand Guides",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Upload files with templates, hooks, brand descriptions or instructions to guide generation."
    )
    
    # Status of RAG Indexing
    rag_status_container = st.empty()
    
    st.markdown("---")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.generated_script = ""
        st.session_state.generated_hashtags = ""
        st.rerun()

# --------------------------------
# COMPILING VECTOR DATABASE
# --------------------------------
embeddings = load_embeddings_model()
vector_store = get_base_vector_store(embeddings)

custom_docs = []
if uploaded_files:
    for uploaded_file in uploaded_files:
        if uploaded_file.name.endswith(".pdf"):
            text = parse_pdf(uploaded_file)
        else:
            text = parse_txt(uploaded_file)
            
        if text.strip():
            splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
            chunks = splitter.split_text(text)
            for ch in chunks:
                custom_docs.append(Document(page_content=ch, metadata={"source": uploaded_file.name}))

# Merge Custom Docs with Vector Store if any
if custom_docs:
    if vector_store:
        # Clone or add to current session
        vector_store.add_documents(custom_docs)
    else:
        vector_store = FAISS.from_documents(custom_docs, embeddings)
    rag_status_container.markdown(
        '<div class="status-badge status-ok">● Knowledge Base: Active (Default + Uploads)</div>',
        unsafe_allow_html=True
    )
else:
    if vector_store:
        rag_status_container.markdown(
            '<div class="status-badge status-ok">● Knowledge Base: Active (Default Templates)</div>',
            unsafe_allow_html=True
        )
    else:
        rag_status_container.markdown(
            '<div class="status-badge status-warn">● Knowledge Base: Inactive (Add documents)</div>',
            unsafe_allow_html=True
        )

# --------------------------------
# INITIALIZE SESSION STATE
# --------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "generated_script" not in st.session_state:
    st.session_state.generated_script = ""
if "generated_hashtags" not in st.session_state:
    st.session_state.generated_hashtags = ""

# --------------------------------
# MAIN APPLICATION INTERFACE
# --------------------------------
st.markdown('<div class="app-title">🎬 Social Media Content Generator Bot</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Turn raw ideas into highly-optimized, viral-ready platform content using RAG & Ollama</div>', unsafe_allow_html=True)

# Grid Layout for Input & Generation Options
col1, col2 = st.columns([3, 2])

with col1:
    st.markdown("### 💡 What is your content idea?")
    user_idea = st.text_area(
        "Enter your topic or concept in detail...",
        height=140,
        placeholder="e.g. 3 micro-habits that will make you 10x more productive in coding. Mention that consistency is more important than duration."
    )
    
    generate_btn = st.button("🚀 Generate Content", type="primary", use_container_width=True)

with col2:
    st.markdown("### 📊 Metadata Profile")
    st.markdown(f'<span class="meta-badge badge-platform">Platform: {platform}</span>', unsafe_allow_html=True)
    st.markdown(f'<span class="meta-badge badge-tone">Tone: {tone}</span>', unsafe_allow_html=True)
    if uploaded_files:
        st.markdown(f'<span class="meta-badge badge-rag">RAG Sources: {len(uploaded_files)} custom files</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="meta-badge badge-rag">RAG Sources: Viral Hook Templates</span>', unsafe_allow_html=True)
    
    st.markdown("""
    **How it works:**
    1. **Retrieval**: Searches the Knowledge Base for matching hooks, viral structures, and brand guidelines.
    2. **Generation**: Instructs Ollama to frame your idea using the retrieved structure, applying target tone and platform constraints.
    3. **Refinement**: Use the Chat window below to interactively tweak or rewrite the generated script!
    """)

# --------------------------------
# EXECUTE CONTENT GENERATION
# --------------------------------
if generate_btn:
    if not user_idea.strip():
        st.warning("Please input a content idea first.")
    else:
        with st.spinner("🔍 Retrieving viral frameworks and formatting guidelines..."):
            retrieved_context = ""
            if vector_store:
                # Query vector DB using the idea to retrieve structures and guides
                results = vector_store.similarity_search(user_idea, k=3)
                retrieved_context = "\n\n".join([doc.page_content for doc in results])
            
        with st.spinner(f"🧠 Generating optimized {platform} script using {model_name}..."):
            try:
                llm = OllamaLLM(model=model_name)
                
                # Script Prompt
                script_prompt = f"""
                You are an elite social media content creator, copywriter, and growth specialist.
                Your task is to generate highly engaging script/content for {platform} based on the user's idea.
                
                USER'S IDEA:
                "{user_idea}"
                
                TARGET TONE:
                {tone}
                
                RETRIEVED FORMATS & GUIDELINES (RAG):
                {retrieved_context}
                
                INSTRUCTIONS:
                - Create a structured post/script optimized for {platform}.
                - Include a hook that grabs attention within the first 3 seconds (or first sentence).
                - Detail the body content cleanly, using sections.
                - For video platforms (TikTok, Reels, YouTube Shorts, YouTube Long Video), include visual/b-roll descriptions in brackets [like this].
                - Ensure a clear and powerful Call-To-Action (CTA) at the end.
                - Apply the chosen tone ({tone}) consistently.
                - Do NOT output hashtags here. We will generate them next.
                
                OUTPUT:
                """
                
                script_response = llm.invoke(script_prompt)
                st.session_state.generated_script = script_response
                
            except Exception as e:
                st.error(f"Could not connect to Ollama: {e}")
                st.info("💡 Make sure Ollama is running on your machine (usually on http://localhost:11434) and that you have downloaded the target model (e.g. `ollama run llama3`).")

        if st.session_state.generated_script:
            with st.spinner("🏷️ Compiling trending hashtags..."):
                try:
                    hashtag_prompt = f"""
                    You are a social media optimization expert.
                    Generate 5 to 10 highly relevant, trending hashtags for a {platform} post based on this content:
                    
                    "{st.session_state.generated_script}"
                    
                    Output only the hashtags separated by spaces. Do not write any other explanation or intro text.
                    """
                    hashtag_response = llm.invoke(hashtag_prompt)
                    st.session_state.generated_hashtags = hashtag_response
                except Exception as e:
                    st.session_state.generated_hashtags = "#socialmedia #contentgenerator"

# --------------------------------
# DISPLAY GENERATED CONTENT
# --------------------------------
if st.session_state.generated_script:
    st.markdown('<div class="premium-divider"></div>', unsafe_allow_html=True)
    
    col_out1, col_out2 = st.columns([3, 2])
    
    with col_out1:
        st.markdown("### 📝 Generated Script / Post")
        st.markdown(
            f'<div class="script-box">{st.session_state.generated_script}</div>',
            unsafe_allow_html=True
        )
        
    with col_out2:
        st.markdown("### 🏷️ Recommended Hashtags")
        tags = st.session_state.generated_hashtags.strip().split()
        if tags:
            for tag in tags:
                if not tag.startswith("#"):
                    tag = "#" + tag
                st.markdown(f'<span class="hashtag-pill">{tag}</span>', unsafe_allow_html=True)
        else:
            st.write("No hashtags generated.")
            
        st.markdown("---")
        st.markdown("### 📋 Copy Content")
        copy_text = f"{st.session_state.generated_script}\n\n{st.session_state.generated_hashtags}"
        st.text_area("Copy and paste this final script", copy_text, height=120)

# --------------------------------
# REFINEMENT CHAT INTERFACE
# --------------------------------
if st.session_state.generated_script:
    st.markdown('<div class="premium-divider"></div>', unsafe_allow_html=True)
    st.markdown("### 💬 Interactive Script Refiner")
    st.caption("Chat with the bot to tweak the script, make edits, or change platforms/formats.")
    
    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            
    # Chat Input
    if chat_input := st.chat_input("Suggest an edit (e.g. 'make the intro more punchy', 'shorten the script by 30%')"):
        # Display user input
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(chat_input)
        st.session_state.messages.append({"role": "user", "content": chat_input})
        
        # Call LLM for refinement
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("Refining script..."):
                try:
                    llm = OllamaLLM(model=model_name)
                    
                    # Construct message payload containing conversational history context
                    history_context = ""
                    for msg in st.session_state.messages[:-1]: # exclude the latest user message
                        history_context += f"{msg['role'].upper()}: {msg['content']}\n"
                        
                    refinement_prompt = f"""
                    You are a social media copywriter assistant.
                    Here is the current active script/content:
                    {st.session_state.generated_script}
                    
                    We are working on a {platform} post in a {tone} tone.
                    
                    Chat History Context:
                    {history_context}
                    
                    User's latest request:
                    "{chat_input}"
                    
                    Please output:
                    1. A brief message acknowledging the change.
                    2. The newly revised script inside a code block or labeled clearly.
                    """
                    
                    response = llm.invoke(refinement_prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                    # Update active script state if the LLM provided a revised script
                    # To be helpful, we display it, but keep the current script editable.
                except Exception as e:
                    st.error(f"Could not connect to Ollama: {e}")
                    
        st.rerun()
