import streamlit as st
import numpy as np

# Import FAISS retrieval components
from example1_rag import embed_model, documents, index

# Import GPT-2 generation components
from example2_rag import tokenizer, model, device

# Import legacy memory components
from langchain_classic.memory import ConversationBufferMemory

# -----------------------
# Streamlit Page Config & Styling
# -----------------------
st.set_page_config(
    page_title="RAG Neural Chatbot",
    page_icon="🤖",
    layout="centered"
)

# Premium UI Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
div[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0b0f19 0%, #111827 100%);
    color: #f3f4f6;
    font-family: 'Outfit', sans-serif;
}
.stChatMessage {
    border-radius: 12px;
    padding: 10px;
    margin-bottom: 10px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}
</style>
""", unsafe_allow_html=True)

# Elegant header card with gradient
st.markdown("""
<div style="background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%); padding: 2rem; border-radius: 16px; margin-bottom: 2rem; box-shadow: 0 10px 20px rgba(0,0,0,0.25);">
    <h1 style="color: white; margin: 0; font-family: 'Outfit', sans-serif; font-size: 2.5rem; font-weight: 800; text-align: center;">🤖 RAG Neural Chatbot</h1>
    <p style="color: #e0e7ff; margin: 0.5rem 0 0 0; font-family: 'Outfit', sans-serif; font-size: 1.1rem; text-align: center; font-weight: 300;">
        Intelligent Q&A powered by FAISS Vector Search & GPT-2 Text Generation
    </p>
</div>
""", unsafe_allow_html=True)

# -----------------------
# Memory & Chat History Setup
# -----------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=False
    )

memory = st.session_state.memory

# -----------------------
# Semantic Search (FAISS)
# -----------------------
def semantic_search(question, k=2):
    query_embedding = embed_model.encode([question]).astype("float32")
    distances, indices = index.search(query_embedding, k)
    return distances, indices

# -----------------------
# Prompt Template
# -----------------------
prompt_template = """Answer the question based on the context below.

Context:
{context}

Question: {question}
Answer:"""

# -----------------------
# RAG Response Generation
# -----------------------
def rag_chat(question):
    # 1. Retrieve relevant contexts
    distances, indices = semantic_search(question)
    retrieved_docs = [documents[i] for i in indices[0]]
    context = "\n".join(retrieved_docs)

    # 2. Formulate prompt
    prompt = prompt_template.format(
        context=context,
        question=question
    )

    # 3. Generate response using GPT-2
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    with st.spinner("🧠 Querying neural network..."):
        outputs = model.generate(
            inputs,
            max_new_tokens=80,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response_full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 4. Extract generated answer (excluding prompt template)
    if response_full.startswith(prompt):
        answer = response_full[len(prompt):].strip()
    else:
        answer = response_full.strip()

    # 5. Save turn to LangChain memory
    memory.chat_memory.add_user_message(question)
    memory.chat_memory.add_ai_message(answer)

    return answer

# -----------------------
# Display History
# -----------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# -----------------------
# User Input & Interaction Loop
# -----------------------
question = st.chat_input("Ask a question about RAG, FAISS, or embeddings...")

if question:
    # 1. Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # 2. Generate response
    answer = rag_chat(question)

    # 3. Show assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)