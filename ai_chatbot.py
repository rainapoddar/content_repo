import streamlit as st
import ollama
from datetime import datetime
import json

st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🤖 AI Chatbot")
st.caption("Powered by Ollama")

# Sidebar
with st.sidebar:
    st.header("Settings")

    model = st.selectbox(
        "Select Model",
        ["llama3", "mistral", "gemma3"]
    )

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.subheader("Chat Statistics")
    st.write(f"Messages: {len(st.session_state.messages)}")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
prompt = st.chat_input("Ask me anything...")

if prompt:

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
        "time": str(datetime.now().strftime("%H:%M:%S"))
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            response = ollama.chat(
                model=model,
                messages=[
                    {
                        "role": m["role"],
                        "content": m["content"]
                    }
                    for m in st.session_state.messages
                ]
            )

            answer = response["message"]["content"]

            st.markdown(answer)

    # Save response
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "time": str(datetime.now().strftime("%H:%M:%S"))
    })

# Download conversation
if st.session_state.messages:

    chat_text = ""

    for msg in st.session_state.messages:
        chat_text += f"{msg['role'].upper()}:\n"
        chat_text += msg["content"] + "\n\n"

    st.download_button(
        "📥 Download Chat",
        chat_text,
        file_name="chat_history.txt"
    )

# Show raw chat history
with st.expander("📜 Conversation History"):
    st.json(st.session_state.messages)