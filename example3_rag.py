import streamlit as st
from example1_rag import embed_model, documents, index

st.set_page_config(page_title="RAG Chatbot")

st.title("🤖 RAG Chatbot with Memory")


# Memory
if "messages" not in st.session_state:
    st.session_state.messages = []


def retrieve(question, k=2):
    query_embedding = embed_model.encode([question]).astype("float32")
    distances, indices = index.search(query_embedding, k)

    results = []
    for idx in indices[0]:
        results.append(documents[idx])

    return results


# Display old messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


question = st.chat_input("Ask a question")

if question:

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.write(question)

    retrieved_docs = retrieve(question)

    response = "\n\n".join(retrieved_docs)

    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

    with st.chat_message("assistant"):
        st.write(response)