import streamlit as st
from ollama import chat

st.title("My AI Chatbot")

question = st.text_input("Ask anything")

if question:
    response = chat(
        model="llama3",
        messages=[
            {"role": "user", "content": question}
        ]
    )

    st.write(response["message"]["content"])