import streamlit as st
import ollama

st.title("🛒 Customer Support Bot")

st.write("Ask questions about orders, refunds, or products.")

user_question = st.text_input("Your Question")

if st.button("Ask") and user_question:

    prompt = f"""
You are a customer support bot for an online store.

Rules:
1. Answer only questions related to:
   - Orders
   - Refunds
   - Products

2. If the information is not available or you do not know the answer,
   reply exactly:
   "I am unaware of that information."

3. Do not make up policies, prices, tracking numbers, delivery dates,
   product specifications, or refund details.

4. If the issue cannot be handled, say:
   "Please contact a human support agent."

Customer Question:
{user_question}
"""

    response = ollama.chat(
        model="llama3",        
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    answer = response["message"]["content"]

    st.write("### Response")
    st.write(answer)