# pyrefly: ignore [missing-import]
from ollama import chat

print("AI Chatbot Started")
print("Type 'exit' to quit")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    response = chat(
        model='llama3',
        messages=[
            {
                'role': 'user',
                'content': user_input,
            },
        ]
    )

    print("Bot:", response['message']['content'])
