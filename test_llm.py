
from ollama import chat

# Select our locally installed model
MODEL = "qwen3:8b"

# Send a question to the model
response = chat(
    model=MODEL,
    messages=[
        {
            "role": "user",
            "content": "Explain Retrieval Augmented Generation in 5 sentences."
        }
    ]
)

# Display the model's response
print("\nAI RESPONSE:\n")
print(response.message.content)
