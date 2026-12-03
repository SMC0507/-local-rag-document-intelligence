
import requests

# Ollama's local embedding API
OLLAMA_URL = "http://localhost:11434/api/embeddings"

# Text that we want to convert into numbers
text = "Artificial intelligence helps computers learn."

# Send the text to the Nomic embedding model
response = requests.post(
    OLLAMA_URL,
    json={
        "model": "nomic-embed-text",
        "prompt": text
    },
    timeout=120
)

# Stop if Ollama returns an error
response.raise_for_status()

# Extract the numerical embedding
data = response.json()
embedding = data["embedding"]

print("Embedding generated successfully!")
print("Vector dimensions:", len(embedding))
print("First 10 numbers:", embedding[:10])
