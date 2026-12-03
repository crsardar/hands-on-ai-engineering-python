# Steps
# Download and install Ollama on local system.
# Run Ollama on local system.
# Install target moled on Ollama. 'ollama pull gemma4:e2b'

from openai import OpenAI

OLLAMA_BASE_URL = "http://localhost:11434/v1"

ollama = OpenAI(base_url=OLLAMA_BASE_URL, api_key='ollama')
prompt = [
    {
        "role": "user",
        "content": "You toss 2 coins. One of them is heads. What's the probability the other is tails? Answer with the probability only."
    }
]

response = ollama.chat.completions.create(model="gemma4:e2b", messages=prompt)
print("Response from Gemma 4 : " + response.choices[0].message.content)

print("\n")

# Need to run 'ollama pull llama3.2'


response = ollama.chat.completions.create(model="llama3.2", messages=prompt)
print("Response from Llama3.2 : " + response.choices[0].message.content)