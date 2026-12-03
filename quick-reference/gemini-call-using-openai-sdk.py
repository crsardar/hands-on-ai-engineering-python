import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
google_api_key = os.getenv('GOOGLE_API_KEY')

if google_api_key:
    print(f"Google API Key exists and begins {google_api_key[:8]}\n")
else:
    print("Google API Key not set")

openai = OpenAI()

gemini = OpenAI(api_key=google_api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

# Example 1
prompts = [
    {
        "role": "user", "content": "Hi, I am Chitta. Who are you?"
    }
]
response = gemini.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=prompts)
print(response.choices[0].message.content)

print("\n")


# Example 2
prompts = [
    {
        "role": "system", "content": "You are a helpful assistant."
    },
    {
        "role": "user", "content": "Hi, I am Chitta. Who are you?"
    }
]
response = gemini.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=prompts)
print(response.choices[0].message.content)
