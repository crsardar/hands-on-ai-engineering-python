import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)
openai_api_key = os.getenv('OPENAI_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}\n")
else:
    print("OpenAI API Key not set")

openai = OpenAI()
prompts = [
    {
        "role": "system", "content": "You are a helpful assistant."
    },
    {
        "role": "user", "content": "Hi, I am Chitta. Who are you?"
    }
]
response = openai.chat.completions.create(
    model="gpt-5.4-mini",
    messages=prompts)
print(response.choices[0].message.content)
