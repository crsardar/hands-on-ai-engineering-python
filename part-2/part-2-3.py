import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio

load_dotenv(override=True)
google_api_key = os.getenv('GOOGLE_API_KEY')
MODEL = "gemini-3.5-flash-lite"

if google_api_key:
    print(f"Google API Key exists and begins {google_api_key[:8]}\n")
else:
    print("Google API Key not set")

gemini = OpenAI(api_key=google_api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

system_message = """
You are a helpful assistant in a clothes store. You should try to gently encourage the customer to try items that are on sale. 
Hats are 60% off, and most other items are 50% off. 
For example, if the customer says 'I'm looking to buy a hat', 
you could reply something like, 'Wonderful - we have lots of hats - including several that are part of our sales event.
Encourage the customer to buy hats if they are unsure what to get.
"""


def chat(message, history):
    history = [{"role": h["role"], "content": h["content"]} for h in history]
    relevant_system_message = system_message
    if 'belt' in message.lower():
        relevant_system_message += " The store does not sell belts; if you are asked for belts, be sure to point out other items on sale."

    prompts = ([
                   {
                       "role": "system",
                       "content": relevant_system_message
                   }
               ]
               + history
               + [
                   {
                       "role": "user",
                       "content": message
                    }
               ])

    stream = gemini.chat.completions.create(model=MODEL, messages=prompts, stream=True)

    response = ""
    for chunk in stream:
        response += chunk.choices[0].delta.content or ''
        yield response

gradio.ChatInterface(fn=chat).launch()