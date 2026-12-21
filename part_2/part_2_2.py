import os
from dotenv import load_dotenv
from openai import OpenAI

import gradio

load_dotenv(override=True)
openai_api_key = os.getenv('OPENAI_API_KEY')
google_api_key = os.getenv('GOOGLE_API_KEY')

if openai_api_key:
    print(f"OpenAI API Key exists and begins {openai_api_key[:8]}")
else:
    print("OpenAI API Key not set")

if google_api_key:
    print(f"Google API Key exists and begins {google_api_key[:8]}")
else:
    print("Google API Key not set")

openai = OpenAI()

gemini = OpenAI(api_key=google_api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

system_message = "You are a helpful assistant that responds in markdown without code blocks"


# Gradio Example 1
def message_gpt(prompt):
    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
    response = openai.chat.completions.create(model="gpt-6-luna", reasoning_effort="none", messages=messages)
    return response.choices[0].message.content


message_input = gradio.Textbox(label="Your message:", info="Enter a message for GPT-6 Luna", lines=7)
message_output = gradio.Markdown(label="Response:")

view = gradio.Interface(
    fn=message_gpt,
    title="GPT",
    inputs=[message_input],
    outputs=[message_output],
    examples=[
        "Explain the Transformer architecture to a layperson",
        "Explain the Transformer architecture to an aspiring AI engineer",
    ],
    flagging_mode="never")


# view.launch()


# Gradio Example 2
def stream_gpt(prompt):
    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
    stream = openai.chat.completions.create(
        model="gpt-6-luna",
        reasoning_effort="none",
        messages=messages,
        stream=True)

    result = ""
    for chunk in stream:
        result += chunk.choices[0].delta.content or ""
        yield result


def stream_gemini(prompt):
    messages = [
        {
            "role": "system",
            "content": system_message
        },
        {
            "role": "user",
            "content": prompt
        }
    ]
    stream = gemini.chat.completions.create(
        model="gemini-3.5-flash-lite",
        messages=messages,
        stream=True)

    result = ""
    for chunk in stream:
        result += chunk.choices[0].delta.content or ""
        yield result

def stream_model(prompt, model):
    if model=="OpenAI":
        result = stream_gpt(prompt)
    elif model=="Gemini":
        result = stream_gemini(prompt)
    else:
        raise ValueError("Unknown model")
    yield from result


message_input = gradio.Textbox(label="Your message:", info="Enter a message for the LLM", lines=7)
model_selector = gradio.Dropdown(["OpenAI", "Gemini"], label="Select model", value="OpenAI")
message_output = gradio.Markdown(label="Response:")

view = gradio.Interface(
    fn=stream_model,
    title="LLMs",
    inputs=[message_input, model_selector],
    outputs=[message_output],
    examples=[
            ["Explain the Transformer architecture to a layperson", "OpenAI"],
            ["Explain the Transformer architecture to an aspiring AI engineer", "Gemini"]
        ],
    flagging_mode="never"
    )
view.launch()
