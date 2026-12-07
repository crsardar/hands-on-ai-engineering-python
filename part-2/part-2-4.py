import json
import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio

load_dotenv(override=True)
google_api_key = os.getenv("GOOGLE_API_KEY")
MODEl = "gemini-3.5-flash-lite"

if google_api_key:
    print(f"Google API Key exists and begins {google_api_key[:8]}\n")
else:
    print("Google API Key not set")

gemini = OpenAI(api_key=google_api_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")

system_prompt ="""
You are a helpful assistant for an AirLine called FlightAI.
Give short courteous answers, no more than 1 sentence.
Always be accurate. If you don't know the answer, say so.
"""


ticket_prices = {"london": "$799", "paris": "$899", "tokyo": "$1400", "berlin": "$499"}

def get_ticket_price(destination_city):
    print(f"Tool called for city {destination_city}")
    price = ticket_prices.get(destination_city.lower(), "Unknown ticket price")
    return f"The price of a ticket to {destination_city} is {price}"

tool_definition = {
    "name": "get_ticket_price",
    "description": "Get the price of a return ticket to the destination city.",
    "parameters": {
        "type": "object",
        "properties": {
            "destination_city": {
                "type": "string",
                "description": "The city that the customer wants to travel to",
            },
        },
        "required": ["destination_city"],
        "additionalProperties": False
    }
}

tools = [{"type": "function", "function": tool_definition}]

def handle_tool_call(message):
    print(f"Tool called with message: {message}")
    responses = []
    for tool_call in message.tool_calls:
        if tool_call.function.name == "get_ticket_price":
            arguments = json.loads(tool_call.function.arguments)
            price_details = get_ticket_price(arguments.get("destination_city"))
            response = {
                "role": "tool",
                "content": price_details,
                "tool_call_id": tool_call.id
            }
            responses.append(response)

    return responses



def chat(message, history):
    history = [{"role":h["role"], "content":h["content"]} for h in history]
    messages = [{"role": "system", "content": system_prompt}] + history + [{"role": "user", "content": message}]
    response = gemini.chat.completions.create(model="gemini-3.5-flash-lite", messages=messages, tools=tools)
    while response.choices[0].finish_reason == "tool_calls":
        message = response.choices[0].message
        response = handle_tool_call(message)
        messages.append(message)
        messages.append(response)
        response = gemini.chat.completions.create(model="gemini-3.5-flash-lite", messages=messages)

    return response.choices[0].message.content

gradio.ChatInterface(fn=chat).launch()