import json

from openai import DefaultAsyncHttpxClient, DefaultHttpxClient


class LlmHttpLogger:

    def __init__(self, name: str = "LLM"):
        self.name = name  # shown in each title, useful when logging more than one model

    def http_client(self) -> DefaultHttpxClient:
        return DefaultHttpxClient(event_hooks={"request": [self.print_request], "response": [self.print_response]})

    def http_async_client(self) -> DefaultAsyncHttpxClient:
        # An async client awaits its hooks, so they must be "async def".
        async def on_request(request) -> None:
            self.print_request(request)

        async def on_response(response) -> None:
            await response.aread()  # load the body, so that print_response can read it
            self.print_response(response)

        return DefaultAsyncHttpxClient(event_hooks={"request": [on_request], "response": [on_response]})

    def print_request(self, request) -> None:
        # Headers are not printed (they contain the API key), nor the query string (it may contain one).
        url = str(request.url).split("?")[0]
        self.print_json(f"{self.name}: REQUEST {request.method} {url}", request.read())

    def print_response(self, response) -> None:
        self.print_json(f"{self.name}: RESPONSE {response.status_code}", response.read())

    @staticmethod
    def print_json(title: str, body: bytes) -> None:
        print(f"\n===== {title} =====")
        try:
            print(json.dumps(json.loads(body), indent=2, ensure_ascii=False))
        except ValueError:  # not JSON, e.g. a streamed response
            print(body.decode("utf-8", errors="replace"))


# Simple Example
# 1. Imports at the top:
#
# import json
# from openai import DefaultHttpxClient
#
# 2. Replace the gemini_llm = ChatOpenAI(...) block with:
#
# def print_json(title: str, body: bytes) -> None:
#     print(f"\n===== {title} =====")
#     try:
#         print(json.dumps(json.loads(body), indent=2, ensure_ascii=False))
#     except ValueError:
#         print(body.decode("utf-8", errors="replace"))
#
#
# def log_request(request) -> None:
#     # Headers are not printed: the Authorization header contains the API key.
#     print_json(f"REQUEST {request.method} {request.url}", request.read())
#
#
# def log_response(response) -> None:
#     print_json(f"RESPONSE {response.status_code}", response.read())
#
#
# gemini_llm = ChatOpenAI(
#     model="gemini-3.5-flash-lite",
#     api_key=google_api_key,
#     base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
#     http_client=DefaultHttpxClient(
#         event_hooks={"request": [log_request], "response": [log_response]}
#     ),
# )
