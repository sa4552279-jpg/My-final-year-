import os
import httpx
from openai import OpenAI

print("KEY FOUND:", bool(os.getenv("OPENAI_API_KEY")))

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    timeout=60.0,
    max_retries=2,
    http_client=httpx.Client(timeout=60.0)
)

response = client.responses.create(
    model="gpt-4o-mini",
    input="Write one short interview question for a backend developer."
)

print(response.output_text)