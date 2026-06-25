import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

client: genai.Client = genai.Client()

print("Available models:")
try:
    for model in client.models.list():
        name: str = model.name or ""
        supported_actions: list[str] = model.supported_actions or []
        print(f"- {name} (Supported actions: {supported_actions})")
except Exception as e:
    print(f"Error listing models: {e}")

