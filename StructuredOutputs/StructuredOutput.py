from langchain_google_genai import ChatGoogleGenerativeAI

import os
from dotenv import load_dotenv
from typing import TypedDict

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))


class Review(TypedDict):
  summary: str
  sentiment: str

structured_model = model.with_structured_output(Review)

prompt = """
This hardware is amazing but software kinda bloated. There are too many apps installed and not even one is useful.
"""

res = structured_model.invoke(prompt)
print(res)
