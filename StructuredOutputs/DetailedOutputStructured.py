from langchain_google_genai import ChatGoogleGenerativeAI

import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))


class Review(TypedDict):
  key_themes: Annotated[list[str], "List all the themes mentioned by the user"]
  summary: Annotated[str, "Optional short summary of the review"]
  sentiment: Annotated[str, "The sentiment of the review"]
  pros: Annotated[Optional[list[str]], "List the pros mentioned by the user"]
  cons: Annotated[Optional[list[str]], "List the cons mentioned by the user"]

structured_model = model.with_structured_output(Review)

prompt = """
I recently purchased the new ZenithBook 14 Pro, and I have mixed feelings about it.
On the positive side, the hardware build quality is outstanding. It features a sleek, all-aluminum chassis that feels incredibly premium, and the 120Hz OLED screen is absolutely gorgeous with vibrant colors and deep blacks. Performance-wise, the processor is lightning fast, handling all my development workloads and multitasking without a single hiccup.

However, the software experience is a different story. It comes pre-loaded with an immense amount of bloatware and adware that constantly pop up notifications, which is unacceptable for a laptop at this price point. Furthermore, the battery life is quite disappointing, barely lasting 4 hours on a single charge under normal web browsing. It also tends to run very hot and the fans get loud even under light tasks.
"""


res = structured_model.invoke(prompt)
print(res)
