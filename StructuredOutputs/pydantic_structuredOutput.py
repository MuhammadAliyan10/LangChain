from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os
from typing import Literal, Annotated, Optional

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))

class Review(BaseModel):
    key_themes: list[str] = Field(description="List three distinct themes mentioned by the user")
    summary: str = Field(description="One sentence summary of the review")
    sentiment: Literal["positive", "negative"] = Field(description="The sentiment of the review")
    pros: list[str] = Field(description="List the pros mentioned by the user")
    cons: list[str] = Field(description="List the cons mentioned by the user")
    rating: float = Field(description="The rating of the review")

pydantic_model = model.with_structured_output(Review, strict=True)

prompt = """
I recently purchased the new ZenithBook 14 Pro, and I have mixed feelings about it.
On the positive side, the hardware build quality is outstanding. It features a sleek, all-aluminum chassis that feels incredibly premium, and the 120Hz OLED screen is absolutely gorgeous with vibrant colors and deep blacks. Performance-wise, the processor is lightning fast, handling all my development workloads and multitasking without a single hiccup. I was also pleasantly surprised by the speakers, which deliver incredibly rich, spatial sound.
However, the software experience is a different story. It comes pre-loaded with an immense amount of bloatware and adware that constantly pop up notifications, which is unacceptable for a laptop at this price point. Furthermore, the battery life is quite disappointing, barely lasting 4 hours on a single charge under normal web browsing. It also tends to run very hot and the fans get loud even under light tasks.
"""

res = pydantic_model.invoke(prompt)
print(res)
