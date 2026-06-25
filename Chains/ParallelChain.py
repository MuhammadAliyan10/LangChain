from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from pydantic import BaseModel, Field
from typing import Literal
import os

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
)

prompt1= PromptTemplate(template="Generate an Ad Copy on {content}", input_variables=["content"])
prompt2= PromptTemplate(template="Generate an Slogan for the ad on {content}", input_variables=["content"])
prompt3= PromptTemplate(template="Generate an SMS for the ad on {content}", input_variables=["content"])

parser = StrOutputParser()

runnableChain = RunnableParallel(
  {
    "content": prompt1 | model | parser,
    "Slogan": prompt2 | model | parser,

  }
)
final_chain = prompt3 | model | parser
chain = runnableChain | final_chain
response = chain.invoke({"content": "New running shoes"})
print(response)
