from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field



load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))


class Person(BaseModel):
  name:str  = Field(description="The name of the person")
  age:int = Field(description="The age of the person", ge=18)
  city: str = Field(description="The city of the person")
  job:str = Field(description="The job of the person")

pydantic_parser = PydanticOutputParser(pydantic_object=Person)


template = PromptTemplate(
  input_variables=["name", "age", "city", "job"],
  partial_variables={"format_instructions": pydantic_parser.get_format_instructions()},
  template="Give me the details of a person with name {name}, age {age}, and job {job}. Please provide output in the following format: {format_instructions}"
)

chain = template | model | pydantic_parser

res = chain.invoke({"name": "Aliyan", "age": 22, "city": "Sargodha", "job": "Student"})
print(res)
