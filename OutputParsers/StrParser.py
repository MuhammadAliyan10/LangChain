from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, ResponseSchema
from langchain.output_parsers import OutputFixingParser


load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))


schema = [
  ResponseSchema(name="Fact1", description="The first fact about the black hole")
  ResponseSchema(name="Fact2", description="The second fact about the black hole")
  ResponseSchema(name="Fact3", description="The third fact about the black hole")

]

parser = StrOutputParser.from_structured_response_schemas(schema)

safe_parser = OutputFixingParser.from_llm(parser=parser, llm=model)


template = PromptTemplate(input_variables=["topic"], partial_variables={"schema": parser.get_format_instructions()}, template="Give me 3 facts about {topic}. Please provide output in the following format: {schema}")

chain = template | model | safe_parser

res = chain.invoke({"topic": "Black holes"})
print(res)
