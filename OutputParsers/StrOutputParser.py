from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))

# 1st prompt
template1 = PromptTemplate(template="Write a detailed report on {topic}", input_variables=["topic"])


# 2nd prompt
template2 = PromptTemplate(template="Summarize the following report in {words} words: {report}", input_variables=["words", "report"])

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic": "Quantum Computing", "words": "100"})
print(result)
