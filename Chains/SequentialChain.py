from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", )



prompt1 = PromptTemplate(description="Generate a report on the {topic}.", input_variables=["topic"])
prompt2 = PromptTemplate(description="Summarize the report in a few sentences on {report}.", input_variables=["report"])

parser = StrOutputParser()
chain = prompt1 | model | parser | prompt2 | model | parser
result = chain.invoke({"topic": "Artificial Intelligence"})