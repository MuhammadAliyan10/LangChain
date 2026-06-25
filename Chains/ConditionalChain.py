from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough
from pydantic import BaseModel, Field
from typing import Literal
import os

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", 
)

parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="The sentiment of the feedback.")

parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    description="Prompt for sentiment analysis", 
    template="Analyze the sentiment of the following feedback: {feedback} and also provide the response in the following format: {format}", 
    input_variables=["feedback"], 
    partial_variables={"format": parser2.get_format_instructions()}, 
    output_parser=parser2
)

classification_chain = prompt1 | model | parser2

prompt2 = PromptTemplate(
    description="Prompt for response generation", 
    template="Generate a response to the following positive feedback: {feedback}", 
    input_variables=["feedback"], 
    output_parser=parser
)
prompt3 = PromptTemplate(
    description="Prompt for response generation", 
    template="Generate a response to the following negative feedback: {feedback}", 
    input_variables=["feedback"], 
    output_parser=parser
)

branchChain = RunnableBranch(
    (lambda x: x["sentiment"] == "positive", prompt2 | model | parser), 
    (lambda x: x["sentiment"] == "negative", prompt3 | model | parser), 
    RunnableLambda(lambda x: "No valid sentiment detected.")
)

chain = (
    RunnablePassthrough.assign(sentiment=classification_chain | (lambda x: x.sentiment))
    | branchChain
)

response = chain.invoke({"feedback": "I love the new features in your product! It's amazing!"})
print(response)