from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

import os
from dotenv import load_dotenv



load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))


chatTemplate = ChatPromptTemplate([
  ("system", "You are a helpful {domain} expert"),
  ("human", "Explain the {topic} in simple terms")
])

prompt = chatTemplate.invoke({
  "domain": "Quantum Physics",
  "topic": "Quantum entanglement"
})

res = model.invoke(prompt)

print(res.content)
