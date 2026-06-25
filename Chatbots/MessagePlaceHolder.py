from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from dotenv import load_dotenv

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))

chatTemplate = ChatPromptTemplate([
"system", "You are a helpful customer support assistant",
MessagesPlaceholder(variable_name="chat_history"),
("human", "{message}")
])

chat_history =[]
with open("chatbot_history.txt","r") as f:
    chat_history.extend(f.read())


prompt = chatTemplate.invoke({
    "chat_history" : chat_history,
    "message" : "Where is my refund?"
})

res = model.invoke(prompt)
print(res.content)
