from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import os
from dotenv import load_dotenv



load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))
chatHistory = [
  SystemMessage(content="You are a helpful AI Assistant.")
]
while True:
  user_input = input("You: ")
  if user_input.lower() == "quit":
    break
  chatHistory.append(HumanMessage(content=user_input))
  result = model.invoke(chatHistory)
  chatHistory.append(AIMessage(content=result.content))
  print("AI: ", result.content)


print(chatHistory)
