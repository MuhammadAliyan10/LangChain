import os
import sys
import time
import logging
from dotenv import load_dotenv

# Enable debug logging
logging.basicConfig(level=logging.DEBUG)

print("Step 1: Loading dotenv...")
t0 = time.time()
load_dotenv()
print(f"Dotenv loaded in {time.time() - t0:.2f}s")

print("Step 2: Importing langchain_google_genai...")
t0 = time.time()
from langchain_google_genai import ChatGoogleGenerativeAI
print(f"Imported in {time.time() - t0:.2f}s")

print("Step 3: Initializing model...")
t0 = time.time()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash", google_api_key=os.getenv("GOOGLE_API_KEY"))
print(f"Model initialized in {time.time() - t0:.2f}s")

print("Step 4: Invoking model...")
t0 = time.time()
try:
    response = model.invoke("Write a poem on the beauty of nature")
    print(f"Invoked in {time.time() - t0:.2f}s")
    print("Response:")
    print(response.content)
except Exception as e:
    print(f"Error during invoke after {time.time() - t0:.2f}s: {e}")
