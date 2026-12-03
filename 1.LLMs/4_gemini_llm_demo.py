from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()  # reads GOOGLE_API_KEY from .env

llm = GoogleGenerativeAI(model='gemini-3.5-flash-lite')

result = llm.invoke("What is the capital of India")

print(result)  # LLM class returns a plain string
