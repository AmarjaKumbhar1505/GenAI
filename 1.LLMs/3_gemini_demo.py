from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()  # reads GOOGLE_API_KEY from .env

llm = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

result = llm.invoke("What is the capital of India")

print(result.text)  # .content is a list of blocks for newer Gemini models
