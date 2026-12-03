from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()  # reads GOOGLE_API_KEY from .env

# Note: Gemini 3.5+ models IGNORE temperature/top_p/top_k (fixed sampling).
# gemini-3.1-flash-lite still honours them, so we use it to experiment.
MODEL = 'gemini-3.1-flash-lite'
PROMPT = 'Suggest one creative name for a chai cafe. Reply with only the name.'


# ---------------------------------------------------------------
# 1. Basic chat model with the common parameters
# ---------------------------------------------------------------
model = ChatGoogleGenerativeAI(
    model=MODEL,
    temperature=0.7,         # randomness: 0 = predictable, higher = more creative (range 0-2)
    max_output_tokens=200,   # upper limit on the length of the answer
    top_p=0.95,              # sample only from the top 95% probability mass of words
    top_k=40,                # sample only from the 40 most likely next words
)

result = model.invoke('What is the capital of India')
print('Basic answer :', result.text)
print('Token usage  :', result.usage_metadata)
print()


# ---------------------------------------------------------------
# 2. Temperature experiment: same prompt, 3 runs at each setting
# ---------------------------------------------------------------
for temp in [0.0, 1.0, 2.0]:
    model = ChatGoogleGenerativeAI(model=MODEL, temperature=temp)
    answers = [model.invoke(PROMPT).text.strip() for _ in range(3)]
    print(f'temperature={temp}: {answers}')
print()


# ---------------------------------------------------------------
# 3. max_output_tokens experiment: a small limit cuts the answer short
# ---------------------------------------------------------------
model = ChatGoogleGenerativeAI(model=MODEL, max_output_tokens=20)
result = model.invoke('Explain how a rainbow forms.')
print('max_output_tokens=20 :', result.text)
print('finish reason        :', result.response_metadata.get('finish_reason'))
