
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load API key from .env
load_dotenv()

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)

# Test the LLM
response = llm.invoke("Explain Python in simple words.")

print("\nGemini Response:\n")
if isinstance(response.content, list):
    for item in response.content:
        if item.get("type") == "text":
            print(item["text"])
else:
    print(response.content)
