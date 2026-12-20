
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# 1. Initialize embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Connect to ChromaDB
vector_store = Chroma(
    collection_name="pdf_study_assistant",
    embedding_function=embeddings,
    persist_directory="database/chroma_db"
)

# 3. Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# 4. Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash"
)

# 5. Ask a question
question = "What is Python?"

# 6. Retrieve relevant documents
documents = retriever.invoke(question)

# 7. Combine retrieved chunks into context
context = "\n\n".join(
    [doc.page_content for doc in documents]
)

# 8. Create augmented prompt
prompt = f"""
You are a helpful PDF study assistant.

Answer the question using ONLY the context provided below.

If the answer is not available in the context,
say "I couldn't find this information in the PDF."

Context:
{context}

Question:
{question}

Answer:
"""

# 9. Generate answer
response = llm.invoke(prompt)

# 10. Display result
print("\nQuestion:", question)

print("\nRetrieved context:\n")
print(context)

print("\nFinal Answer:\n")

if isinstance(response.content, list):
    for item in response.content:
        if item.get("type") == "text":
            print(item["text"])
else:
    print(response.content)
