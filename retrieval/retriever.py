
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 1. Load the same embedding model used during storage
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Connect to the existing ChromaDB database
vector_store = Chroma(
    collection_name="pdf_study_assistant",
    embedding_function=embeddings,
    persist_directory="database/chroma_db"
)

# 3. Create a retriever
retriever = vector_store.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 3,
        "score_threshold": 0.4
    }
)

# 4. Ask a question
question = "What is Python?"

# 5. Retrieve relevant documents
results = retriever.invoke(question)

# 6. Display retrieved results
print("Question:", question)

print("\nRetrieved Documents:\n")

for i, document in enumerate(results):
    print(f"Document {i + 1}:")
    print(document.page_content)
    print("Page:", document.metadata.get("page"))
    print("-" * 50)
