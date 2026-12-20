
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# 1. Load PDF
loader = PyPDFLoader("documents/sample.pdf")
documents = loader.load()

# 2. Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# 3. Split documents into chunks
chunks = text_splitter.split_documents(documents)

# 4. Display results
print("Total PDF pages:", len(documents))
print("Total chunks created:", len(chunks))

print("\nFirst chunk:")
print(chunks[0].page_content)

print("\nFirst chunk metadata:")
print(chunks[0].metadata)
