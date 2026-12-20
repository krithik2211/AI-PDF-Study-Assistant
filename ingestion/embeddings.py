
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load API key
load_dotenv()

# Load PDF
loader = PyPDFLoader("documents/sample.pdf")
documents = loader.load()

# Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

# Initialize Gemini embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="RETRIEVAL_DOCUMENT"
)

# Convert first chunk into a vector
vector = embeddings.embed_documents(
    [chunks[0].page_content]
)[0]

print("Gemini embedding generated successfully!")
print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])
