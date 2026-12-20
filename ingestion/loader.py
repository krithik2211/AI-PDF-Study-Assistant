
from langchain_community.document_loaders import PyPDFLoader

# Path of the PDF document
pdf_path = "documents/sample.pdf"

# Load the PDF
loader = PyPDFLoader(pdf_path)

# Extract document content
documents = loader.load()

# Display extracted information
print("Total pages:", len(documents))

print("\nFirst page content:")
print(documents[0].page_content)

print("\nFirst page metadata:")
print(documents[0].metadata)
