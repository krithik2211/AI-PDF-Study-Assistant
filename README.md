# AI PDF Study Assistant

An AI-powered PDF learning application built using Python, LangChain, Retrieval-Augmented Generation (RAG), ChromaDB and Groq.

Upload multiple PDF documents, ask questions, generate summaries and study materials, and track your learning progress through an interactive Streamlit dashboard.

## Features

- Multiple PDF upload and document management
- Semantic search across uploaded PDFs
- RAG-based question answering
- Chat across multiple PDF documents
- Context-aware follow-up questions
- Source references with PDF page numbers
- Automatic PDF summarization
- AI-generated study notes
- Interactive quiz generator with scoring
- Flashcard generator with learning progress tracking
- PDF viewer with page navigation
- Exportable study materials and ZIP study packs
- Persistent document and vector storage

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| LLM | Groq – GPT-OSS 20B |
| LLM Framework | LangChain |
| Embedding Model | Sentence Transformers – all-MiniLM-L6-v2 |
| Vector Database | ChromaDB |
| PDF Processing | PyPDF |
| PDF Export | ReportLab |
| Environment Management | Python Virtual Environment |

## Architecture

1. PDF documents are uploaded through Streamlit.
2. PyPDF extracts text and page metadata.
3. Recursive Character Text Splitter divides text into chunks.
4. Sentence Transformers converts chunks into embeddings.
5. ChromaDB stores the embeddings and metadata.
6. The retriever searches for relevant document chunks.
7. LangChain passes retrieved context to the Groq LLM.
8. The LLM generates answers grounded in the retrieved PDF content.
9. Streamlit displays answers, sources and learning materials.

## Project Structure

```text
AI-PDF-Assistant/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── ingestion/
├── retrieval/
├── generation/
├── database/
├── utils/
├── documents/
└── assets/
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-PDF-Assistant
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit your actual API key.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## How to Use

1. Upload one or more PDF documents.
2. Process the documents to create searchable embeddings.
3. Select a document or multiple documents.
4. Ask questions using the Chat interface.
5. Search topics across your PDFs.
6. Generate summaries, study notes, quizzes and flashcards.
7. Review your learning progress.
8. Export study materials as downloadable files.

## Important Notes

- The embedding model runs locally.
- A Groq API key is required for LLM-powered generation.
- ChromaDB stores persistent document embeddings.
- Original uploaded PDFs are stored locally.
- Scanned PDFs may require OCR before their text can be searched.

## Future Enhancements

- OCR support for scanned PDFs
- User authentication
- Cloud deployment
- More advanced retrieval and reranking
- Additional LLM provider support

## Author

Developed as a hands-on Generative AI and Retrieval-Augmented Generation project.


## RAG Architecture

```mermaid
flowchart TD
    A[PDF Upload - Streamlit] --> B[PDF Loading - PyPDFLoader]
    B --> C[Text Splitting - RecursiveCharacterTextSplitter]
    C --> D[Embeddings - HuggingFace MiniLM]
    D --> E[Vector Database - ChromaDB]

    F[User Question] --> G[MMR Retriever]
    E --> G
    G --> H[Relevant Document Chunks]
    H --> I[Groq LLM - GPT-OSS-20B]
    I --> J[Final Answer with Sources]
    
    style A fill:#dbeafe,stroke:#2563eb
    style E fill:#dcfce7,stroke:#16a34a
    style J fill:#dcfce7,stroke:#16a34a
```
