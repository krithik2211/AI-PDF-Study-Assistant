# =====================================================
# AI PDF STUDY ASSISTANT — INTEGRATED APP (PHASES 1–24)
# =====================================================
import os, json, uuid, re, base64, zipfile, html
from io import BytesIO
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from xml.sax.saxutils import escape

# --------------------------- Configuration ---------------------------
load_dotenv()
st.set_page_config(page_title="AI PDF Study Assistant", page_icon="📚", layout="wide")
BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "database"
CHROMA_DIR = DB_DIR / "chroma_db"
DOCS_FILE = DB_DIR / "documents.json"
UPLOAD_DIR = DB_DIR / "uploads"
DB_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_PDF_BYTES = 50 * 1024 * 1024

# --------------------------- Persistent registry ---------------------------
def load_documents():
    try:
        data = json.loads(DOCS_FILE.read_text(encoding="utf-8")) if DOCS_FILE.exists() else {}
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}

def save_documents(data):
    temp = DOCS_FILE.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temp, DOCS_FILE)

# --------------------------- RAG initialization ---------------------------
@st.cache_resource
def initialize_rag():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env file and restart the app.")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = Chroma(collection_name="pdf_study_assistant", embedding_function=embeddings,
                   persist_directory=str(CHROMA_DIR))
    model = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2, api_key=key)
    return store, model

DEFAULTS = {
    "documents": load_documents(), "active_document_id": None, "messages": [],
    "document_summaries": {}, "document_study_notes": {}, "document_quizzes": {},
    "quiz_submitted": {}, "document_flashcards": {}, "flashcard_index": {},
    "flashcard_revealed": {}, "flashcard_ratings": {}, "flashcard_review_mode": {},
    "recent_activity": [], "chat_scope": "Selected PDF", "multi_document_ids": []
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# --------------------------- General helpers ---------------------------
def activity(message):
    st.session_state.recent_activity.insert(0, {"activity": message,
        "time": datetime.now().strftime("%d %b %Y, %I:%M %p")})
    st.session_state.recent_activity = st.session_state.recent_activity[:10]

def response_text(response):
    content = response.content
    if isinstance(content, str): return content
    if isinstance(content, list):
        return "\n".join(x.get("text", "") if isinstance(x, dict) else str(x)
                         for x in content if isinstance(x, (dict, str)))
    return str(content)

def page_number(metadata):
    page = metadata.get("page")
    return page + 1 if isinstance(page, int) else "Unknown"

def filename_safe(name):
    stem = Path(name).stem
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "document"

def invoke_text(llm, prompt):
    result = response_text(llm.invoke(prompt)).strip()
    if not result: raise ValueError("The AI returned an empty response. Please try again.")
    return result

def document_source(doc, registry):
    did = (doc.metadata or {}).get("document_id")
    info = registry.get(did, {})
    return info.get("name", (doc.metadata or {}).get("source", "Unknown PDF"))

def rewrite_question(question, history, llm):
    if not history: return question
    transcript = "\n".join(f"{m.get('role','').upper()}: {m.get('content','')}" for m in history[-8:]
                           if m.get("role") in ("user", "assistant"))
    prompt = ("Rewrite the latest student question as a standalone PDF-search question. "
              "Use history only to resolve references. Do not answer. Return only the rewritten question.\n\n"
              f"HISTORY:\n{transcript}\nLATEST QUESTION: {question}\nREWRITTEN QUESTION:")
    try: return invoke_text(llm, prompt)
    except Exception: return question

# --------------------------- PDF ingestion / deletion ---------------------------
def process_pdf(upload, store):
    raw = upload.getvalue()
    if not raw: raise ValueError("The uploaded file is empty.")
    if len(raw) > MAX_PDF_BYTES: raise ValueError("PDF exceeds the 50 MB upload limit.")
    try:
        reader = PdfReader(BytesIO(raw))
        if reader.is_encrypted: raise ValueError("This PDF is password-protected. Upload an unlocked PDF.")
        if len(reader.pages) == 0: raise ValueError("The PDF contains no pages.")
    except ValueError: raise
    except Exception as e: raise ValueError("This PDF is damaged or unreadable.") from e

    did = str(uuid.uuid4())
    safe_name = filename_safe(upload.name)
    stored_path = UPLOAD_DIR / f"{did}_{safe_name}.pdf"
    temp_path = UPLOAD_DIR / f".{did}.processing.pdf"
    try:
        temp_path.write_bytes(raw)
        pages = PyPDFLoader(str(temp_path)).load()
        if not pages: raise ValueError("No readable pages were extracted from this PDF.")
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(pages)
        chunks = [c for c in chunks if c.page_content and c.page_content.strip()]
        if not chunks: raise ValueError("No extractable text was found. Scanned/image-only PDFs need OCR.")
        for index, chunk in enumerate(chunks):
            chunk.metadata.update({"document_id": did, "source": upload.name, "chunk_index": index})
        # Save the original only after extraction succeeds; clean it up if indexing fails.
        store.add_documents(chunks)
        os.replace(temp_path, stored_path)
        return {"id": did, "name": upload.name, "pages": len(pages), "chunks": len(chunks),
                "file_path": str(stored_path)}
    except Exception:
        if temp_path.exists(): temp_path.unlink()
        if stored_path.exists(): stored_path.unlink()
        # A failed add_documents may be partial; best-effort remove this unique document ID.
        try: store.delete(where={"document_id": did})
        except Exception: pass
        raise

def clear_document_state(did):
    for key in ("document_summaries", "document_study_notes", "document_quizzes", "quiz_submitted",
                "document_flashcards", "flashcard_index", "flashcard_revealed", "flashcard_ratings",
                "flashcard_review_mode"):
        st.session_state[key].pop(did, None)
    for key in list(st.session_state.keys()):
        if str(key).startswith((f"quiz_{did}_", f"flashcard_mode_{did}")):
            st.session_state.pop(key, None)

def delete_document(did, store):
    info = st.session_state.documents.get(did, {})
    store.delete(where={"document_id": did})
    path = info.get("file_path")
    if path:
        try:
            candidate = Path(path).resolve()
            if UPLOAD_DIR.resolve() in candidate.parents and candidate.is_file(): candidate.unlink()
        except OSError: pass
    docs = dict(st.session_state.documents); docs.pop(did, None)
    save_documents(docs); st.session_state.documents = docs
    st.session_state.active_document_id = next(iter(docs), None)
    st.session_state.messages = []; st.session_state.multi_document_ids = []
    clear_document_state(did); activity(f"Deleted PDF: {info.get('name','Unknown PDF')}")

# --------------------------- RAG retrieval and answer generation ---------------------------
def retrieve_for_ids(question, ids, store, k=6):
    if not ids: return []
    where = {"document_id": ids[0]} if len(ids) == 1 else {"document_id": {"$in": ids}}
    retriever = store.as_retriever(search_type="mmr", search_kwargs={
        "k": k, "fetch_k": max(25, k * 4), "lambda_mult": 0.5, "filter": where})
    try: return retriever.invoke(question)
    except Exception:
        # Compatibility fallback for Chroma versions that reject $in filters.
        found = store.similarity_search(question, k=40)
        return [d for d in found if (d.metadata or {}).get("document_id") in set(ids)][:k]

def generate_answer(question, ids, registry, store, llm, history=None):
    history = history or []
    search_q = rewrite_question(question, history, llm)
    docs = retrieve_for_ids(search_q, ids, store)
    docs = [d for d in docs if (d.metadata or {}).get("document_id") in registry]
    if not docs: return "I couldn't find relevant information in the selected PDF(s).", []
    contexts, sources = [], []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}; did = meta.get("document_id"); name = registry.get(did, {}).get("name", "Unknown PDF")
        page = page_number(meta); sid = f"Source {i}"
        contexts.append(f"[{sid}] [PDF: {name}] [PDF Page: {page}]\n{doc.page_content}")
        sources.append({"source_id": sid, "filename": name, "page": page, "content": doc.page_content})
    transcript = "\n".join(f"{m.get('role','').upper()}: {m.get('content','')}" for m in history[-8:]
                           if m.get("role") in ("user", "assistant"))
    prompt = f"""You are an AI PDF Study Assistant. Answer using ONLY the retrieved PDF context.
Rules: do not invent facts; if the answer is not supported, say you could not find it in the selected PDF(s);
use history only to resolve follow-up references, never as evidence; explain simply; cite supporting claims
with the supplied [Source N] IDs; never invent source IDs. Clearly distinguish information from different PDFs.

CONVERSATION HISTORY:\n{transcript}
\nRETRIEVED PDF CONTEXT:\n{'\n\n'.join(contexts)}
\nQUESTION: {question}\nANSWER:"""
    answer = invoke_text(llm, prompt)
    return answer, sources

# --------------------------- Search across PDFs ---------------------------
def search_all_pdfs(query, store, registry, limit=12):
    if not query.strip(): return []
    results = store.similarity_search_with_score(query, k=max(limit * 3, 30))
    output = []
    for doc, score in results:
        meta = doc.metadata or {}; did = meta.get("document_id")
        if did not in registry: continue
        output.append({"name": registry[did].get("name", "Unknown PDF"), "page": page_number(meta),
                       "text": doc.page_content, "score": float(score) if score is not None else None})
        if len(output) >= limit: break
    return output

# --------------------------- Summary, notes, quiz, flashcards ---------------------------
def get_document_chunks(did, store):
    data = store.get(where={"document_id": did}, include=["documents", "metadatas"])
    pairs = []
    for content, meta in zip(data.get("documents") or [], data.get("metadatas") or []):
        if content and content.strip(): pairs.append({"page": page_number(meta or {}), "content": content,
                                                       "chunk_index": (meta or {}).get("chunk_index", 0)})
    pairs.sort(key=lambda x: (x["page"] if isinstance(x["page"], int) else 999999, x["chunk_index"]))
    return pairs

def summarize_document(doc_info, store, llm):
    chunks = get_document_chunks(doc_info["id"], store)
    if not chunks: raise ValueError("No indexed text was found for this PDF.")
    partial = []
    for start in range(0, len(chunks), 3):
        batch = chunks[start:start+3]
        source = "\n\n".join(f"[PDF Page {x['page']}]\n{x['content']}" for x in batch)
        partial.append(invoke_text(llm, f"Summarize this PDF section for a student. Use only the text; preserve concepts, definitions, steps and examples; simple language; no invented facts.\n\n{source}"))
    return invoke_text(llm, "Combine the following section summaries into a clear study summary with headings and revision points. Do not add facts.\n\n" + "\n\n".join(partial))

def generate_study_notes(doc_info, store, llm, summary=None):
    if summary: source = summary
    else:
        chunks = get_document_chunks(doc_info["id"], store)
        if not chunks: raise ValueError("No indexed text was found.")
        parts = []
        for start in range(0, len(chunks), 4):
            batch = chunks[start:start+4]
            context = "\n\n".join(f"[PDF Page {x['page']}]\n{x['content']}" for x in batch)
            parts.append(invoke_text(llm, "Create concise study notes from ONLY this PDF text. Capture concepts, definitions, steps, formulas and examples.\n\n" + context))
        source = "\n\n".join(parts)
    prompt = f"Create organized revision notes for {doc_info['name']} using ONLY this source. Sections: Overview; Important Topics; Definitions; Processes/Formulas; Examples; Quick Revision. Use simple language and Markdown.\n\n{source}"
    return invoke_text(llm, prompt)

def source_for_study_artifact(doc_info, store, summary=None, notes=None):
    if notes: return notes[:12000]
    if summary: return summary[:12000]
    chunks = get_document_chunks(doc_info["id"], store)
    if not chunks: raise ValueError("No indexed text was found.")
    if len(chunks) > 8:
        chunks = [chunks[round(i*(len(chunks)-1)/7)] for i in range(8)]
    return "\n\n".join(f"[PDF Page {x['page']}]\n{x['content'][:1200]}" for x in chunks)[:12000]

def parse_json_response(raw, key):
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match: raise ValueError("The AI did not return valid JSON. Please generate again.")
    try: data = json.loads(match.group(0))
    except json.JSONDecodeError as e: raise ValueError("The AI returned malformed JSON. Please generate again.") from e
    items = data.get(key) if isinstance(data, dict) else None
    if not isinstance(items, list): raise ValueError("The AI response did not contain the expected items.")
    return items

def generate_quiz(doc_info, store, llm, difficulty="Medium", count=5, summary=None, notes=None):
    source = source_for_study_artifact(doc_info, store, summary, notes)
    prompt = f'''Create exactly {count} {difficulty}-difficulty multiple-choice questions using ONLY this source.
Return ONLY JSON: {{"questions":[{{"question":"...","options":{{"A":"...","B":"...","C":"...","D":"..."}},"correct_answer":"A","explanation":"..."}}]}}
Each question has four distinct options and one correct answer.\nSOURCE:\n{source}'''
    items = parse_json_response(invoke_text(llm, prompt), "questions"); cleaned = []
    for item in items[:count]:
        if not isinstance(item, dict): continue
        opts = item.get("options", {}); correct = str(item.get("correct_answer", "")).upper().strip()
        if not str(item.get("question", "")).strip() or not isinstance(opts, dict) or correct not in "ABCD": continue
        normalized = {x: str(opts.get(x, "")).strip() for x in "ABCD"}
        if all(normalized.values()) and len(set(normalized.values())) == 4:
            cleaned.append({"question": str(item["question"]).strip(), "options": normalized,
                            "correct_answer": correct, "explanation": str(item.get("explanation", "")).strip()})
    if not cleaned: raise ValueError("No complete quiz questions were returned.")
    return cleaned

def generate_flashcards(doc_info, store, llm, difficulty="Medium", count=5, summary=None, notes=None):
    source = source_for_study_artifact(doc_info, store, summary, notes)
    prompt = f'''Create exactly {count} {difficulty}-difficulty flashcards from ONLY this source.
Return ONLY JSON: {{"flashcards":[{{"front":"Question or term","back":"Concise supported answer"}}]}}
Avoid duplicates.\nSOURCE:\n{source}'''
    items = parse_json_response(invoke_text(llm, prompt), "flashcards"); cards = []
    for item in items[:count]:
        if isinstance(item, dict):
            front, back = str(item.get("front", "")).strip(), str(item.get("back", "")).strip()
            if front and back: cards.append({"front": front, "back": back})
    if not cards: raise ValueError("No complete flashcards were returned.")
    return cards

# --------------------------- Export helpers ---------------------------
def create_text_pdf(text, document_name, title="Study Material"):
    buffer = BytesIO(); pdf = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=.7*inch,
        leftMargin=.7*inch, topMargin=.7*inch, bottomMargin=.7*inch, title=title,
        author="AI PDF Study Assistant")
    styles = getSampleStyleSheet(); body = ParagraphStyle("BodyCustom", parent=styles["BodyText"], fontSize=9.5, leading=14, spaceAfter=6)
    story = [Paragraph("AI PDF Study Assistant", ParagraphStyle("MainTitle", parent=styles["Title"], alignment=TA_CENTER)),
             Paragraph(escape(title), styles["Heading1"]), Paragraph(f"Document: {escape(document_name)}", styles["Heading2"]), Spacer(1, 10)]
    for raw in text.splitlines():
        line = raw.strip()
        if not line: story.append(Spacer(1, 5))
        elif line.startswith("### "): story.append(Paragraph(escape(line[4:]), styles["Heading3"]))
        elif line.startswith("## "): story.append(Paragraph(escape(line[3:]), styles["Heading2"]))
        elif line.startswith("# "): story.append(Paragraph(escape(line[2:]), styles["Heading1"]))
        elif line.startswith(("- ", "* ")): story.append(Paragraph("&#8226; " + escape(line[2:]), body))
        else: story.append(Paragraph(escape(line), body))
    pdf.build(story); return buffer.getvalue()

def quiz_text(questions, name, difficulty):
    lines = ["AI PDF STUDY ASSISTANT — QUIZ", f"PDF: {name}", f"Difficulty: {difficulty}", ""]
    for i, q in enumerate(questions, 1):
        lines.append(f"{i}. {q['question']}")
        lines += [f"   {x}. {q['options'][x]}" for x in "ABCD"]; lines.append("")
    lines += ["ANSWER KEY", ""]
    for i, q in enumerate(questions, 1):
        a = q["correct_answer"]; lines.append(f"{i}. {a} — {q['options'][a]}")
        if q.get("explanation"): lines.append("   Explanation: " + q["explanation"])
    return "\n".join(lines)

def flashcard_text(cards, name, difficulty):
    lines = ["AI PDF STUDY ASSISTANT — FLASHCARDS", f"PDF: {name}", f"Difficulty: {difficulty}", ""]
    for i, card in enumerate(cards, 1): lines += [f"CARD {i}", "Q: " + card["front"], "A: " + card["back"], ""]
    return "\n".join(lines)

def chat_text(messages, name):
    lines = ["AI PDF STUDY ASSISTANT — CHAT HISTORY", f"PDF scope: {name}", ""]
    for m in messages:
        lines += [m.get("role", "").upper(), str(m.get("content", "")), ""]
        for s in m.get("sources", []): lines.append(f"- {s.get('source_id')}: {s.get('filename')}, page {s.get('page')}")
    return "\n".join(lines)

def build_study_zip(doc_info, summary, notes, quiz, cards):
    mem = BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        if summary: z.writestr("summary.pdf", create_text_pdf(summary, doc_info["name"], "PDF Summary"))
        if notes: z.writestr("study_notes.pdf", create_text_pdf(notes, doc_info["name"], "Study Notes"))
        if quiz: 
            qtxt = quiz_text(quiz["questions"], doc_info["name"], quiz["difficulty"])
            z.writestr("quiz_and_answer_key.txt", qtxt); z.writestr("quiz_and_answer_key.pdf", create_text_pdf(qtxt, doc_info["name"], "Quiz and Answer Key"))
        if cards:
            ctxt = flashcard_text(cards["cards"], doc_info["name"], cards["difficulty"])
            z.writestr("flashcards.txt", ctxt); z.writestr("flashcards.pdf", create_text_pdf(ctxt, doc_info["name"], "Flashcards"))
    mem.seek(0); return mem.getvalue()

# --------------------------- UI helpers ---------------------------
def render_sources(sources):
    if sources:
        with st.expander("📚 View PDF Sources"):
            for s in sources:
                st.markdown(f"**{s['source_id']} — {s['filename']} — Page {s['page']}**")
                st.write(s["content"]); st.divider()

def render_pdf_viewer(doc_info):
    path = doc_info.get("file_path")
    if not path or not Path(path).is_file():
        st.info("This PDF was uploaded before the PDF viewer was added. Re-upload it to enable in-app viewing.")
        return
    try:
        resolved = Path(path).resolve()
        if UPLOAD_DIR.resolve() not in resolved.parents: raise ValueError("Invalid stored PDF path.")
        raw = resolved.read_bytes(); encoded = base64.b64encode(raw).decode("ascii")
        page = st.number_input("Go to PDF page", min_value=1, max_value=max(1, int(doc_info.get("pages", 1))), value=1, step=1, key=f"viewer_page_{doc_info['id']}")
        st.caption(f"Viewing page {page} of {doc_info.get('pages', '?')}")
        st.components.v1.html(f'''<iframe src="data:application/pdf;base64,{encoded}#page={page}&view=FitH" width="100%" height="760" style="border:1px solid #64748b;border-radius:10px"></iframe>''', height=780, scrolling=False)
    except Exception as e: st.error(f"Could not display this PDF: {e}")

# --------------------------- Initialize backend ---------------------------
try:
    vector_store, llm = initialize_rag()
except Exception as error:
    st.error(f"Could not initialize the AI system: {error}")
    st.stop()

# --------------------------- Sidebar ---------------------------
with st.sidebar:
    st.title("📚 PDF Study Assistant"); st.caption("Upload, manage and study your documents."); st.divider()
    st.subheader("📤 Upload PDFs")
    uploads = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True, key="pdf_uploads")
    if st.button("⚡ Process PDFs", use_container_width=True, disabled=not uploads):
        for upload in uploads:
            try:
                with st.spinner(f"Processing {upload.name}..."):
                    info = process_pdf(upload, vector_store)
                    docs = dict(st.session_state.documents); docs[info["id"]] = info
                    save_documents(docs); st.session_state.documents = docs
                    if not st.session_state.active_document_id: st.session_state.active_document_id = info["id"]
                    activity(f"Uploaded PDF: {info['name']}")
                st.success(f"{info['name']}: {info['pages']} pages, {info['chunks']} chunks")
            except Exception as e: st.error(f"Could not process {upload.name}: {e}")
    st.divider(); st.subheader("📂 Your Documents")
    docs = st.session_state.documents
    if docs:
        ids = list(docs)
        if st.session_state.active_document_id not in ids: st.session_state.active_document_id = ids[0]
        selected = st.selectbox("Select a PDF", ids, index=ids.index(st.session_state.active_document_id),
                                format_func=lambda x: docs[x].get("name", "Unnamed PDF"), key="active_doc_select")
        if selected != st.session_state.active_document_id:
            st.session_state.active_document_id = selected; st.session_state.messages = []; st.rerun()
        active = docs[st.session_state.active_document_id]
        st.success("Current document loaded")
        st.write(f"**Name:** {active.get('name','Unknown')}"); st.write(f"**Pages:** {active.get('pages',0)} · **Chunks:** {active.get('chunks',0)}")
        did = active["id"]
        with st.expander("📝 Generate summary"):
            if st.button("Generate PDF Summary", key="make_summary", use_container_width=True):
                try:
                    with st.spinner("Generating summary..."):
                        st.session_state.document_summaries[did] = summarize_document(active, vector_store, llm)
                    activity(f"Generated summary: {active['name']}"); st.success("Summary generated.")
                except Exception as e: st.error(f"Summary failed: {e}")
        with st.expander("📚 Generate study notes"):
            if st.button("Generate Study Notes", key="make_notes", use_container_width=True):
                try:
                    with st.spinner("Creating notes..."):
                        st.session_state.document_study_notes[did] = generate_study_notes(active, vector_store, llm, st.session_state.document_summaries.get(did))
                    activity(f"Generated study notes: {active['name']}"); st.success("Study notes generated.")
                except Exception as e: st.error(f"Study notes failed: {e}")
        with st.expander("🧠 Quiz generator"):
            qdiff = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1, key="qdiff")
            qcount = st.selectbox("Questions", [5, 10], key="qcount")
            if st.button("Generate Quiz", key="make_quiz", use_container_width=True):
                try:
                    with st.spinner("Generating quiz..."):
                        qs = generate_quiz(active, vector_store, llm, qdiff, qcount,
                            st.session_state.document_summaries.get(did), st.session_state.document_study_notes.get(did))
                    st.session_state.document_quizzes[did] = {"difficulty": qdiff, "questions": qs}; st.session_state.quiz_submitted[did] = False
                    for i in range(20): st.session_state.pop(f"quiz_{did}_{i}", None)
                    activity(f"Generated quiz: {active['name']}"); st.success("Quiz generated.")
                except Exception as e: st.error(f"Quiz failed: {e}")
        with st.expander("🗂️ Flashcard generator"):
            fdiff = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"], index=1, key="fdiff")
            fcount = st.selectbox("Flashcards", [5, 10], key="fcount")
            if st.button("Generate Flashcards", key="make_cards", use_container_width=True):
                try:
                    with st.spinner("Generating flashcards..."):
                        cards = generate_flashcards(active, vector_store, llm, fdiff, fcount,
                            st.session_state.document_summaries.get(did), st.session_state.document_study_notes.get(did))
                    st.session_state.document_flashcards[did] = {"difficulty": fdiff, "cards": cards}
                    st.session_state.flashcard_index[did] = 0; st.session_state.flashcard_revealed[did] = False
                    st.session_state.flashcard_ratings[did] = {}; st.session_state.flashcard_review_mode[did] = "All Cards"
                    activity(f"Generated flashcards: {active['name']}"); st.success("Flashcards generated.")
                except Exception as e: st.error(f"Flashcards failed: {e}")
        with st.expander("🗑️ Delete PDF"):
            confirm = st.checkbox("I confirm deletion of this PDF", key="confirm_delete_pdf")
            if st.button("Delete Selected PDF", disabled=not confirm, use_container_width=True):
                try: delete_document(did, vector_store); st.success("PDF deleted."); st.rerun()
                except Exception as e: st.error(f"Deletion failed: {e}")
    else:
        st.info("Upload a PDF to get started.")
    st.divider(); st.subheader("⚙️ Technology")
    st.markdown("- 🤖 Embeddings: MiniLM\n- 🗄️ Vector DB: ChromaDB\n- ✨ LLM: Groq\n- 🔗 Framework: LangChain\n- 🖥️ UI: Streamlit")
    if st.button("🧹 Clear Chat", use_container_width=True): st.session_state.messages = []; st.rerun()

# --------------------------- Main dashboard ---------------------------
st.title("🤖 AI PDF Study Assistant")
st.caption("Search, chat, summarize and revise your PDF library.")
active = st.session_state.documents.get(st.session_state.active_document_id)
all_docs = st.session_state.documents

# Dashboard metrics remain visible at the top.
total_pages = sum(int(d.get("pages", 0)) for d in all_docs.values())
total_chunks = sum(int(d.get("chunks", 0)) for d in all_docs.values())
total_quizzes = len(st.session_state.document_quizzes)
total_cards = sum(len(x.get("cards", [])) for x in st.session_state.document_flashcards.values())
reviewed = sum(len(x) for x in st.session_state.flashcard_ratings.values())
st.header("📊 Dashboard Overview")
a, b, c, d, e = st.columns(5)
a.metric("PDFs", len(all_docs)); b.metric("Pages", total_pages); c.metric("Chunks", total_chunks)
d.metric("Quiz sets", total_quizzes); e.metric("Flashcards", total_cards)
st.progress(min(1.0, reviewed / total_cards) if total_cards else 0.0)
st.caption(f"Flashcards reviewed: {reviewed}/{total_cards}")
if st.session_state.recent_activity:
    with st.expander("🕒 Recent activity"):
        for item in st.session_state.recent_activity[:10]: st.write(f"• {item['activity']} — {item['time']}")

# Seven functional work areas.
tabs = st.tabs(["💬 Chat", "🔎 Search Across PDFs", "📄 PDF Viewer", "📝 Summary & Notes", "🧠 Quiz", "🗂️ Flashcards", "📦 Export Study Pack"])

# --------------------------- Chat across one or many PDFs ---------------------------
with tabs[0]:
    if all_docs:
        scope = st.radio("Chat scope", ["Selected PDF", "Multiple PDFs"], horizontal=True, key="chat_scope_control")
        if scope == "Selected PDF": selected_ids = [st.session_state.active_document_id]
        else:
            chosen = st.multiselect("Choose PDFs for this conversation", list(all_docs),
                default=[x for x in st.session_state.multi_document_ids if x in all_docs],
                format_func=lambda x: all_docs[x].get("name", "Unnamed PDF"), key="multi_pdf_select")
            selected_ids = chosen; st.session_state.multi_document_ids = chosen
        scope_name = ", ".join(all_docs[x].get("name", "") for x in selected_ids) if selected_ids else "No PDFs selected"
        st.caption(f"Current scope: {scope_name}")
        if st.button("Clear conversation", key="clear_main_chat"): st.session_state.messages = []; st.rerun()
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant": render_sources(msg.get("sources", []))
        question = st.chat_input("Ask a question about your selected PDF(s)...", disabled=not selected_ids)
        if question:
            history = list(st.session_state.messages)
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"): st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Retrieving relevant PDF sections..."):
                        answer, sources = generate_answer(question, selected_ids, all_docs, vector_store, llm, history)
                    st.markdown(answer); render_sources(sources)
                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
                except Exception as error:
                    msg = "The answer could not be generated. Check your connection or Groq usage limit, then try again."
                    st.error(f"{msg}\n\nDetails: {error}")
                    st.session_state.messages.append({"role": "assistant", "content": msg, "sources": []})
    else: st.info("Upload and process a PDF using the sidebar to start chatting.")

# --------------------------- Search across all PDFs ---------------------------
with tabs[1]:
    st.subheader("🔎 Search your entire PDF library")
    st.write("Find relevant passages across every indexed PDF, not only the active document.")
    with st.form("global_search_form"):
        query = st.text_input("Search topic or phrase", placeholder="e.g. What is a retriever in RAG?")
        submitted = st.form_submit_button("Search all PDFs", use_container_width=True)
    if submitted:
        if not query.strip(): st.warning("Enter a search term first.")
        else:
            try:
                with st.spinner("Searching all uploaded PDFs..."): results = search_all_pdfs(query, vector_store, all_docs)
                st.session_state["last_global_search"] = {"query": query, "results": results}
            except Exception as error: st.error(f"Search failed: {error}")
    last = st.session_state.get("last_global_search")
    if last:
        st.caption(f"Results for: {last['query']}")
        if not last["results"]: st.info("No matching passages were found in the indexed PDFs.")
        for i, item in enumerate(last["results"], 1):
            with st.expander(f"{i}. {item['name']} — Page {item['page']}", expanded=(i == 1)):
                st.write(item["text"])
                if item["score"] is not None: st.caption(f"Chroma distance: {item['score']:.4f} (lower is generally closer; not a probability).")

# --------------------------- PDF viewer ---------------------------
with tabs[2]:
    st.subheader("📄 PDF Viewer")
    if active: render_pdf_viewer(active)
    else: st.info("Upload a PDF to use the viewer.")

# --------------------------- Summary and notes ---------------------------
with tabs[3]:
    st.subheader("📝 Summary and Study Notes")
    if active:
        summary = st.session_state.document_summaries.get(active["id"])
        notes = st.session_state.document_study_notes.get(active["id"])
        if summary:
            st.markdown("### PDF Summary"); st.markdown(summary)
            st.download_button("Download Summary PDF", create_text_pdf(summary, active["name"], "PDF Summary"),
                file_name=filename_safe(active["name"])+"_summary.pdf", mime="application/pdf", key="summary_pdf_download")
        else: st.info("Generate a summary from the sidebar to see it here.")
        st.divider()
        if notes:
            st.markdown("### Study Notes"); st.markdown(notes)
            st.download_button("Download Study Notes PDF", create_text_pdf(notes, active["name"], "Study Notes"),
                file_name=filename_safe(active["name"])+"_study_notes.pdf", mime="application/pdf", key="notes_pdf_download")
        else: st.info("Generate study notes from the sidebar to see them here.")
    else: st.info("Upload a PDF first.")

# --------------------------- Interactive quiz ---------------------------
with tabs[4]:
    st.subheader("🧠 Interactive Quiz")
    if active and active["id"] in st.session_state.document_quizzes:
        did = active["id"]; data = st.session_state.document_quizzes[did]; questions = data["questions"]
        submitted = st.session_state.quiz_submitted.get(did, False)
        st.caption(f"{data['difficulty']} difficulty · {len(questions)} questions")
        selections = []
        for i, item in enumerate(questions):
            st.markdown(f"**{i+1}. {item['question']}**")
            labels = [f"{x}. {item['options'][x]}" for x in "ABCD"]
            choice = st.radio("Choose an answer", labels, index=None, key=f"quiz_{did}_{i}", disabled=submitted, label_visibility="collapsed")
            selections.append(choice); st.divider()
        if not submitted:
            if st.button("Submit Quiz", key=f"submit_{did}", use_container_width=True):
                if any(x is None for x in selections): st.warning("Please answer every question before submitting.")
                else: st.session_state.quiz_submitted[did] = True; st.rerun()
        else:
            score = 0
            for i, item in enumerate(questions):
                choice = st.session_state.get(f"quiz_{did}_{i}") or ""
                letter = choice[:1]
                correct = letter == item["correct_answer"]
                score += int(correct)
                st.markdown(f"**Question {i+1}: {'✅ Correct' if correct else '❌ Incorrect'}** — Correct answer: {item['correct_answer']}")
                if item.get("explanation"): st.caption(item["explanation"])
            st.success(f"Score: {score}/{len(questions)} ({round(score/len(questions)*100)}%)")
            if st.button("Retake Quiz", key=f"retake_{did}"):
                st.session_state.quiz_submitted[did] = False
                for i in range(len(questions)): st.session_state.pop(f"quiz_{did}_{i}", None)
                st.rerun()
        qtxt = quiz_text(questions, active["name"], data["difficulty"])
        st.download_button("Download Quiz + Answer Key (.txt)", qtxt, file_name=filename_safe(active["name"])+"_quiz.txt", key=f"quiz_txt_{did}")
        st.download_button("Download Quiz + Answer Key (PDF)", create_text_pdf(qtxt, active["name"], "Quiz and Answer Key"),
            file_name=filename_safe(active["name"])+"_quiz.pdf", mime="application/pdf", key=f"quiz_pdf_{did}")
    elif active: st.info("Generate a quiz using the sidebar controls.")
    else: st.info("Upload a PDF first.")

# --------------------------- Flashcards ---------------------------
with tabs[5]:
    st.subheader("🗂️ Flashcard Learning")
    if active and active["id"] in st.session_state.document_flashcards:
        did = active["id"]; data = st.session_state.document_flashcards[did]; cards = data["cards"]
        ratings = st.session_state.flashcard_ratings.setdefault(did, {})
        mode = st.selectbox("Review mode", ["All Cards", "Hard Cards Only", "Unreviewed Cards"], key=f"review_mode_{did}")
        visible = list(range(len(cards))) if mode == "All Cards" else ([i for i in range(len(cards)) if ratings.get(str(i)) == "Hard"] if mode == "Hard Cards Only" else [i for i in range(len(cards)) if str(i) not in ratings])
        cols = st.columns(5)
        cols[0].metric("Reviewed", f"{len(ratings)}/{len(cards)}")
        for col, rating in zip(cols[1:], ["Easy", "Medium", "Hard", "Remaining"]):
            val = max(0, len(cards)-len(ratings)) if rating == "Remaining" else sum(x == rating for x in ratings.values())
            col.metric(rating, val)
        if not visible: st.info("No cards match this review mode.")
        else:
            pos = min(st.session_state.flashcard_index.get(did, 0), len(visible)-1); idx = visible[pos]; card = cards[idx]
            revealed = st.session_state.flashcard_revealed.get(did, False)
            st.progress((pos+1)/len(visible)); st.caption(f"Card {pos+1} of {len(visible)}")
            content = card["back"] if revealed else card["front"]
            st.markdown(f"<div style='background:#172554;color:white;padding:35px;border-radius:14px;text-align:center;font-size:22px'><b>{'ANSWER' if revealed else 'QUESTION'}</b><br><br>{html.escape(content)}</div>", unsafe_allow_html=True)
            if st.button("Hide Answer" if revealed else "Show Answer", key=f"reveal_{did}", use_container_width=True): st.session_state.flashcard_revealed[did] = not revealed; st.rerun()
            st.write("**How well did you know this?**")
            rate_cols = st.columns(3)
            for col, rating in zip(rate_cols, ["Easy", "Medium", "Hard"]):
                if col.button(rating, key=f"rating_{did}_{idx}_{rating}", use_container_width=True):
                    ratings[str(idx)] = rating; st.session_state.flashcard_ratings[did] = ratings
                    st.session_state.flashcard_revealed[did] = False; st.rerun()
            nav = st.columns(2)
            if nav[0].button("⬅ Previous", disabled=pos == 0, key=f"prev_{did}", use_container_width=True): st.session_state.flashcard_index[did] = pos-1; st.session_state.flashcard_revealed[did] = False; st.rerun()
            if nav[1].button("Next ➡", disabled=pos >= len(visible)-1, key=f"next_{did}", use_container_width=True): st.session_state.flashcard_index[did] = pos+1; st.session_state.flashcard_revealed[did] = False; st.rerun()
        c1, c2 = st.columns(2)
        if c1.button("Reset Progress", key=f"reset_{did}"):
            st.session_state.flashcard_ratings[did] = {}; st.session_state.flashcard_index[did] = 0; st.session_state.flashcard_revealed[did] = False; st.rerun()
        ctxt = flashcard_text(cards, active["name"], data["difficulty"])
        c2.download_button("Download Flashcards (.txt)", ctxt, file_name=filename_safe(active["name"])+"_flashcards.txt", key=f"cards_txt_{did}")
        st.download_button("Download Flashcards (PDF)", create_text_pdf(ctxt, active["name"], "Flashcards"), file_name=filename_safe(active["name"])+"_flashcards.pdf", mime="application/pdf", key=f"cards_pdf_{did}")
    elif active: st.info("Generate flashcards using the sidebar controls.")
    else: st.info("Upload a PDF first.")

# --------------------------- Export study pack ---------------------------
with tabs[6]:
    st.subheader("📦 Export Study Materials")
    if active:
        did = active["id"]; summary = st.session_state.document_summaries.get(did); notes = st.session_state.document_study_notes.get(did)
        quiz = st.session_state.document_quizzes.get(did); cards = st.session_state.document_flashcards.get(did)
        st.write("The ZIP contains whichever materials have already been generated for the active PDF.")
        if not any([summary, notes, quiz, cards]): st.info("Generate a summary, notes, quiz or flashcards first.")
        else:
            pack = build_study_zip(active, summary, notes, quiz, cards)
            st.download_button("📥 Download Complete Study Pack (.zip)", pack,
                file_name=filename_safe(active["name"])+"_study_pack.zip", mime="application/zip", use_container_width=True)
        if st.session_state.messages:
            transcript = chat_text(st.session_state.messages, active["name"])
            st.download_button("Download Chat History (.txt)", transcript, file_name=filename_safe(active["name"])+"_chat_history.txt", key="chat_export_txt")
    else: st.info("Upload a PDF first.")

# --------------------------- End ---------------------------
st.divider()
st.caption("AI PDF Study Assistant · Local embeddings + ChromaDB + Groq · Verify important answers against the cited PDF pages.")
