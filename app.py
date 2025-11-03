# app.py
import os
import streamlit as st
import nltk
from PyPDF2 import PdfReader
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np

# ---------- Basic setup ----------
nltk.download("punkt", quiet=True)

st.set_page_config(page_title="PDF Q/A — Multi Chunking", layout="wide")
st.title("PDF Q/A — Multi-Chunking Techniques")

# ---------- Config / PDF paths ----------
# Put your PDFs next to this script (or edit the paths below)
AGENTIC_PDF = "NFHS-5_Phase-II_0.pdf"         # used for most pages
RECURSIVE_PDF = "NFHS-5_Phase-II_0.pdf"         # used for recursive-chunk page

GEMINI_MODEL = "gemini-2.5-flash-lite"

# ---------- Sidebar / Navigation ----------
st.sidebar.header("Settings")
page = st.sidebar.selectbox(
    "Choose page",
    [
        "Agentic Chunking (Samplechatbot2)",
        "Sentence-based Chunking",
        "Overlapping Chunking",
        "Fixed-size Chunking",
        "Recursive Chunking",
        "Direct Gemini PDF Q/A (no chunks)"
    ],
)
st.sidebar.markdown("---")
api_key = st.sidebar.text_input("Gemini API Key", type="password", help="Enter your Gemini / Google API key.")
if api_key:
    try:
        genai.configure(api_key=api_key)
    except Exception:
        # genai.configure may throw if incorrect env; we'll handle at call time
        pass

st.sidebar.markdown("**Local PDF files used (edit paths in app.py if needed):**")
st.sidebar.text(AGENTIC_PDF)
st.sidebar.text(RECURSIVE_PDF)

# ---------- Helpers ----------
def read_pdf_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    try:
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            txt = page.extract_text()
            if txt:
                text += txt + "\n\n"
        return text.strip()
    except Exception as e:
        return ""

def read_pdf_bytes(path: str) -> bytes | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            return f.read()
    except Exception:
        return None

def safe_genai_generate(prompt_or_inputs):
    """
    Wrapper around google.generativeai's model generate call.
    Accepts either a single prompt string, or a list like [question, pdf_data].
    Returns the textual content or an informative message on failure.
    """
    if not api_key:
        return "Gemini API key not provided in the sidebar."
    try:
        model = genai.GenerativeModel(GEMINI_MODEL)
    except Exception as e:
        return f"Could not initialize Gemini model client (google.generativeai). Error: {e}"
    try:
        resp = model.generate_content(prompt_or_inputs)
        # older/newer versions expose .text or .output_text — try to return a useful string
        text = getattr(resp, "text", None) or getattr(resp, "output_text", None) or str(resp)
        return text
    except Exception as e:
        return f"Gemini generation failed: {e}"

def simple_recursive_chunk(text: str, chunk_size: int = 1000, overlap: int = 100):
    chunks = []
    if not text:
        return chunks
    start = 0
    step = chunk_size - overlap if chunk_size > overlap else chunk_size
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += step
        if end >= len(text):
            break
    return [c for c in chunks if c]

# ---------- Page: Agentic Chunking ----------
if page == "Agentic Chunking (Samplechatbot2)":
    st.header("Agentic Chunking — Gemini-driven chunk boundaries (Samplechatbot2 flow)")
    st.info("This page uses your local PDF: " + AGENTIC_PDF)

    text = read_pdf_text(AGENTIC_PDF)
    if not text:
        st.error(f"PDF not found or no text extracted: {AGENTIC_PDF}")
    else:
        st.success("PDF loaded — extracting agentic chunks via Gemini (this uses a prompt to split into chunks).")
        if st.button("Run Agentic Chunking"):
            # Prompt Gemini to split into chunks using the same idea as your repo
            prompt = (
                "Split the following text into meaningful, self-contained sections "
                "(each about 500–1000 words) based on topic or logical boundaries. "
                "Return each chunk separated by a line containing only '---CHUNK---'.\n\n"
                f"{text}"
            )
            out = safe_genai_generate(prompt)
            if out.startswith("Gemini"):
                st.error(out)
            else:
                # attempt parse
                chunks = [c.strip() for c in out.split("---CHUNK---") if c.strip()]
                st.write(f"Generated {len(chunks)} chunks (first 5 shown):")
                for i, c in enumerate(chunks[:5], 1):
                    st.markdown(f"**Chunk {i}:**")
                    st.write(c[:800] + ("..." if len(c) > 800 else ""))

                question = st.text_input("Ask a question (uses agentic selection):")
                if st.button("Get Answer (Agentic)"):
                    if not question.strip():
                        st.warning("Type a question first.")
                    else:
                        # heuristic selection: find chunks containing query words, else top 3
                        relevant = [c for c in chunks if any(w.lower() in c.lower() for w in question.split())]
                        if not relevant:
                            relevant = chunks[:3]
                        context = "\n\n".join(relevant[:5])
                        prompt_ans = f"You are a helpful assistant. Use only the context to answer the question.\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"
                        ans = safe_genai_generate(prompt_ans)
                        st.subheader("Answer (Agentic):")
                        st.write(ans)

# ---------- Page: Sentence-based Chunking ----------
elif page == "Sentence-based Chunking":
    st.header("Sentence-based Chunking (fixed # sentences per chunk)")
    st.info("This page uses your local PDF: " + AGENTIC_PDF)
    text = read_pdf_text(AGENTIC_PDF)
    if not text:
        st.error(f"PDF not found or empty: {AGENTIC_PDF}")
    else:
        sentences = nltk.sent_tokenize(text)
        chunk_size = st.slider("Sentences per chunk", 4, 20, 10)
        chunks = [" ".join(sentences[i : i + chunk_size]) for i in range(0, len(sentences), chunk_size)]
        st.success(f"Created {len(chunks)} sentence-based chunks.")
        if st.checkbox("Show first 6 chunks"):
            for i, c in enumerate(chunks[:6], 1):
                st.write(f"Chunk {i}: {c[:400]}{'...' if len(c) > 400 else ''}")

        question = st.text_input("Ask a question (sentence-chunk page):")
        if st.button("Get Answer (Sentence)"):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                # simple lexical overlap scoring (as in your repo)
                best_chunk = max(chunks, key=lambda c: sum(w.lower() in c.lower() for w in question.split()))
                prompt = f"Answer using only the context below. If answer not in context, say 'I don't know from the document.'\n\nContext:\n{best_chunk}\n\nQuestion: {question}\nAnswer:"
                ans = safe_genai_generate(prompt)
                st.subheader("Answer (Sentence-chunk):")
                st.write(ans)

# ---------- Page: Overlapping Chunking ----------
elif page == "Overlapping Chunking":
    st.header("Overlapping Chunking (sliding window) — TF-IDF retrieval")
    st.info("This page uses your local PDF: " + AGENTIC_PDF)
    text = read_pdf_text(AGENTIC_PDF)
    if not text:
        st.error(f"PDF not found or empty: {AGENTIC_PDF}")
    else:
        chunk_size = st.number_input("Chunk size (chars)", value=500, step=100, min_value=100)
        overlap = st.number_input("Overlap (chars)", value=100, step=50, min_value=0)
        # build overlapping chunks
        chunks = []
        start = 0
        step = chunk_size - overlap if chunk_size > overlap else chunk_size
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end].strip())
            start += step
            if end >= len(text):
                break

        st.success(f"Created {len(chunks)} overlapping chunks.")
        question = st.text_input("Ask a question (overlapping):")
        if st.button("Get Answer (Overlap)"):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                try:
                    vect = TfidfVectorizer().fit_transform(chunks + [question])
                    sims = cosine_similarity(vect[-1], vect[:-1]).flatten()
                    best_idx = int(np.argmax(sims))
                    best_chunk = chunks[best_idx]
                    # reply with best chunk as the "answer" (as in your repo) or call Gemini to summarize
                    prompt = f"Answer using only the context below. If not present, say 'I don't know from the document.'\n\nContext:\n{best_chunk}\n\nQuestion: {question}\nAnswer:"
                    ans = safe_genai_generate(prompt)
                    st.subheader("Answer (Overlap):")
                    st.write(ans)
                except Exception as e:
                    st.error(f"Retrieval failed: {e}")

# ---------- Page: Fixed-size Chunking ----------
elif page == "Fixed-size Chunking":
    st.header("Fixed-size Chunking (split by characters)")
    st.info("Uses local PDF: " + AGENTIC_PDF)
    text = read_pdf_text(AGENTIC_PDF)
    if not text:
        st.error(f"PDF not found or empty: {AGENTIC_PDF}")
    else:
        chunk_size = st.slider("Chunk size (chars)", 200, 5000, 1000, step=100)
        chunks = [text[i : i + chunk_size].strip() for i in range(0, len(text), chunk_size)]
        st.success(f"{len(chunks)} fixed chunks created.")
        question = st.text_input("Ask a question (fixed):")
        if st.button("Get Answer (Fixed)"):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                best_chunk = max(chunks, key=lambda c: sum(w.lower() in c.lower() for w in question.split()))
                prompt = f"Answer using only the context below. If not present, say 'I don't know from the document.'\n\nContext:\n{best_chunk}\n\nQuestion: {question}\nAnswer:"
                ans = safe_genai_generate(prompt)
                st.subheader("Answer (Fixed):")
                st.write(ans)

# ---------- Page: Recursive Chunking ----------
elif page == "Recursive Chunking":
    st.header("Recursive-style Chunking (simple local splitter) — no LangChain")
    st.info("This page uses local PDF: " + RECURSIVE_PDF)
    text = read_pdf_text(RECURSIVE_PDF)
    if not text:
        st.error(f"PDF not found or empty: {RECURSIVE_PDF}")
    else:
        chunk_size = st.number_input("Chunk size (chars)", value=1000, min_value=200, step=100)
        overlap = st.number_input("Overlap (chars)", value=100, min_value=0, step=50)
        chunks = simple_recursive_chunk(text, chunk_size=int(chunk_size), overlap=int(overlap))
        st.success(f"Created {len(chunks)} recursive-style chunks.")
        # embed once (small models, careful with memory)
        if st.checkbox("Embed chunks for similarity search (may take a moment)", value=False):
            try:
                embed_model = SentenceTransformer("all-MiniLM-L6-v2")
                embeddings = embed_model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)
            except Exception as e:
                st.error(f"Embedding failed: {e}")
                embeddings = None
        else:
            embeddings = None

        question = st.text_input("Ask a question (recursive):")
        if st.button("Get Answer (Recursive)"):
            if not question.strip():
                st.warning("Please enter a question.")
            else:
                if embeddings is None:
                    # fallback: lexical matching
                    best_chunk = max(chunks, key=lambda c: sum(w.lower() in c.lower() for w in question.split()))
                    prompt = f"Answer using only the context below. If not present, say 'I don't know from the document.'\n\nContext:\n{best_chunk}\n\nQuestion: {question}\nAnswer:"
                    ans = safe_genai_generate(prompt)
                else:
                    try:
                        qvec = embed_model.encode([question], convert_to_numpy=True)
                        # cosine similarity
                        from sklearn.preprocessing import normalize
                        sims = (embeddings @ qvec[0]) / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(qvec[0]) + 1e-8)
                        top_idx = int(np.argmax(sims))
                        context = chunks[top_idx]
                        prompt = f"Answer using only the context below. If not present, say 'I don't know from the document.'\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
                        ans = safe_genai_generate(prompt)
                    except Exception as e:
                        ans = f"Embedding search failed: {e}"
                st.subheader("Answer (Recursive):")
                st.write(ans)

# ---------- Page: Direct Gemini PDF Q/A ----------
elif page == "Direct Gemini PDF Q/A (no chunks)":
    st.header("Direct Gemini PDF Q/A (send PDF to Gemini)")
    st.info("This sends the PDF bytes (or truncated snippet) to Gemini. Uses: " + AGENTIC_PDF)
    if not api_key:
        st.warning("Set Gemini API key in the sidebar to use this page.")
    else:
        pdf_bytes = read_pdf_bytes(AGENTIC_PDF)
        if pdf_bytes is None:
            st.error(f"PDF not found: {AGENTIC_PDF}")
        else:
            st.success("PDF bytes loaded.")
            question = st.text_input("Ask a question (direct Gemini):")
            if st.button("Ask Gemini (Direct)"):
                if not question.strip():
                    st.warning("Please enter a question.")
                else:
                    # Some versions of google.generativeai accept [question, pdf_data] as in your repo.
                    pdf_data = {"mime_type": "application/pdf", "data": pdf_bytes}
                    try:
                        out = safe_genai_generate([question, pdf_data])
                        st.subheader("Answer (Direct Gemini):")
                        st.write(out)
                    except Exception as e:
                        st.error(f"Direct Gemini call failed: {e}")

# ---------- Footer ----------
st.markdown("---")
st.caption("Notes: This app uses the older google.generativeai SDK (as in your repos). "
           "If you prefer the new google-genai SDK, let me know and I can adapt the calls. "
           "Make sure to install required packages and place the PDF files next to this script.")
