"""ScholarZoom: upload papers and ask questions with page citations."""

import logging
import time

import streamlit as st

from config import ConfigError, load_settings
from document_processing.pdf_loader import PDFLoadError
from llm.provider_manager import AllProvidersFailedError, ProviderManager
from retrieval.library import Library
from retrieval.qa import answer_question

EXAMPLES = ["What problem does each paper address?",
            "What methods are used?",
            "What limitations do the authors mention?"]
FEATURES = [
    ("📄 Cited answers", "Answers point to a file and page you can check."),
    ("🔎 Meaning-based search", "Local embeddings and FAISS find passages."),
    ("🔁 Provider fallback", "If one LLM is unavailable, the other is tried."),
]

st.set_page_config(page_title="ScholarZoom", page_icon="🔬", layout="wide")


@st.cache_resource  # one manager, so its rate-limit cooldown is remembered
def get_manager():
    return ProviderManager(load_settings())


def show_message(message):
    with st.chat_message(message["role"]):
        # Block images: text from a PDF must not make the browser load URLs
        st.markdown(message["text"].replace("![", "["))
        for number, result in message.get("sources", {}).items():
            chunk = result.chunk
            label = f"S{number} · {chunk.filename} · page {chunk.page_number}"
            if result.score is not None:  # overview excerpts have no score
                label += f" · similarity {result.score:.2f}"
            with st.expander(label):
                st.text(chunk.text)  # the exact excerpt, shown as plain text
        if message.get("warning"):
            st.warning(message["warning"])
        if message.get("details"):
            st.caption(message["details"])


def ask(question, library):
    """Answer one question and return it as a chat message."""
    start = time.perf_counter()
    try:
        answer = answer_question(question, library.store, get_manager())
    except (ConfigError, AllProvidersFailedError) as error:
        return {"role": "assistant", "text": str(error)}
    except Exception as error:
        logging.error("Question failed: %s", type(error).__name__)
        return {"role": "assistant", "text":
                f"Something went wrong ({type(error).__name__})."}

    message = {"role": "assistant", "text": answer.text,
               "sources": answer.sources}
    if answer.provider:
        message["details"] = (f"Answered by {answer.provider} in "
                              f"{time.perf_counter() - start:.1f} s")
    if answer.unknown_citations:
        message["warning"] = "The answer cites a source that doesn't exist."
    return message


# session_state survives Streamlit's rerun after every click
if "library" not in st.session_state:
    st.session_state.library = Library()
    st.session_state.messages = []
    st.session_state.setdefault("upload_round", 0)
library = st.session_state.library

with st.sidebar:
    st.header("📚 Your library")
    uploads = st.file_uploader(
        "Upload research papers (PDF)", type="pdf", accept_multiple_files=True,
        key=f"uploads-{st.session_state.upload_round}")

    for upload in uploads or []:
        try:
            with st.spinner(f"Reading {upload.name}..."):
                paper, is_new = library.add(upload.getvalue(), upload.name)
        except PDFLoadError as error:
            st.error(str(error))
            continue
        if not is_new and paper.filename != upload.name:
            st.info(f"{upload.name} is a copy of {paper.filename}.")

    papers = list(library.papers.values())
    left, middle, right = st.columns(3)
    left.metric("Papers", len(papers))
    middle.metric("Pages", sum(paper.pages for paper in papers))
    right.metric("Chunks", sum(paper.chunks for paper in papers))
    for paper in papers:
        st.caption(f"📄 {paper.filename} · {paper.pages} pages")

    if st.button("Clear library and chat"):
        del st.session_state.library
        st.session_state.upload_round += 1  # also empties the uploader
        st.rerun()

    st.caption("Retrieved excerpts are sent to Gemini or Groq. "
               "Don't upload private documents.")

# Static HTML only: never put user or model text in unsafe_allow_html
st.markdown(
    "<h1 style='font-size:3.6rem;font-weight:800;margin:0'>"
    "<span style='background:linear-gradient(transparent 62%,"
    "rgba(255,200,87,.45) 62%)'>ScholarZoom</span></h1>"
    "<p style='font-size:1.35rem;margin:.6rem 0 1.2rem'>"
    "Zoom into your research. Ask questions and check every source.</p>",
    unsafe_allow_html=True)

with st.expander("⚙️ How it works"):
    st.code("PDF -> pages -> token-sized chunks -> embeddings -> FAISS\n"
            "question -> top 5 chunks -> Gemini or Groq -> cited answer",
            language=None)

if not library.papers:
    for column, (title, text) in zip(st.columns(3), FEATURES):
        with column.container(border=True):
            st.subheader(title)
            st.write(text)
    st.info("Upload a PDF in the sidebar to begin.")

for message in st.session_state.messages:
    show_message(message)

clicked = None
if library.papers and not st.session_state.messages:
    for column, example in zip(st.columns(3), EXAMPLES):
        if column.button(example):
            clicked = example

typed = st.chat_input("Ask about your papers", disabled=not library.papers)
question = (typed or clicked or "").strip()
if question and library.papers:
    user_message = {"role": "user", "text": question}
    show_message(user_message)
    with st.spinner("Searching your papers..."):
        reply = ask(question, library)
    st.session_state.messages += [user_message, reply]
    st.rerun()