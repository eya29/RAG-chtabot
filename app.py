# app.py
import os
import streamlit as st
from ingest import ingest_files
from rag import get_qa_chain

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="RAG Dashboard", layout="wide")

st.title("📄 Chat with your files (RAG)")

# Upload section (multiple files )
st.header("Upload documents")
uploaded_files = st.file_uploader(
    "Upload PDF, TXT or DOCX",
    type=["pdf", "txt", "docx"],
    accept_multiple_files=True
)

if uploaded_files:
    for file in uploaded_files:
        path = os.path.join(UPLOAD_DIR, file.name)
        with open(path, "wb") as f:
            f.write(file.read())

    if st.button("Process files"):
        ingest_files()
        st.success("Files indexed successfully!")

st.divider()

# Chat section
st.header("Ask a question")

question = st.text_input("Your question")

if st.button("Ask"):
    if question:
        qa = get_qa_chain()
        result = qa(question)

        st.subheader("Answer")
        st.write(result["result"])

        with st.expander("Sources"):
            for doc in result["source_documents"]:
                st.write(doc.metadata)
