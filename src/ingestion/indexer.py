import time
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP
from src.utils.text_processing import read_docx, sanitized_text

def embedding_and_vectoring(uploaded_file, file_id: str, db, e5_model):
    progress_bar = st.progress(0, text="Reading document...")
    text_content = read_docx(uploaded_file)
    clean_text = sanitized_text(text_content)

    progress_bar.progress(20, text="Splitting document into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""]
    )
    chunks = splitter.split_text(clean_text)
    total_chunks = len(chunks)

    if total_chunks == 0:
        progress_bar.empty()
        return None

    e5_passages = [f"passage: {c}" for c in chunks]
    vectors = []
    batch_size = 8

    for i in range(0, total_chunks, batch_size):
        batch = e5_passages[i : i + batch_size]
        batch_vectors = e5_model.encode(batch, normalize_embeddings=True)
        vectors.extend(batch_vectors)
        process_count = min(i + batch_size, total_chunks)
        percent_complete = 20 + int((process_count / total_chunks) * 70)
        progress_bar.progress(percent_complete, text="Generating Vectors...")

    progress_bar.progress(90, text="Embedding Vectors to DataBase...")
    records = [
        {"id": idx, "text": chunk, "vector": vec}
        for idx, (chunk, vec) in enumerate(zip(chunks, vectors))
    ]
    table = db.create_table("doc_chunks", data=records, mode="overwrite")
    table.create_fts_index("text", replace=True)

    progress_bar.progress(100, text="Document Ready!")
    time.sleep(0.6)
    progress_bar.empty()

    st.session_state.current_file = file_id
    st.session_state.chunks_count = total_chunks
    st.session_state.chunks_data = chunks
    st.session_state.initial_qa = None
    st.session_state.followup_qa = []
    return table