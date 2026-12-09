import os
os.environ["HF_HUB_OFFLINE"] = "1"

import streamlit as st
import lancedb
from sentence_transformers import SentenceTransformer, CrossEncoder
from llama_cpp import Llama

from src.config import (
    LLM_MODEL, E5_MODEL, RERANKER_MODEL, LANCE_DB, LLM_CTX, LLM_THREADS
)
from src.utils.text_processing import handle_spelling
from src.ingestion.indexer import embedding_and_vectoring
from src.retrieval.pipeline import handle_rerank_and_validation
from src.llm.generator import generate_initial_answer, generate_followup_answer

st.set_page_config(page_title="Natural Language Document Assistant", layout="wide")

@st.cache_resource
def load_resources():
    db = lancedb.connect(LANCE_DB)
    e5_model = SentenceTransformer(E5_MODEL)
    reranker_model = CrossEncoder(RERANKER_MODEL)
    llm = Llama(
        model_path=LLM_MODEL,
        n_ctx=LLM_CTX,
        n_threads=LLM_THREADS,
        verbose=False
    )
    return db, e5_model, reranker_model, llm

db, e5_model, reranker_model, llm = load_resources()

st.header("Natural Language Document Assistant")
st.markdown(
    """
    <style>
    div[data-testid="stColumn"]:nth-child(6) { background-color : #E4E8EB; }
    div[data-testid="stColumn"]:nth-of-type(2) { background-color: #E4E8EB; padding: 1.25rem; }
    </style>    
    """,
    unsafe_allow_html=True
)

col_left, col_right = st.columns([1, 1], gap="large")
submit_btn = False
query = ""
table = None

with col_left:
    uploaded_file = st.file_uploader("Upload a Word Document", type=["docx"])
    if uploaded_file:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.get("current_file") != file_id:
            table = embedding_and_vectoring(uploaded_file, file_id, db, e5_model)
        else:
            table = db.open_table("doc_chunks")
            st.caption("Successfully loaded index to LanceDB")
            st.caption(f"Active Collection: {st.session_state.chunks_count} chunks indexed.")

        with st.form("text search", clear_on_submit=True, enter_to_submit=True):
            user_query = st.text_input("Ask a question", label_visibility="collapsed")
            query = handle_spelling(user_query)
            submit_btn = st.form_submit_button("Search", type="tertiary")
    else:
        st.caption("Ask queries when you upload a file..")

with col_right:
    if "initial_qa" not in st.session_state:
        st.session_state.initial_qa = None
    if "followup_qa" not in st.session_state:
        st.session_state.followup_qa = []

    st.subheader("Answers to Queries")
    if submit_btn and query:
        if "current_file" not in st.session_state:
            st.warning("No file Found please check if the file was uploaded!")
        else:
            with st.status("Searching document...") as status:
                if table is None:
                    table = db.open_table("doc_chunks")

                top_candidates, is_valid, top_score, median_score = handle_rerank_and_validation(
                    query=query,
                    table=table,
                    e5_model=e5_model,
                    reranker_model=reranker_model
                )
                if not is_valid:
                    st.session_state.initial_qa = None
                    st.session_state.followup_qa = []
                    status.update(label="No relevant Context", state="error", expanded=False)
                    st.warning("The uploaded document does not contain information relevant to your query.")
                    st.stop()
                else:
                    context_text = "\n\n---\n\n".join([res["text"] for res in top_candidates])

            if context_text:
                answer = generate_initial_answer(query, context_text, llm)
                st.session_state.initial_qa = {
                    "query": query,
                    "answer": answer,
                    "chunks": top_candidates,
                    "context": context_text,
                    "median": median_score
                }
                st.session_state.followup_qa = []

    if st.session_state.initial_qa:
        st.markdown(f"Question: {st.session_state.initial_qa['query']}")
        st.markdown(f"Response: {st.session_state.initial_qa['answer']}")
        with st.expander("Chunks referred for main response"):
            st.info(f"Response score median: {st.session_state.initial_qa['median']:.4f}")
            for c in st.session_state.initial_qa["chunks"]:
                st.info(f"Score: {c['rerank_score']:.4f} | Chunk: {c['id']} \n\n{c['text']}")
    else:
        st.caption("The information for you main query is given here")

    followup_box = st.container(border=True)
    with followup_box:
        st.subheader("Follow-up queries")
        if st.session_state.get("initial_qa"):
            for idx, item in enumerate(st.session_state.followup_qa):
                st.markdown(f"Q{idx + 1}: {item['query']}")
                st.markdown(f"Ans: {item['answer']}")
                st.divider()
                with st.expander("Chunks referred for follow-up response"):
                    st.caption(f"Response score median: {item['median']:.4f}")
                    for c in item["chunks"]:
                        st.info(f"Score: {c['rerank_score']:.4f} | Chunk: {c['id']}\n\n{c['text']}")

            followup_query = st.chat_input("Ask further queries...")
            if followup_query:
                with st.status("Processing user query and loading response...") as status:
                    if table is None:
                        table = db.open_table("doc_chunks")

                    followup_candidates, is_valid, top_score, median_score = handle_rerank_and_validation(
                        query=followup_query,
                        table=table,
                        e5_model=e5_model,
                        reranker_model=reranker_model
                    )
                    if not is_valid:
                        status.update(label="No relevant context", state="error", expanded=False)
                        st.warning("The uploaded document does not contain information relevant to your query.")
                        st.stop()
                    else:
                        followup_context = "\n\n---\n\n".join([res["text"] for res in followup_candidates])
                        followup_answer = generate_followup_answer(
                            followup_query,
                            followup_context,
                            st.session_state.initial_qa,
                            llm
                        )
                        st.session_state.followup_qa.append({
                            "query": followup_query,
                            "answer": followup_answer,
                            "chunks": followup_candidates,
                            "median": median_score
                        })
                st.rerun()
        else:
            st.caption("You can ask follow-ups to your queries here.")