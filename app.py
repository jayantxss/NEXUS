import os
import tempfile

import streamlit as st

from core.agent import NEXUSAgent
from config.settings import CHUNK_OVERLAP, CHUNK_SIZE, COLLECTIONS
from utils.document_parser import DocumentProcessor, create_text_chunks


st.set_page_config(
    page_title="NEXUS Knowledge Engine",
    layout="wide",
)

st.title("NEXUS Knowledge Engine")

if "agent" not in st.session_state:
    st.session_state.agent = NEXUSAgent()

collection_names = list(st.session_state.agent.knowledge_store.collections)
selected_collection = st.selectbox(
    "Knowledge collection",
    collection_names,
    format_func=lambda name: COLLECTIONS.get(name, name),
)

uploaded_file = st.file_uploader(
    "Add a document",
    type=["txt", "md", "pdf", "docx", "html", "csv"],
)
if uploaded_file and st.button("Index document"):
    suffix = os.path.splitext(uploaded_file.name)[1].lower()
    with tempfile.NamedTemporaryFile(suffix=suffix) as temporary_file:
        temporary_file.write(uploaded_file.getvalue())
        temporary_file.flush()
        text, document_type = DocumentProcessor().parse(temporary_file.name)

    chunks = create_text_chunks(text, CHUNK_SIZE, CHUNK_OVERLAP)
    if not chunks:
        st.warning("The uploaded document did not contain indexable text.")
    else:
        metadata = [
            {
                "source_file": uploaded_file.name,
                "document_type": document_type,
                "chunk_index": index,
            }
            for index in range(len(chunks))
        ]
        with st.spinner("Embedding and indexing the document..."):
            ids = st.session_state.agent.knowledge_store.add_to_collection(
                selected_collection,
                chunks,
                metadatas=metadata,
            )
        st.success(f"Indexed {len(ids)} chunks in {selected_collection}.")

query = st.text_input("Ask a question")

if st.button("Search") and query:
    with st.spinner("Searching the knowledge collections..."):
        results = st.session_state.agent.run_with_sources(
            query,
            collection_names=[selected_collection],
        )

    for collection_name, (answer, source_note) in results.items():
        st.subheader(collection_name)
        st.caption(f"Source: {source_note}")
        st.write(answer)
