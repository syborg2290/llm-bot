import streamlit as st
from functions.vector_db import process_pdf_and_create_vector_db
import time


def run_pdf_vectorization_interface():
    st.title("PDF Vectorization App")

    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

    if uploaded_file is not None:
        with st.status("Processing PDF...", expanded=True) as status:
            # Save uploaded file temporarily
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.write("Step 1: Loading PDF...")
            time.sleep(0.5)

            st.write("Step 2: Splitting text chunks...")
            time.sleep(0.5)

            st.write("Step 3: Creating embeddings with Ollama...")
            progress_bar = st.progress(0)

            # Process PDF and create vector DB
            vector_db, embeddings, chunks = process_pdf_and_create_vector_db(
                "temp.pdf", progress_callback=lambda x: progress_bar.progress(x)
            )

            status.update(
                label="Processing complete!", state="complete", expanded=False
            )

        # Show vector DB statistics
        st.subheader("Vector Database Info")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Documents", vector_db._collection.count())
        with col2:
            st.metric(
                "Embedding Dimension", len(embeddings[0]) if embeddings else "N/A"
            )
        with col3:
            st.metric("Similarity Metric", "Cosine")

        st.success("Processing complete!")

        return vector_db
