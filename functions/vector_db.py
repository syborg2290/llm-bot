from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from pathlib import Path


def process_pdf_and_create_vector_db(
    pdf_path, chunk_size=1000, chunk_overlap=200, progress_callback=None
):
    # Load PDF
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(pages)

    # Initialize Ollama embeddings (free local embeddings)
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    if progress_callback:
        progress_callback(0.3)

    # Generate embeddings
    texts = [chunk.page_content for chunk in chunks]
    embeddings_list = embeddings.embed_documents(texts)

    if progress_callback:
        progress_callback(0.7)

    # Create Chroma DB
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory="./chroma_db",
    )

    if progress_callback:
        progress_callback(1.0)

    return vector_db, embeddings_list, chunks


def get_retriever(require_existing=True):
    persist_path = Path("./chroma_db")

    if require_existing and not persist_path.exists():
        raise ValueError("ChromaDB not found at ./chroma_db. Process PDF first.")

    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    return Chroma(
        persist_directory=str(persist_path), embedding_function=embeddings
    ).as_retriever(search_type="similarity", search_kwargs={"k": 5})
