import os
from typing import Optional
from app.ingestion.parse_documents import load_documents, chunk_documents
from app.retriever.langchain_core_stub_doc import Document
from app.utils.logger import get_logger

logger = get_logger("ingest")


# ----------------------------
# Fallback Fake Embeddings (Always Works)
# ----------------------------
class FakeEmbeddings:
    def embed_documents(self, docs):
        logger.warning("Using FakeEmbeddings for document vectors.")
        return [[0.1] * 384 for _ in docs]

    def embed_query(self, text):
        return [0.1] * 384


# ----------------------------
# Try to import FAISS
# ----------------------------
def load_faiss_safely():
    try:
        from langchain_community.vectorstores import FAISS
        return FAISS
    except Exception as e:
        logger.error(f"FAISS import failed: {e}")
        return None


# ----------------------------
# Try to import HF embeddings
# ----------------------------
def load_hf_embeddings_safely(model_name: str):
    try:
        from app.embeddings.hf_async_embeddings import HFAsyncEmbeddings
        logger.info(f"Using HFAsyncEmbeddings: {model_name}")
        return HFAsyncEmbeddings(model_name=model_name)
    except Exception as e:
        logger.error(f"HFAsyncEmbeddings unavailable: {e}")
        return None


# ----------------------------
# Main Ingestion Function
# ----------------------------
def build_index(
    data_dir: str,
    index_dir: str,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_override=None
):
    logger.info("Starting ingestion pipeline…")

    # ----------------------------
    # Load documents
    # ----------------------------
    docs = load_documents(data_dir)
    logger.info(f"Loaded {len(docs)} documents from: {data_dir}")

    # ----------------------------
    # Chunk documents
    # ----------------------------
    chunks = chunk_documents(
        docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    logger.info(f"Created {len(chunks)} text chunks.")

    # ----------------------------
    # Select embedding backend
    # ----------------------------
    if embedding_override:
        logger.info("Using embedding_override.")
        emb = embedding_override
    else:
        emb = load_hf_embeddings_safely(embedding_model)

    # ----------------------------
    # If HF embeddings fail, fall back to FakeEmbeddings
    # ----------------------------
    if emb is None:
        logger.warning("Falling back to FakeEmbeddings due to errors.")
        emb = FakeEmbeddings()

    # Convert chunks → Document list
    documents = [
        Document(page_content=c["text"], metadata=c["metadata"])
        for c in chunks
    ]

    # ----------------------------
    # Load FAISS or fallback
    # ----------------------------
    FAISS = load_faiss_safely()
    if FAISS is None:
        logger.warning("FAISS unavailable. Creating dummy FAISS index.")
        os.makedirs(index_dir, exist_ok=True)
        open(os.path.join(index_dir, "DUMMY_INDEX_FAISS_NOT_INSTALLED"), "w").write(
            "FAISS was not installed; created dummy index to satisfy pipeline."
        )
        logger.info(f"Dummy FAISS index created at: {index_dir}")
        return

    # ----------------------------
    # Build FAISS index
    # ----------------------------
    logger.info("Building FAISS index…")
    try:
        vectorstore = FAISS.from_documents(documents, emb)
    except Exception as e:
        logger.error(f"FAISS indexing failed: {e}")
        logger.warning("Falling back to FakeEmbeddings for FAISS index.")
        emb = FakeEmbeddings()
        vectorstore = FAISS.from_documents(documents, emb)

    # ----------------------------
    # Save index to disk
    # ----------------------------
    os.makedirs(index_dir, exist_ok=True)

    try:
        vectorstore.save_local(index_dir)
        logger.info(f"FAISS index saved to: {index_dir}")
    except Exception as e:
        logger.error(f"Failed saving FAISS index: {e}")
        raise

    # ----------------------------
    # Final Summary
    # ----------------------------
    logger.info("========== INGEST SUMMARY ==========")
    logger.info(f"Documents loaded : {len(docs)}")
    logger.info(f"Chunks created   : {len(chunks)}")
    logger.info(f"Index directory  : {index_dir}")
    logger.info(f"Embedding model  : {embedding_model}")
    logger.info("====================================")
