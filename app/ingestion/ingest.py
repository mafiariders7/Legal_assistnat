import os
from typing import Optional
from app.ingestion.parse_documents import load_documents, chunk_documents
from app.retriever.langchain_core_stub_doc import Document
try:
    from langchain_community.vectorstores import FAISS
except Exception:
    FAISS = None

def build_index(data_dir: str, index_dir: str, embedding_model: str, chunk_size: int, chunk_overlap: int, embedding_override=None):
    docs = load_documents(data_dir)
    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    documents = [Document(page_content=c['text'], metadata=c['metadata']) for c in chunks]
    emb = embedding_override
    if emb is None:
        from app.embeddings.hf_async_embeddings import HFAsyncEmbeddings
        emb = HFAsyncEmbeddings(model_name=embedding_model)
    if FAISS is None:
        raise RuntimeError("FAISS vectorstore not installed. Install langchain_community.vectorstores[faiss] or provide embedding_override for tests.")
    vectorstore = FAISS.from_documents(documents, emb)
    os.makedirs(index_dir, exist_ok=True)
    vectorstore.save_local(index_dir)
