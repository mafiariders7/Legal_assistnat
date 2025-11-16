import asyncio
from typing import List, Optional
from langchain_core_stub_doc import Document
try:
    from langchain_community.vectorstores import FAISS
except Exception:
    FAISS = None
from app.embeddings.hf_async_embeddings import HFAsyncEmbeddings
from app.retriever.hf_async_reranker import HFAsyncReranker

class AsyncRetriever:
    def __init__(self, index_dir: str, embedding_model: str, reranker_model: Optional[str] = None):
        self.index_dir = index_dir
        self.emb = HFAsyncEmbeddings(model_name=embedding_model)
        if FAISS is None:
            raise RuntimeError("FAISS-based vectorstore (langchain_community.vectorstores.FAISS) is required.")
        self.vs = FAISS.load_local(index_dir, self.emb, allow_dangerous_deserialization=True)
        self.reranker = HFAsyncReranker(reranker_model) if reranker_model else None

    async def _similarity_search_by_vector(self, vector: List[float], k: int):
        return await asyncio.to_thread(self.vs.similarity_search_by_vector, vector, k)

    async def retrieve(self, query: str, k: int = 8) -> List[Document]:
        q_vec = await self.emb.embed_query(query)
        docs = await self._similarity_search_by_vector(q_vec, k)
        if self.reranker:
            reranked = await self.reranker.rerank(query, docs)
            return reranked
        return docs
