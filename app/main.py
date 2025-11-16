import os
import asyncio
from fastapi import FastAPI, HTTPException
from app.api.models import QueryRequest, QueryResponse, ResetResponse
from app.api.conversation_manager import ConversationManager
from app.utils.logger import get_logger
from app.retriever.async_retriever import AsyncRetriever
from app.llm.hf_async_llm import HFAsyncLLM
from app.rag.cross_reference import build_cross_reference_chain
from app.rag.summarizer import build_judgment_summarizer_chain

logger = get_logger("api")
app = FastAPI(title="Indian Law Query Assistant")

# ENV
INDEX_DIR = os.getenv("INDEX_DIR", "faiss_index")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", None)
HF_LLM_PATH = os.getenv("HF_LLM_PATH", "Qwen/Qwen2.5-1.5B-Instruct")

# Init components (may raise if HF_API_TOKEN missing or FAISS not installed)
retriever = AsyncRetriever(INDEX_DIR, EMBED_MODEL, reranker_model=RERANKER_MODEL)
llm = HFAsyncLLM(HF_LLM_PATH)
cross_ref_chain = build_cross_reference_chain(llm)
judgment_summarizer = build_judgment_summarizer_chain(llm)

conv_manager = ConversationManager()

def _create_conv_instance():
    return {"history": [], "prepare": None}

@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    try:
        conv_id = req.conversation_id or None
        if conv_id is None:
            conv_id = await conv_manager.create(_create_conv_instance)
        else:
            _, conv = await conv_manager.get_or_create(conv_id, _create_conv_instance)
        # retrieve
        docs = await retriever.retrieve(req.query, k=req.top_k)
        docs_text = "\n\n".join(f"Source: {d.metadata.get('source')}\n{d.page_content}" for d in docs)
        # generate answer
        prompt_inputs = {"query": req.query, "docs": docs_text}
        answer = await cross_ref_chain(prompt_inputs)  # reuse cross-ref as main generate for simplicity
        # cross-reference (same as above)
        cross_ref = await cross_ref_chain({"query": req.query, "docs": docs_text})
        summary = None
        if any(w in req.query.lower() for w in ["summarize", "summary", "judgment", "supreme court"]):
            summary = await judgment_summarizer({"judgment_text": docs_text})
        sources = [{"source": d.metadata.get("source"), "chunk": d.metadata.get("chunk"), "text_snippet": d.page_content[:800]} for d in docs]
        return QueryResponse(answer=answer, cross_reference=cross_ref, summary=summary, sources=sources, conversation_id=conv_id)
    except Exception as e:
        logger.exception("Error processing query")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/reset", response_model=ResetResponse)
async def reset():
    conv_id = await conv_manager.create(_create_conv_instance)
    return ResetResponse(conversation_id=conv_id, message="New conversation created.")

@app.get("/conversations")
async def list_conversations():
    return {"conversations": await conv_manager.list_conversations()}
