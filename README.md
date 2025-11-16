# Indian Law Query Assistant — Minimal Bundle

This bundle contains a minimal, async FastAPI + HF Inference API frontend to run a RAG-based legal assistant.
See app/ for the server, client/ for Streamlit UI, and tests/ for a simple smoke test.

Important:
- Set HF_API_TOKEN environment variable to use HF Inference API.
- FAISS and langchain_community are required for full retrieval functionality.
