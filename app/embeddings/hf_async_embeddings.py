import os
import aiohttp

HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")

class HFAsyncEmbeddings:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.api_url = f"https://api-inference.huggingface.co/pipeline/feature-extraction/{model_name}"
        self.headers = {
            "Authorization": f"Bearer {HF_API_TOKEN}",
            "Content-Type": "application/json",
        }

    async def embed_query(self, text: str):
        if not HF_API_TOKEN:
            raise RuntimeError("HF_API_TOKEN not set. Set it in environment to use HF embeddings.")
        async with aiohttp.ClientSession() as session:
            async with session.post(self.api_url, json={"inputs": text}, headers=self.headers, timeout=60) as r:
                r.raise_for_status()
                out = await r.json()
                return out[0]

    async def embed_documents(self, docs):
        if not HF_API_TOKEN:
            raise RuntimeError("HF_API_TOKEN not set. Set it in environment to use HF embeddings.")
        async with aiohttp.ClientSession() as session:
            async with session.post(self.api_url, json={"inputs": docs}, headers=self.headers, timeout=300) as r:
                r.raise_for_status()
                return await r.json()
