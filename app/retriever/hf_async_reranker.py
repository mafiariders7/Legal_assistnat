import aiohttp, os
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")

class HFAsyncReranker:
    def __init__(self, model_name: str):
        if not model_name:
            raise ValueError("model_name required for reranker")
        self.api_url = f"https://api-inference.huggingface.co/models/{model_name}"
        self.headers = {
            "Authorization": f"Bearer {HF_API_TOKEN}",
            "Content-Type": "application/json",
        }

    async def rerank(self, query, docs):
        if not HF_API_TOKEN:
            raise RuntimeError("HF_API_TOKEN not set. Set it in environment to use HF reranker.")
        inputs = {
            "inputs": {
                "source_sentence": query,
                "sentences": [d.page_content for d in docs]
            }
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(self.api_url, json=inputs, headers=self.headers, timeout=120) as r:
                r.raise_for_status()
                scores = await r.json()
        paired = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return [d for d, _ in paired]
