import os
import aiohttp
from typing import Optional
from langchain_core_stub import LLM  # lightweight stub

HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")

class HFAsyncLLM(LLM):
    def __init__(self, model_name: str, max_new_tokens: int = 512, temperature: float = 0.0):
        super().__init__()
        self.model_name = model_name
        self.url = f"https://api-inference.huggingface.co/models/{model_name}"
        self.headers = {
            "Authorization": f"Bearer {HF_API_TOKEN}",
            "Content-Type": "application/json",
        }
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    async def _acall(self, prompt: str, stop: Optional[list] = None) -> str:
        if not HF_API_TOKEN:
            raise RuntimeError("HF_API_TOKEN not set. Set it in environment to use HF LLM.")
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": self.max_new_tokens,
                "temperature": self.temperature,
                "return_full_text": False
            }
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(self.url, json=payload, headers=self.headers, timeout=300) as r:
                r.raise_for_status()
                out = await r.json()
        text = out[0].get("generated_text", "") if isinstance(out, list) and out else str(out)
        if stop:
            for s in stop:
                if s in text:
                    text = text.split(s)[0]
        return text

    @property
    def _llm_type(self) -> str:
        return "hf_inference_async"
