from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class QueryRequest(BaseModel):
    query: str
    conversation_id: Optional[str] = None
    top_k: Optional[int] = 8

class QueryResponse(BaseModel):
    answer: str
    cross_reference: Optional[str] = None
    summary: Optional[str] = None
    sources: List[dict]
    conversation_id: str

class ResetResponse(BaseModel):
    conversation_id: str
    message: str
