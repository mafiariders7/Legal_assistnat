import asyncio
import uuid
from typing import Dict, Any

class ConversationManager:
    def __init__(self):
        self._lock = asyncio.Lock()
        self._conversations: Dict[str, Dict[str, Any]] = {}

    async def create(self, factory_fn):
        async with self._lock:
            conv_id = str(uuid.uuid4())
            self._conversations[conv_id] = factory_fn()
            return conv_id

    async def get_or_create(self, conv_id: str, factory_fn):
        async with self._lock:
            if conv_id not in self._conversations:
                self._conversations[conv_id] = factory_fn()
            return conv_id, self._conversations[conv_id]

    async def update_history(self, conv_id: str, message):
        async with self._lock:
            self._conversations[conv_id]['history'].append(message)

    async def list_conversations(self):
        async with self._lock:
            return list(self._conversations.keys())

    async def reset(self, conv_id: str, factory_fn):
        async with self._lock:
            self._conversations[conv_id] = factory_fn()
            return conv_id
